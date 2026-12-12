#include "frame_particles.hpp"
#include "measurement.hpp"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <glm/gtc/matrix_transform.hpp>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cfloat>
#include <fstream>
#include <iomanip>
#include <string>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

namespace {
using flux::measurement::Clock;
using flux::measurement::ms_since;
using flux::measurement::percentile;
using flux::measurement::Range;
using flux::Parameters;
using flux::FrameMode;

struct Glfw {
    Glfw() {
        if (!glfwInit()) {
            throw std::runtime_error("GLFW initialization failed");
        }
    }
    ~Glfw() { glfwTerminate(); }
};

struct Ui {
    explicit Ui(GLFWwindow* window) {
        ImGui::CreateContext();
        ImGui::GetIO().IniFilename = nullptr;
        ImGui::StyleColorsDark();
        if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) {
            ImGui::DestroyContext();
            throw std::runtime_error("ImGui GLFW initialization failed");
        }
        if (!ImGui_ImplOpenGL3_Init("#version 330 core")) {
            ImGui_ImplGlfw_Shutdown();
            ImGui::DestroyContext();
            throw std::runtime_error("ImGui OpenGL initialization failed");
        }
    }
    ~Ui() {
        ImGui_ImplOpenGL3_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }
};

struct Camera {
    float yaw{0.58f}, pitch{0.32f}, radius{33.0f};

    glm::vec3 eye() const {
        return radius * glm::vec3(std::cos(pitch) * std::sin(yaw), std::sin(pitch),
                                  std::cos(pitch) * std::cos(yaw));
    }

    void controls(const ImGuiIO& io) {
        if (io.WantCaptureMouse) {
            return;
        }
        if (ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
            yaw -= io.MouseDelta.x * 0.008f;
            pitch = std::clamp(pitch + io.MouseDelta.y * 0.008f, -1.5f, 1.5f);
        }
        radius = std::clamp(radius * std::exp(-io.MouseWheel * 0.12f), 3.0f, 100.0f);
    }

    void place_attractor(const ImGuiIO& io, const glm::mat4& matrix, Parameters& p) const {
        if (io.WantCaptureMouse || !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
            return;
        }
        const auto inverse = glm::inverse(matrix);
        const auto ndc = glm::vec2(2.0f * io.MousePos.x / io.DisplaySize.x - 1.0f,
                                   1.0f - 2.0f * io.MousePos.y / io.DisplaySize.y);
        const glm::vec4 point = inverse * glm::vec4(ndc, 1.0f, 1.0f);
        const glm::vec3 from = eye();
        const glm::vec3 ray = glm::vec3(point) / point.w - from;
        // Intersect the cursor ray with the camera-facing plane through the origin.
        const glm::vec3 hit = from - ray * (glm::dot(from, from) / glm::dot(ray, from));
        const glm::vec3 bounded = glm::clamp(hit, glm::vec3(-p.half_extent), glm::vec3(p.half_extent));
        p.attractor = {bounded.x, bounded.y, bounded.z};
    }
};

std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> make_window(bool hidden) {
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    if (hidden) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }
    std::unique_ptr<GLFWwindow, decltype(&glfwDestroyWindow)> window(
        glfwCreateWindow(1280, 800, "Flux | Particle Simulation", nullptr, nullptr),
        glfwDestroyWindow);
    if (!window) {
        throw std::runtime_error("could not create an OpenGL 3.3 window");
    }
    glfwMakeContextCurrent(window.get());
    glfwSwapInterval(hidden ? 0 : 1);
    if (!gladLoadGL(glfwGetProcAddress)) {
        throw std::runtime_error("GLAD could not load OpenGL");
    }

    return window;
}

bool cuda_enabled() {
#ifdef FLUX_HAS_CUDA
    return flux::cuda_available();
#else
    return false;
#endif
}

bool can_interop() {
#ifdef FLUX_HAS_CUDA
    return flux::interop_available();
#else
    return false;
#endif
}

void verify_vertices(flux::Renderer& renderer, flux::FrameParticles& particles, std::size_t count) {
    std::vector<flux::Particle> state(count);
    std::vector<flux::Vertex> vertices(count);
    particles.simulation().read(state);
    glBindBuffer(GL_ARRAY_BUFFER, renderer.buffer());
    glGetBufferSubData(GL_ARRAY_BUFFER, 0, count * sizeof(flux::Vertex), vertices.data());
    for (std::size_t i = 0; i < count; ++i) {
        const auto& [position, speed] = vertices[i];
        const auto& p = state[i];
        const auto& v = p.velocity;
        if (position.x != p.position.x || position.y != p.position.y || position.z != p.position.z ||
            !(std::abs(speed - (v.x * v.x + v.y * v.y + v.z * v.z)) < 1.0e-5f)) {
            throw std::runtime_error("OpenGL vertex readback differs from simulation state");
        }
    }
}

int run(int frame_limit, FrameMode requested) {
    const Glfw glfw;
    const auto window = make_window(frame_limit > 0);
    Ui ui(window.get());
    flux::Renderer renderer;
    flux::FrameParticles particles(renderer);
    const bool has_cuda = cuda_enabled();
    const bool has_interop = has_cuda && can_interop();
    if ((requested != FrameMode::cpu && !has_cuda) ||
        ((requested == FrameMode::interop || requested == FrameMode::fused) && !has_interop)) {
        throw std::runtime_error("requested CUDA presentation mode is unavailable");
    }
    int mode_index = static_cast<int>(requested);
    Parameters parameters;
    parameters.strength = 8.0f;
    Camera camera;
    constexpr std::array<std::size_t, 4> counts{10000, 100000, 500000, 1000000};
    int count_index = 1;
    bool paused = false;
    bool reset = true;
    float point_size = 2.5f;
    std::array<float, 180> frame_history{}, step_history{};
    std::size_t frame = 0;
    auto previous_frame = Clock::now();

    while (!glfwWindowShouldClose(window.get()) && (frame_limit == 0 || frame < std::size_t(frame_limit))) {
        glfwPollEvents();
        const auto frame_start = Clock::now();
        const auto history_index = frame % frame_history.size();
        frame_history[history_index] = std::chrono::duration<float, std::milli>(
            frame_start - previous_frame).count();
        previous_frame = frame_start;
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ImGui::SetNextWindowSize({350, 430}, ImGuiCond_FirstUseEver);
        ImGui::Begin("Simulation");
        reset |= ImGui::Combo("Particles", &count_index, "10,000\0" "100,000\0" "500,000\0" "1,000,000\0");
        const char* modes[] = {"CPU", "CUDA · Host staging", "CUDA · OpenGL interop", "CUDA · Fused interop"};
        reset |= ImGui::Combo("Execution", &mode_index, modes, has_interop ? 4 : has_cuda ? 2 : 1);
        ImGui::Checkbox("Paused", &paused);
        ImGui::SameLine();
        reset |= ImGui::Button("Reset");
        ImGui::SliderFloat("Gravity Y", &parameters.gravity.y, -15.0f, 15.0f);
        ImGui::SliderFloat("Point force", &parameters.strength, -25.0f, 25.0f);
        ImGui::SliderFloat("Time step (s)", &parameters.dt, 0.001f, 0.033f, "%.4f");
        ImGui::SliderFloat("Point size", &point_size, 1.0f, 8.0f);
        ImGui::SliderFloat("Neighbor radius", &parameters.interaction_radius, 0.0f, 0.8f);
        ImGui::SliderFloat("Neighbor force", &parameters.interaction_strength, 0.0f, 5.0f);
        const auto history_offset = static_cast<int>((frame + 1) % frame_history.size());
        ImGui::PlotLines("Frame (ms)", frame_history.data(), frame_history.size(), history_offset,
                         nullptr, 0, FLT_MAX, {0, 45});
        ImGui::PlotLines("Step (ms)", step_history.data(), step_history.size(), history_offset,
                         nullptr, 0, FLT_MAX, {0, 45});
        ImGui::TextColored({0.40f, 0.72f, 1.0f, 1.0f}, "Speed 0");
        ImGui::SameLine();
        ImGui::TextColored({1.0f, 0.76f, 0.38f, 1.0f}, "5+ units/s");
        ImGui::TextUnformatted("Right drag to orbit, scroll to zoom.");
        ImGui::TextUnformatted("Left drag to move the point force.");
        ImGui::End();

        int width{}, height{};
        glfwGetFramebufferSize(window.get(), &width, &height);
        const auto& io = ImGui::GetIO();
        camera.controls(io);
        const glm::mat4 matrix = glm::perspective(glm::radians(46.0f),
            static_cast<float>(std::max(width, 1)) / std::max(height, 1), 0.05f, 150.0f) *
            glm::lookAt(camera.eye(), glm::vec3(0), glm::vec3(0, 1, 0));
        if (width > 0 && height > 0 && io.DisplaySize.x > 0 && io.DisplaySize.y > 0) {
            camera.place_attractor(io, matrix, parameters);
        }
        if (frame_limit > 0) {
            // Exercise the normal pause, reset, resize and grid presentation paths.
            switch (frame) {
                case 3:
                    paused = true;
                    break;
                case 4:
                    count_index = 0;
                    reset = true;
                    break;
                case 6:
                    paused = false;
                    parameters.interaction_radius = 0.32f;
                    parameters.interaction_strength = 2.0f;
                    break;
                case 9:
                    parameters.interaction_strength = 0.0f;
                    break;
            }
        }
        const bool needs_upload = reset || !paused;
        if (reset) {
            particles.reset(static_cast<FrameMode>(mode_index), counts[count_index], parameters);
            reset = false;
        }
        const bool fused = !paused && mode_index == static_cast<int>(FrameMode::fused) &&
            (parameters.interaction_radius == 0 || parameters.interaction_strength == 0);
        const auto step_start = Clock::now();
        if (fused) {
            particles.fused_step(parameters);
        } else if (!paused) {
            particles.step(parameters);
        }
        step_history[history_index] = paused ? 0.0f : std::chrono::duration<float, std::milli>(
            Clock::now() - step_start).count();
        if (needs_upload && !fused) {
            particles.upload();
        }

        if (frame_limit > 0 && (frame == 2 || frame == 4 || frame == 8)) {
            verify_vertices(renderer, particles, counts[count_index]);
        }

        glViewport(0, 0, width, height);
        glClearColor(0.035f, 0.052f, 0.076f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_DEPTH_TEST);
        renderer.draw(matrix, point_size);
        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glfwSwapBuffers(window.get());
        ++frame;
    }

    if (frame_limit > 0) {
        verify_vertices(renderer, particles, counts[count_index]);
        glFinish();
        if (glGetError() != GL_NO_ERROR) {
            throw std::runtime_error("OpenGL reported an error during smoke test");
        }
        std::cout << "Drew " << frame << " frames on " << glGetString(GL_RENDERER) << '\n';
    }
    return 0;
}
struct GlQuery {
    GLuint id{};
    GlQuery() { glGenQueries(1, &id); }
    ~GlQuery() { glDeleteQueries(1, &id); }
};

int benchmark_frames(const char* path, std::string_view filter) {
    const Glfw glfw;
    const auto window = make_window(true);
    flux::Renderer renderer;
    flux::FrameParticles particles(renderer);
    const GlQuery query;
    const bool has_cuda = cuda_enabled();
    const bool has_interop = has_cuda && can_interop();
    constexpr std::array<std::string_view, 4> names{"cpu", "staged", "interop", "fused"};
    if (!filter.empty() && std::ranges::find(names, filter) == names.end()) {
        throw std::invalid_argument("unknown render benchmark mode");
    }
    if ((filter == "staged" && !has_cuda) || ((filter == "interop" || filter == "fused") && !has_interop)) {
        throw std::runtime_error("requested render benchmark mode is unavailable");
    }

    const Camera camera;
    int width{}, height{};
    glfwGetFramebufferSize(window.get(), &width, &height);
    if (width <= 0 || height <= 0) throw std::runtime_error("empty render benchmark framebuffer");
    glViewport(0, 0, width, height);
    glEnable(GL_DEPTH_TEST);
    const auto matrix = glm::perspective(glm::radians(46.0f),
        static_cast<float>(width) / height, 0.05f, 150.0f) *
        glm::lookAt(camera.eye(), glm::vec3(0), glm::vec3(0, 1, 0));

    std::ofstream out(path);
    if (!out) throw std::runtime_error("could not open render CSV output");
    out << std::fixed << std::setprecision(6)
        << "count,mode,width,height,warmup,repeats,step_median_ms,present_median_ms,step_present_median_ms,"
           "draw_median_ms,draw_p95_ms,frame_median_ms,frame_p95_ms,fps,particle_device_bytes\n";
    constexpr int warmup = 20, repeats = 100;
    constexpr std::array<std::size_t, 4> counts{10000, 100000, 500000, 1000000};
    Parameters cfg;
    cfg.strength = 8;
    for (const auto count : counts) {
        for (std::size_t i = 0; i < names.size(); ++i) {
            if (!filter.empty() && filter != names[i]) continue;
            if ((i == 1 && !has_cuda) || (i >= 2 && !has_interop)) continue;
            particles.reset(static_cast<FrameMode>(i), count, cfg);
            std::vector<double> steps, submissions, combined, draws, frames;
            const bool fused = names[i] == "fused";
            std::size_t device_bytes{};
            for (int sample = -warmup; sample < repeats; ++sample) {
                const Range frame("Flux render benchmark frame");
                const auto begin = Clock::now();
                double step_ms{}, present_ms{};
                if (fused) {
                    device_bytes = particles.fused_step(cfg).device_bytes;
                } else {
                    device_bytes = particles.step(cfg).device_bytes;
                    step_ms = ms_since(begin);
                    const auto present_start = Clock::now();
                    particles.upload();
                    present_ms = ms_since(present_start);
                }
                device_bytes += count * sizeof(flux::Vertex);
                const double combined_ms = ms_since(begin);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                glBeginQuery(GL_TIME_ELAPSED, query.id);
                renderer.draw(matrix, 2.5f);
                glEndQuery(GL_TIME_ELAPSED);
                GLuint64 nanoseconds{};
                glGetQueryObjectui64v(query.id, GL_QUERY_RESULT, &nanoseconds);
                const double frame_ms = ms_since(begin);
                if (sample >= 0) {
                    steps.push_back(step_ms);
                    submissions.push_back(present_ms);
                    combined.push_back(combined_ms);
                    draws.push_back(static_cast<double>(nanoseconds) / 1e6);
                    frames.push_back(frame_ms);
                }
            }
            const double frame_ms = percentile(frames, 0.5);
            out << count << ',' << names[i] << ',' << width << ',' << height << ',' << warmup << ','
                << repeats << ',';
            if (fused) {
                out << ',';
            } else {
                out << percentile(steps, 0.5) << ',' << percentile(submissions, 0.5);
            }
            out << ',' << percentile(combined, 0.5) << ',' << percentile(draws, 0.5) << ',' << percentile(draws, 0.95) << ','
                << frame_ms << ',' << percentile(frames, 0.95) << ',' << 1000.0 / frame_ms
                << ',' << device_bytes << '\n';
        }
    }
    if (glGetError() != GL_NO_ERROR) throw std::runtime_error("OpenGL render benchmark failed");
    out.flush();
    if (!out) throw std::runtime_error("could not write render benchmark results");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            return run(0, FrameMode::cpu);
        }
        if (argc == 2 && std::string_view(argv[1]) == "--smoke") {
            return run(12, FrameMode::cpu);
        }
        if (argc == 2 && std::string_view(argv[1]) == "--smoke-staged") {
            return run(12, FrameMode::staged);
        }
        if (argc == 2 && std::string_view(argv[1]) == "--smoke-interop") {
            return run(12, FrameMode::interop);
        }
        if (argc == 2 && std::string_view(argv[1]) == "--smoke-fused") {
            return run(12, FrameMode::fused);
        }
        if ((argc == 3 || argc == 4) && std::string_view(argv[1]) == "--render-bench") {
            return benchmark_frames(argv[2], argc == 4 ? argv[3] : "");
        }
        throw std::invalid_argument("usage: flux [--smoke|--smoke-staged|--smoke-interop|--smoke-fused|"
                                    "--render-bench CSV [cpu|staged|interop|fused]]");
    } catch (const std::exception& e) {
        std::cerr << "Flux: " << e.what() << '\n';
        return 1;
    }
}
