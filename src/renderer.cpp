#include "renderer.hpp"

#include <glm/gtc/type_ptr.hpp>

#include <limits>
#include <stdexcept>
#include <string>

namespace flux {
namespace {

constexpr auto vertex_source = R"GLSL(#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in float speed_squared;
uniform mat4 projection_view;
uniform float point_size;
out float speed;
void main() {
    gl_Position = projection_view * vec4(position, 1.0);
    gl_PointSize = point_size;
    speed = sqrt(speed_squared);
}
)GLSL";

constexpr auto fragment_source = R"GLSL(#version 330 core
in float speed;
out vec4 color;
void main() {
    vec2 offset = gl_PointCoord - vec2(0.5);
    if (dot(offset, offset) > 0.25) discard;
    vec3 cold = vec3(0.19, 0.57, 0.90);
    vec3 hot = vec3(1.0, 0.71, 0.26);
    color = vec4(mix(cold, hot, clamp(speed / 5.0, 0.0, 1.0)), 1.0);
}
)GLSL";

GLuint compile(GLenum stage, const char* source) {
    const GLuint shader = glCreateShader(stage);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint success{};
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[2048]{};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        glDeleteShader(shader);
        throw std::runtime_error(std::string("GLSL compilation failed: ") + log);
    }
    return shader;
}

} // namespace

Renderer::Renderer() {
    const auto vertex = compile(GL_VERTEX_SHADER, vertex_source);
    GLuint fragment{};
    try {
        fragment = compile(GL_FRAGMENT_SHADER, fragment_source);
    } catch (...) {
        glDeleteShader(vertex);
        throw;
    }
    program_ = glCreateProgram();
    glAttachShader(program_, vertex);
    glAttachShader(program_, fragment);
    glLinkProgram(program_);
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    GLint success{};
    glGetProgramiv(program_, GL_LINK_STATUS, &success);
    if (!success) {
        char log[2048]{};
        glGetProgramInfoLog(program_, sizeof(log), nullptr, log);
        glDeleteProgram(program_);
        throw std::runtime_error(std::string("GLSL linking failed: ") + log);
    }

    matrix_location_ = glGetUniformLocation(program_, "projection_view");
    size_location_ = glGetUniformLocation(program_, "point_size");
    glGenVertexArrays(1, &array_);
    glGenBuffers(1, &buffer_);
    glBindVertexArray(array_);
    glBindBuffer(GL_ARRAY_BUFFER, buffer_);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), nullptr);
    glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                          reinterpret_cast<void*>(offsetof(Vertex, speed_squared)));
    glBindVertexArray(0);
}

Renderer::~Renderer() {
    glDeleteBuffers(1, &buffer_);
    glDeleteVertexArrays(1, &array_);
    glDeleteProgram(program_);
}

void Renderer::resize(std::size_t count) {
    if (count > static_cast<std::size_t>(std::numeric_limits<GLsizei>::max())) {
        throw std::invalid_argument("particle count exceeds OpenGL draw limit");
    }
    count_ = count;
    glBindBuffer(GL_ARRAY_BUFFER, buffer_);
    glBufferData(GL_ARRAY_BUFFER, count * sizeof(Vertex), nullptr, GL_DYNAMIC_DRAW);
    if (glGetError() != GL_NO_ERROR) {
        throw std::runtime_error("failed to allocate OpenGL particle buffer");
    }
}

void Renderer::upload(std::span<const Particle> state) {
    if (state.size() != count_) {
        throw std::invalid_argument("particle count does not match OpenGL buffer");
    }
    staging_.resize(state.size());
    for (std::size_t i = 0; i < state.size(); ++i) {
        const auto& v = state[i].velocity;
        staging_[i] = {state[i].position, v.x * v.x + v.y * v.y + v.z * v.z};
    }
    glBindBuffer(GL_ARRAY_BUFFER, buffer_);
    glBufferSubData(GL_ARRAY_BUFFER, 0, staging_.size() * sizeof(Vertex), staging_.data());
}

void Renderer::draw(const glm::mat4& projection_view, float point_size) const {
    glEnable(GL_PROGRAM_POINT_SIZE);
    glUseProgram(program_);
    glUniformMatrix4fv(matrix_location_, 1, GL_FALSE, glm::value_ptr(projection_view));
    glUniform1f(size_location_, point_size);
    glBindVertexArray(array_);
    glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(count_));
    glBindVertexArray(0);
}

} // namespace flux
