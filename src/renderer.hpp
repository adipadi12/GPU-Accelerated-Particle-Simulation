#pragma once

#include "flux/render_vertex.hpp"

#include <glad/gl.h>
#include <glm/mat4x4.hpp>

namespace flux {

class Renderer {
public:
    Renderer();
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    void resize(std::size_t count);
    void upload(std::span<const Particle> state);
    void draw(const glm::mat4& projection_view, float point_size) const;
    GLuint buffer() const { return buffer_; }

private:
    GLuint program_{}, array_{}, buffer_{};
    GLint matrix_location_{}, size_location_{};
    std::size_t count_{};
    std::vector<Vertex> staging_;
};

} // namespace flux
