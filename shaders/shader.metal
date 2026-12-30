#include <metal_stdlib>
using namespace metal;

struct Particle {
    float x, y; // vertex
    float vx, vy; // compute
    float r, g, b; // fragment
};

struct Vertex {
    float4 position [[position]];
    float4 color;
    float2 uv;
};

struct UniformBuffer {
    float deltaTime;
    uint numParticles;
    float windowSize;
};

constant float2 quadOffsets[6] = {
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
    float2(-1.0f,  1.0f),
    float2(-1.0f,  1.0f),
    float2( 1.0f, -1.0f),
    float2( 1.0f,  1.0f)
};

constant float circleRadius = 3.0f;

vertex Vertex vertexShader(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    constant UniformBuffer& u [[buffer(0)]], // uniform buffers given slot 0
    device const Particle* particles [[buffer(1)]]
) {
    Particle p = particles[instanceID];

    Vertex v;
    v.uv = quadOffsets[vertexID];

    // compute position in pixel space [0, windowSize]
    float2 pixelPos = float2(p.x, p.y) + v.uv * circleRadius;

    // convert pixel space -> NDC [-1, 1] (with y pointing up)
    float2 ndc = (pixelPos / u.windowSize) * 2.0f - 1.0f;

    v.position = float4(ndc, 0.0f, 1.0f);
    v.color    = float4(p.r, p.g, p.b, 1.0f);

    return v;
}

fragment float4 fragmentShader(Vertex v [[stage_in]]) {
    // discard pixels outside the unit circle
    if (length(v.uv) > 1.0f) {
        discard_fragment();
    }

    return v.color;
}

kernel void computeShader() {

}
