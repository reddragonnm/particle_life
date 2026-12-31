#include <metal_stdlib>
using namespace metal;

struct Particle {
    float x, y; // vertex
    float vx, vy; // compute
    uint colorID; // fragment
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
    constant UniformBuffer& u [[buffer(0)]], 
    device const Particle* particles [[buffer(1)]],
    device const float4* colors [[buffer(2)]]
) {
    Particle p = particles[instanceID];

    Vertex v;
    v.uv = quadOffsets[vertexID];

    // compute position in pixel space [0, windowSize]
    float2 pixelPos = float2(p.x, p.y) + v.uv * circleRadius;

    // convert to normalised device coordinates
    float2 ndc = (pixelPos / u.windowSize) * 2.0f - 1.0f;

    v.position = float4(ndc, 0.0f, 1.0f);
    v.color = colors[p.colorID];

    return v;
}

fragment float4 fragmentShader(Vertex v [[stage_in]]) {
    // discard pixels outside the unit circle
    if (length(v.uv) > 1.0f) {
        discard_fragment();
    }

    return v.color;
}

// uniform then read only then read write
kernel void computeShaderVelocity(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]], 
    device const float* attrMat [[buffer(1)]],
    device Particle* particles [[buffer(2)]] 
) {

}

kernel void computeShaderPosition(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]], 
    device Particle* particles [[buffer(1)]]
) {

}
