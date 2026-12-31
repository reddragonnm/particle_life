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
    float windowSize;
    uint numParticles;
    uint numColors;
};

constant float2 quadOffsets[6] = {
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
    float2(-1.0f,  1.0f),
    float2(-1.0f,  1.0f),
    float2( 1.0f, -1.0f),
    float2( 1.0f,  1.0f)
};

constant float circleRadius = 2.0f;
constant float frictionHalfLife = 0.04f;
constant float baseRadiusDivider = 10.0f;
constant float closeThreshFactor = 5.0f;
constant float rMaxFactor = 10.0f;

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
    if (id >= u.numParticles) return;

    float2 acc = 0.0f;
    Particle p = particles[id];

    float closeThresh = circleRadius * closeThreshFactor;
    float rMax = circleRadius * rMaxFactor;
    float mp = (rMax + closeThresh) / 2.0f;

    for (uint i = 0; i < u.numParticles; i++) {
        if (i == id) continue; // skip self

        Particle other = particles[i];

        float2 diff = float2(other.x - p.x, other.y - p.y);
        diff -= round(diff / u.windowSize) * u.windowSize; // toroidal wrap

        float dist = length(diff) + circleRadius / baseRadiusDivider;
        float2 direction = diff / dist;

        float attraction = 0;
        float attractionFactor = attrMat[other.colorID * u.numColors + p.colorID];

        if (dist < closeThresh) {
            attraction = (dist / closeThresh) - 1.0f;
        } else if (dist < mp) {
            attraction = (attractionFactor / (mp - closeThresh)) * (dist - closeThresh);
        } else if (dist < rMax) {
            attraction = attractionFactor - ((attractionFactor / (rMax - mp)) * (dist - mp));
        }

        acc += direction * attraction * rMax;
    }

    float frictionFactor = pow(0.5f, u.deltaTime / frictionHalfLife);
    p.vx = p.vx * frictionFactor + acc.x * u.deltaTime;
    p.vy = p.vy * frictionFactor + acc.y * u.deltaTime;
    particles[id] = p;
}

kernel void computeShaderPosition(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]], 
    device Particle* particles [[buffer(1)]]
) {
    if (id >= u.numParticles) return;

    Particle p = particles[id];

    p.x = fmod(p.x + p.vx * u.deltaTime + u.windowSize, u.windowSize);
    p.y = fmod(p.y + p.vy * u.deltaTime + u.windowSize, u.windowSize);

    particles[id] = p;
}
