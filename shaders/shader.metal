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
    float circleRadius;
    float rMaxFactor;
    uint numCells;
};

constant float2 quadOffsets[6] = {
    float2(-1.0f, -1.0f),
    float2( 1.0f, -1.0f),
    float2(-1.0f,  1.0f),
    float2(-1.0f,  1.0f),
    float2( 1.0f, -1.0f),
    float2( 1.0f,  1.0f)
};

constant float frictionHalfLife = 0.04f;
constant float baseRadiusDivider = 10.0f;
constant float closeThreshFactor = 5.0f;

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
    float2 pixelPos = float2(p.x, p.y) + v.uv * u.circleRadius;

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

uint getCellId(Particle p, constant UniformBuffer& u) {
    float cellSize = u.circleRadius * u.rMaxFactor;
    uint gridDim = uint(u.windowSize / cellSize);

    uint cx = min(uint(max(p.x, 0.0f) / cellSize), gridDim - 1u);
    uint cy = min(uint(max(p.y, 0.0f) / cellSize), gridDim - 1u);

    return cy * gridDim + cx;
}

kernel void computeCount(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]],
    device const Particle* particles [[buffer(1)]],
    device atomic_uint* cellCount [[buffer(2)]]
) {
    if (id >= u.numParticles) return;

    Particle p = particles[id];
    uint c = getCellId(p, u);
    atomic_fetch_add_explicit(&cellCount[c], 1u, memory_order_relaxed);
}

kernel void computeScanAndReset(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]],
    device uint* cellCount [[buffer(1)]],
    device uint* cellStart [[buffer(2)]],
    device uint* cellCursor [[buffer(3)]]
) {
    if (id != 0) return; // only one thread

    uint s = 0;
    for (uint c = 0; c < u.numCells; ++c) {
        uint count = cellCount[c];

        cellStart[c] = s;
        cellCursor[c] = s;
        cellCount[c] = 0;

        s += count;
    }

    cellStart[u.numCells] = s;
}

kernel void computeScatter(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]],
    device const Particle* particles [[buffer(1)]],
    device atomic_uint* cellCursor [[buffer(2)]],
    device Particle* sortedParticles [[buffer(3)]]
) {
    if (id >= u.numParticles) return;

    Particle p = particles[id];
    uint cellId = getCellId(p, u);

    uint slot = atomic_fetch_add_explicit(&cellCursor[cellId], 1u, memory_order_relaxed);
    sortedParticles[slot] = p;
}

// uniform then read only then read write
kernel void computeVelocity(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]], 
    device const float* attrMat [[buffer(1)]],
    device const uint* cellStart [[buffer(2)]],
    device Particle* sortedParticles [[buffer(3)]]
) { 
    if (id >= u.numParticles) return;

    float2 acc = 0.0f;
    Particle p = sortedParticles[id];

    float closeThresh = u.circleRadius * closeThreshFactor;
    float rMax = u.circleRadius * u.rMaxFactor;
    float mp = (rMax + closeThresh) / 2.0f;

    float cellSize = u.circleRadius * u.rMaxFactor;
    uint gridDim = uint(u.windowSize / cellSize);

    int cx = int(min(uint(max(p.x, 0.0f) / cellSize), gridDim - 1u));
    int cy = int(min(uint(max(p.y, 0.0f) / cellSize), gridDim - 1u));

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            // toroidal cell wrap
            int nx = (cx + dx + int(gridDim)) % int(gridDim);
            int ny = (cy + dy + int(gridDim)) % int(gridDim);
            uint nCellId = uint(ny) * gridDim + uint(nx);

            uint start = cellStart[nCellId];
            uint end = cellStart[nCellId + 1];

            for (uint i = start; i < end; ++i) {
                if (i == id) continue; // skip self

                Particle other = sortedParticles[i];

                float2 diff = float2(other.x - p.x, other.y - p.y);
                diff -= round(diff / u.windowSize) * u.windowSize; // toroidal wrap

                float dist = length(diff) + u.circleRadius / baseRadiusDivider;
                if (dist >= rMax) continue;

                float2 direction = diff / dist;

                float attraction = 0.0f;
                float attractionFactor = attrMat[other.colorID * u.numColors + p.colorID];

                if (dist < closeThresh) {
                    attraction = (dist / closeThresh) - 1.0f;
                } else if (dist < mp) {
                    attraction = (attractionFactor / (mp - closeThresh)) * (dist - closeThresh);
                } else {
                    attraction = attractionFactor - ((attractionFactor / (rMax - mp)) * (dist - mp));
                }

                acc += direction * attraction * rMax;
            }
        }
    }

    float frictionFactor = pow(0.5f, u.deltaTime / frictionHalfLife);
    p.vx = p.vx * frictionFactor + acc.x * u.deltaTime;
    p.vy = p.vy * frictionFactor + acc.y * u.deltaTime;
    sortedParticles[id] = p;
}

kernel void computePosition(
    uint id [[thread_position_in_grid]],
    constant UniformBuffer& u [[buffer(0)]], 
    device Particle* sortedParticles [[buffer(1)]]
) {
    if (id >= u.numParticles) return;

    Particle p = sortedParticles[id];

    p.x = fmod(p.x + p.vx * u.deltaTime + u.windowSize, u.windowSize);
    p.y = fmod(p.y + p.vy * u.deltaTime + u.windowSize, u.windowSize);

    sortedParticles[id] = p;
}
