#define SDL_MAIN_USE_CALLBACKS
#include <SDL3/SDL_main.h>
#include <SDL3/SDL.h>

#include <vector>
#include <random>
#include <utility>

constexpr int windowSize{ 1000 };
constexpr int numParticles{ 50'000 };
constexpr int computeThreads{ 256 };

std::mt19937 rng{ std::random_device{}() };
std::uniform_real_distribution<float> dist01{ 0.0f, 1.0f };

using Color = std::array<float, 4>;

constexpr int numColors{ 5 };
constexpr float circleRadius = 2.0f;
constexpr float rMaxFactor = 10.0f;
constexpr int gridDim{ windowSize / static_cast<int>(circleRadius * rMaxFactor) };
constexpr int numCells{ gridDim * gridDim };

struct Particle {
    float x, y; // vertex
    float vx, vy; // compute
    unsigned int colorID; // fragment
};

struct UniformBuffer {
    float deltaTime;
    float windowSize;
    unsigned int numParticles;
    unsigned int numColors;
    float circleRadius;
    float rMaxFactor;
    unsigned int numCells;
};

UniformBuffer uniforms{
    .windowSize = windowSize,
    .numParticles = numParticles,
    .numColors = numColors,
    .circleRadius = circleRadius,
    .rMaxFactor = rMaxFactor,
    .numCells = numCells
};

Uint64 lastTime{ 0 };
int frameCount{ 0 };
float fpsTimer{ 0.0f };

SDL_Window* window;
SDL_GPUDevice* device;

SDL_GPUBuffer* particleBuffer;
SDL_GPUBuffer* sortedParticleBuffer;
SDL_GPUBuffer* colorBuffer;
SDL_GPUBuffer* attrMatBuffer;
SDL_GPUBuffer* cellCountBuffer;
SDL_GPUBuffer* cellStartBuffer;
SDL_GPUBuffer* cellCursorBuffer;

SDL_GPUGraphicsPipeline* graphicsPipeline;
SDL_GPUComputePipeline* computeCountPipeline;
SDL_GPUComputePipeline* computeScanResetPipeline;
SDL_GPUComputePipeline* computeScatterPipeline;
SDL_GPUComputePipeline* computeVelPipeline;
SDL_GPUComputePipeline* computePosPipeline;


SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv) {
    window = SDL_CreateWindow("Particle Life", windowSize, windowSize, SDL_WINDOW_RESIZABLE);
    device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_MSL, false, "metal");
    SDL_ClaimWindowForGPUDevice(device, window);

    // * initialising particles
    std::vector<Particle> particles;
    for (int i{ 0 }; i < numParticles; ++i) {
        particles.emplace_back(
            dist01(rng) * windowSize, // x
            dist01(rng) * windowSize, // y
            // 0.f, // vx
            // 0.f, // vy
            100 * (dist01(rng) * 2 - 1.f),
            100 * (dist01(rng) * 2 - 1.f),
            static_cast<size_t>(dist01(rng) * numColors)
        );
    }

    std::array<float, numColors* numColors> attrMat;
    for (int i{ 0 }; i < numColors * numColors; ++i) {
        attrMat[i] = dist01(rng) * 2 - 1.f;
    }

    std::array<Color, numColors> colors;
    for (int i{ 0 }; i < numColors; ++i) {
        colors[i] = { dist01(rng), dist01(rng), dist01(rng), 1.0f };
    }

    std::vector<Uint32> cellCount(numCells, 0);
    std::vector<Uint32> cellStart(numCells + 1, 0);
    std::vector<Uint32> cellCursor(numCells, 0);

    // * shaders
    size_t shaderSize;
    void* shaderCode{ SDL_LoadFile("shaders/shader.metal", &shaderSize) };

    // load vertex shader
    SDL_GPUShaderCreateInfo vertexShaderInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "vertexShader",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .stage = SDL_GPU_SHADERSTAGE_VERTEX,
        .num_samplers = 0,
        .num_storage_textures = 0,
        .num_storage_buffers = 2, // two storage buffers to be provided
        .num_uniform_buffers = 1,
    };
    SDL_GPUShader* vertexShader{ SDL_CreateGPUShader(device, &vertexShaderInfo) };

    // load fragment shader
    SDL_GPUShaderCreateInfo fragmentShaderInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "fragmentShader",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .stage = SDL_GPU_SHADERSTAGE_FRAGMENT,
        .num_samplers = 0,
        .num_storage_textures = 0,
        .num_storage_buffers = 0,
        .num_uniform_buffers = 0,
    };
    SDL_GPUShader* fragmentShader{ SDL_CreateGPUShader(device, &fragmentShaderInfo) };

    // load compute shader
    SDL_GPUComputePipelineCreateInfo computeCountInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computeCount",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 1, // for particles
        .num_readwrite_storage_textures = 0,
        .num_readwrite_storage_buffers = 1, // for cellCount
        .num_uniform_buffers = 1,
        .threadcount_x = computeThreads,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    computeCountPipeline = SDL_CreateGPUComputePipeline(device, &computeCountInfo);

    SDL_GPUComputePipelineCreateInfo computeScanResetInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computeScanAndReset",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 0,
        .num_readwrite_storage_textures = 0,
        .num_readwrite_storage_buffers = 3, // cellCount, cellStart, cellCursor
        .num_uniform_buffers = 1,
        .threadcount_x = 1,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    computeScanResetPipeline = SDL_CreateGPUComputePipeline(device, &computeScanResetInfo);

    SDL_GPUComputePipelineCreateInfo computeScatterInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computeScatter",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 1, // for particles
        .num_readwrite_storage_textures = 0,
        .num_readwrite_storage_buffers = 2, // cellCursor, sortedParticles
        .num_uniform_buffers = 1,
        .threadcount_x = computeThreads,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    computeScatterPipeline = SDL_CreateGPUComputePipeline(device, &computeScatterInfo);

    SDL_GPUComputePipelineCreateInfo computeVelInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computeVelocity",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 2, // for attraction matrix and cellStart
        .num_readwrite_storage_textures = 0,
        .num_readwrite_storage_buffers = 1, // for particles
        .num_uniform_buffers = 1, // matches Uniforms
        .threadcount_x = computeThreads,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    computeVelPipeline = SDL_CreateGPUComputePipeline(device, &computeVelInfo);

    SDL_GPUComputePipelineCreateInfo computePosInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computePosition",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 0, // for attraction matrix
        .num_readwrite_storage_textures = 0,
        .num_readwrite_storage_buffers = 1, // for particles
        .num_uniform_buffers = 1, // matches Uniforms
        .threadcount_x = computeThreads,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    computePosPipeline = SDL_CreateGPUComputePipeline(device, &computePosInfo);

    // done with the code
    SDL_free(shaderCode);

    // * storing particles in storage buffer
    // read write buffer in compute shader and read-only in vertex shader
    Uint32 particleBufferSize{ numParticles * sizeof(Particle) };
    SDL_GPUBufferCreateInfo bufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ,
        .size = particleBufferSize
    };
    particleBuffer = SDL_CreateGPUBuffer(device, &bufferInfo);
    sortedParticleBuffer = SDL_CreateGPUBuffer(device, &bufferInfo);

    // pass actual colors to vertex shader
    Uint32 colorBufferSize{ numColors * sizeof(Color) };
    SDL_GPUBufferCreateInfo colorBufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ,
        .size = colorBufferSize
    };
    colorBuffer = SDL_CreateGPUBuffer(device, &colorBufferInfo);

    // pass attraction matrix to compute shader as readonly
    Uint32 attrMatBufferSize{ numColors * numColors * sizeof(float) };
    SDL_GPUBufferCreateInfo attrMatBufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ,
        .size = attrMatBufferSize
    };
    attrMatBuffer = SDL_CreateGPUBuffer(device, &attrMatBufferInfo);

    // spatial grid buffers
    Uint32 cellCountBufferSize{ static_cast<Uint32>(cellCount.size() * sizeof(Uint32)) };
    SDL_GPUBufferCreateInfo cellCountBufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE,
        .size = cellCountBufferSize
    };
    cellCountBuffer = SDL_CreateGPUBuffer(device, &cellCountBufferInfo);

    Uint32 cellStartBufferSize{ static_cast<Uint32>(cellStart.size() * sizeof(Uint32)) };
    SDL_GPUBufferCreateInfo cellStartBufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE,
        .size = cellStartBufferSize
    };
    cellStartBuffer = SDL_CreateGPUBuffer(device, &cellStartBufferInfo);

    Uint32 cellCursorBufferSize{ static_cast<Uint32>(cellCursor.size() * sizeof(Uint32)) };
    SDL_GPUBufferCreateInfo cellCursorBufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE,
        .size = cellCursorBufferSize
    };
    cellCursorBuffer = SDL_CreateGPUBuffer(device, &cellCursorBufferInfo);

    // transfer the data using transfer buffer
    SDL_GPUTransferBufferCreateInfo transferInfo{
        .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
        .size = particleBufferSize + colorBufferSize + attrMatBufferSize + cellCountBufferSize
    };
    SDL_GPUTransferBuffer* transferBuffer{ SDL_CreateGPUTransferBuffer(device, &transferInfo) };

    Uint8* mapped{ static_cast<Uint8*>(SDL_MapGPUTransferBuffer(device, transferBuffer, false)) };
    SDL_memcpy(mapped, particles.data(), particleBufferSize);
    SDL_memcpy(mapped + particleBufferSize, colors.data(), colorBufferSize);
    SDL_memcpy(mapped + particleBufferSize + colorBufferSize, attrMat.data(), attrMatBufferSize);
    SDL_memcpy(mapped + particleBufferSize + colorBufferSize + attrMatBufferSize, cellCount.data(), cellCountBufferSize);
    SDL_UnmapGPUTransferBuffer(device, transferBuffer);

    SDL_GPUCommandBuffer* cmd{ SDL_AcquireGPUCommandBuffer(device) };
    SDL_GPUCopyPass* copyPass{ SDL_BeginGPUCopyPass(cmd) };

    // particles starts at offset 0 in transfer buffer
    SDL_GPUTransferBufferLocation particleSrc{ .transfer_buffer = transferBuffer, .offset = 0 };
    SDL_GPUBufferRegion particleDst{ .buffer = particleBuffer, .offset = 0, .size = particleBufferSize };
    SDL_UploadToGPUBuffer(copyPass, &particleSrc, &particleDst, false);

    // colors starts right after particles in transfer buffer
    SDL_GPUTransferBufferLocation colorSrc{ .transfer_buffer = transferBuffer, .offset = particleBufferSize };
    SDL_GPUBufferRegion colorDst{ .buffer = colorBuffer, .offset = 0, .size = colorBufferSize };
    SDL_UploadToGPUBuffer(copyPass, &colorSrc, &colorDst, false);

    SDL_GPUTransferBufferLocation attrMatSrc{ .transfer_buffer = transferBuffer, .offset = particleBufferSize + colorBufferSize };
    SDL_GPUBufferRegion attrMatDst{ .buffer = attrMatBuffer, .offset = 0, .size = attrMatBufferSize };
    SDL_UploadToGPUBuffer(copyPass, &attrMatSrc, &attrMatDst, false);

    SDL_GPUTransferBufferLocation cellCountSrc{ .transfer_buffer = transferBuffer, .offset = particleBufferSize + colorBufferSize + attrMatBufferSize };
    SDL_GPUBufferRegion cellCountDst{ .buffer = cellCountBuffer, .offset = 0, .size = cellCountBufferSize };
    SDL_UploadToGPUBuffer(copyPass, &cellCountSrc, &cellCountDst, false);

    SDL_EndGPUCopyPass(copyPass);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transferBuffer);

    // * initialise graphics pipeline
    // describe the color target
    SDL_GPUColorTargetDescription colorTargetDescription{
        .format = SDL_GetGPUSwapchainTextureFormat(device, window)
    };

    SDL_GPUGraphicsPipelineCreateInfo pipelineInfo{
        .vertex_shader = vertexShader, // bind shaders
        .fragment_shader = fragmentShader,
        .vertex_input_state = {
            .num_vertex_buffers = 0,
            .num_vertex_attributes = 0,
        },
        .primitive_type = SDL_GPU_PRIMITIVETYPE_TRIANGLELIST, // draw triangles
        .target_info = {
            .color_target_descriptions = &colorTargetDescription,
            .num_color_targets = 1
        }
    };

    // create the pipeline
    graphicsPipeline = SDL_CreateGPUGraphicsPipeline(device, &pipelineInfo);

    // don't need to store the shaders after pipeline creation
    SDL_ReleaseGPUShader(device, vertexShader);
    SDL_ReleaseGPUShader(device, fragmentShader);

    lastTime = SDL_GetTicksNS();
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppIterate(void* appstate) {
    SDL_GPUCommandBuffer* commandBuffer{ SDL_AcquireGPUCommandBuffer(device) };

    SDL_GPUTexture* swapchainTexture;
    Uint32 width, height;
    SDL_WaitAndAcquireGPUSwapchainTexture(commandBuffer, window, &swapchainTexture, &width, &height);

    if (swapchainTexture) { // end frame early if swapchain texture not available
        // create color target
        SDL_GPUColorTargetInfo colorTargetInfo{
            .texture = swapchainTexture,
            .clear_color = { 0.f, 0.f, 0.f, 1.f },
            .load_op = SDL_GPU_LOADOP_CLEAR,
            .store_op = SDL_GPU_STOREOP_STORE,
        };

        Uint64 now{ SDL_GetTicksNS() };
        uniforms.deltaTime = static_cast<float>(now - lastTime) * 1e-9f;
        lastTime = now;

        // print FPS every 60 frames
        ++frameCount;
        fpsTimer += uniforms.deltaTime;
        if (frameCount >= 60) {
            float fps{ frameCount / fpsTimer };

            char title[64];
            SDL_snprintf(title, sizeof(title), "Particle Life | %.1f FPS", fps);
            SDL_SetWindowTitle(window, title);

            frameCount = 0;
            fpsTimer = 0.0f;
        }

        Uint32 groupsX = (numParticles + computeThreads - 1) / computeThreads;

        // * begin compute pass for count
        SDL_GPUStorageBufferReadWriteBinding countBinding{
            .buffer = cellCountBuffer,
            .cycle = false
        };
        SDL_GPUComputePass* countPass{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, &countBinding, 1)
        };
        SDL_BindGPUComputePipeline(countPass, computeCountPipeline);
        SDL_BindGPUComputeStorageBuffers(countPass, 0, &particleBuffer, 1);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));
        SDL_DispatchGPUCompute(countPass, groupsX, 1, 1);
        SDL_EndGPUComputePass(countPass);

        // * begin compute pass for scan and reset
        SDL_GPUStorageBufferReadWriteBinding scanBindings[]{
            { .buffer = cellCountBuffer, .cycle = false },
            { .buffer = cellStartBuffer, .cycle = false },
            { .buffer = cellCursorBuffer, .cycle = false }
        };
        SDL_GPUComputePass* scanPass{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, scanBindings, 3)
        };
        SDL_BindGPUComputePipeline(scanPass, computeScanResetPipeline);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));
        SDL_DispatchGPUCompute(scanPass, 1, 1, 1);
        SDL_EndGPUComputePass(scanPass);

        // * begin compute pass for scatter
        SDL_GPUStorageBufferReadWriteBinding scatterBindings[]{
            { .buffer = cellCursorBuffer, .cycle = false },
            { .buffer = sortedParticleBuffer, .cycle = false }
        };
        SDL_GPUComputePass* scatterPass{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, scatterBindings, 2)
        };
        SDL_BindGPUComputePipeline(scatterPass, computeScatterPipeline);
        SDL_BindGPUComputeStorageBuffers(scatterPass, 0, &particleBuffer, 1);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));
        SDL_DispatchGPUCompute(scatterPass, groupsX, 1, 1);
        SDL_EndGPUComputePass(scatterPass);

        // * begin compute pass for velocity
        SDL_GPUStorageBufferReadWriteBinding particleBinding{
            .buffer = sortedParticleBuffer,
            .cycle = false // persist velocities etc
        };

        SDL_GPUComputePass* computePass{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, &particleBinding, 1)
        };

        SDL_BindGPUComputePipeline(computePass, computeVelPipeline);
        SDL_GPUBuffer* velReadOnlyBuffers[]{ attrMatBuffer, cellStartBuffer };
        SDL_BindGPUComputeStorageBuffers(computePass, 0, velReadOnlyBuffers, 2);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));

        SDL_DispatchGPUCompute(computePass, groupsX, 1, 1);
        SDL_EndGPUComputePass(computePass);

        // * begin compute pass for position
        SDL_GPUComputePass* computePass2{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, &particleBinding, 1)
        };

        SDL_BindGPUComputePipeline(computePass2, computePosPipeline);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));

        SDL_DispatchGPUCompute(computePass2, groupsX, 1, 1);
        SDL_EndGPUComputePass(computePass2);

        // * begin render pass 
        SDL_GPURenderPass* renderPass{ SDL_BeginGPURenderPass(commandBuffer, &colorTargetInfo, 1, nullptr) };

        // bind the graphics pipeline
        SDL_BindGPUGraphicsPipeline(renderPass, graphicsPipeline);

        // bind vertex storage buffer
        SDL_GPUBuffer* buffers[]{ sortedParticleBuffer, colorBuffer };
        SDL_BindGPUVertexStorageBuffers(renderPass, 0, buffers, 2);

        // push uniform data
        SDL_PushGPUVertexUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));

        // issue a draw call
        SDL_DrawGPUPrimitives(renderPass, 6, numParticles, 0, 0);

        // end the render pass
        SDL_EndGPURenderPass(renderPass);

        std::swap(particleBuffer, sortedParticleBuffer);
    }

    // submit command buffer
    SDL_SubmitGPUCommandBuffer(commandBuffer);
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    if (event->type == SDL_EVENT_WINDOW_CLOSE_REQUESTED || event->type == SDL_EVENT_QUIT)
        return SDL_APP_SUCCESS;

    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    SDL_ReleaseGPUBuffer(device, particleBuffer);
    SDL_ReleaseGPUBuffer(device, sortedParticleBuffer);
    SDL_ReleaseGPUBuffer(device, colorBuffer);
    SDL_ReleaseGPUBuffer(device, attrMatBuffer);
    SDL_ReleaseGPUBuffer(device, cellCountBuffer);
    SDL_ReleaseGPUBuffer(device, cellStartBuffer);
    SDL_ReleaseGPUBuffer(device, cellCursorBuffer);

    SDL_ReleaseGPUComputePipeline(device, computeCountPipeline);
    SDL_ReleaseGPUComputePipeline(device, computeScanResetPipeline);
    SDL_ReleaseGPUComputePipeline(device, computeScatterPipeline);
    SDL_ReleaseGPUComputePipeline(device, computeVelPipeline);
    SDL_ReleaseGPUComputePipeline(device, computePosPipeline);

    SDL_ReleaseGPUGraphicsPipeline(device, graphicsPipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);

    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
}
