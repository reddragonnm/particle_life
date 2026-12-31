#define SDL_MAIN_USE_CALLBACKS
#include <SDL3/SDL_main.h>
#include <SDL3/SDL.h>

#include <vector>
#include <random>

constexpr int windowSize{ 1000 };
constexpr int numParticles{ 30'000 };
constexpr int computeThreads{ 256 };

std::mt19937 rng{ std::random_device{}() };
std::uniform_real_distribution<float> dist01{ 0.0f, 1.0f };

using Color = std::array<float, 4>;

constexpr auto colors{
    std::to_array<Color>({
        { 1.f, 0.f, 0.f, 1.f }, // padding issues so alpha
        { 0.f, 1.f, 0.f, 1.f },
        { 0.f, 0.f, 1.f, 1.f },
    })
};

constexpr int numColors{ colors.size() };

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
};

Uint64 lastTime{ 0 };
UniformBuffer uniforms{
    .windowSize = windowSize,
    .numParticles = numParticles,
    .numColors = numColors
};

SDL_Window* window;
SDL_GPUDevice* device;

SDL_GPUBuffer* particleBuffer;
SDL_GPUBuffer* colorBuffer;
SDL_GPUBuffer* attrMatBuffer;

SDL_GPUGraphicsPipeline* graphicsPipeline;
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
    SDL_GPUComputePipelineCreateInfo computeVelInfo{
        .code_size = shaderSize,
        .code = static_cast<Uint8*>(shaderCode),
        .entrypoint = "computeShaderVelocity",
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_samplers = 0,
        .num_readonly_storage_textures = 0,
        .num_readonly_storage_buffers = 1, // for attraction matrix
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
        .entrypoint = "computeShaderPosition",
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

    // transfer the data using transfer buffer
    SDL_GPUTransferBufferCreateInfo transferInfo{
        .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
        .size = particleBufferSize + colorBufferSize + attrMatBufferSize
    };
    SDL_GPUTransferBuffer* transferBuffer{ SDL_CreateGPUTransferBuffer(device, &transferInfo) };

    Uint8* mapped{ static_cast<Uint8*>(SDL_MapGPUTransferBuffer(device, transferBuffer, false)) };
    SDL_memcpy(mapped, particles.data(), particleBufferSize);
    SDL_memcpy(mapped + particleBufferSize, colors.data(), colorBufferSize);
    SDL_memcpy(mapped + particleBufferSize + colorBufferSize, attrMat.data(), attrMatBufferSize);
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

        // * begin compute pass for velocity
        SDL_GPUStorageBufferReadWriteBinding particleBinding{
            .buffer = particleBuffer,
            .cycle = false // persist velocities etc
        };

        SDL_GPUComputePass* computePass{
            SDL_BeginGPUComputePass(commandBuffer, nullptr, 0, &particleBinding, 1)
        };

        SDL_BindGPUComputePipeline(computePass, computeVelPipeline);
        SDL_BindGPUComputeStorageBuffers(computePass, 0, &attrMatBuffer, 1);
        SDL_PushGPUComputeUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));

        Uint32 groupsX = (numParticles + computeThreads - 1) / computeThreads;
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
        SDL_GPUBuffer* buffers[]{ particleBuffer, colorBuffer };
        SDL_BindGPUVertexStorageBuffers(renderPass, 0, buffers, 2);

        // push uniform data
        SDL_PushGPUVertexUniformData(commandBuffer, 0, &uniforms, sizeof(UniformBuffer));

        // issue a draw call
        SDL_DrawGPUPrimitives(renderPass, 6, numParticles, 0, 0);

        // end the render pass
        SDL_EndGPURenderPass(renderPass);
    }

    // submit command buffer
    SDL_SubmitGPUCommandBuffer(commandBuffer);
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    if (event->type == SDL_EVENT_WINDOW_CLOSE_REQUESTED)
        return SDL_APP_SUCCESS;

    return SDL_APP_CONTINUE;
}

void SDL_AppQuit(void* appstate, SDL_AppResult result) {
    SDL_ReleaseGPUBuffer(device, particleBuffer);
    SDL_ReleaseGPUBuffer(device, colorBuffer);
    SDL_ReleaseGPUBuffer(device, attrMatBuffer);

    SDL_ReleaseGPUComputePipeline(device, computeVelPipeline);
    SDL_ReleaseGPUComputePipeline(device, computePosPipeline);

    SDL_ReleaseGPUGraphicsPipeline(device, graphicsPipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);

    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
}
