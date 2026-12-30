#define SDL_MAIN_USE_CALLBACKS
#include <SDL3/SDL_main.h>
#include <SDL3/SDL.h>

#include <vector>
#include <random>

constexpr int windowSize{ 1000 };
constexpr int numParticles{ 1000 };

std::mt19937 rng{ std::random_device{}() };
std::uniform_real_distribution<float> dist01{ 0.0f, 1.0f };

using Color = std::array<float, 3>;

constexpr auto colors{
    std::to_array<Color>({
        { 1.f, 0.f, 0.f },
        { 0.f, 1.f, 0.f },
        { 0.f, 0.f, 1.f },
    })
};

constexpr int numColors{ colors.size() };

struct Particle {
    float x, y; // vertex
    float vx, vy; // compute
    float r, g, b; // fragment
};

struct UniformBuffer {
    float deltaTime;
    unsigned int numParticles;
    float windowSize;
};

Uint64 lastTime{ 0 };
UniformBuffer uniforms{
    .numParticles = numParticles,
    .windowSize = windowSize
};

SDL_Window* window;
SDL_GPUDevice* device;
SDL_GPUBuffer* particleBuffer;
SDL_GPUTransferBuffer* transferBuffer;
SDL_GPUGraphicsPipeline* graphicsPipeline;


SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv) {
    window = SDL_CreateWindow("Particle Life", windowSize, windowSize, SDL_WINDOW_RESIZABLE);
    device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_MSL, false, "metal");
    SDL_ClaimWindowForGPUDevice(device, window);

    // * initialising particles
    std::vector<Particle> particles;
    for (int i{ 0 }; i < numParticles; ++i) {
        Color randomColor{ colors[static_cast<size_t>(dist01(rng) * numColors)] };

        particles.emplace_back(
            dist01(rng) * windowSize, // x
            dist01(rng) * windowSize, // y
            0.f, // vx
            0.f, // vy
            randomColor[0], // r
            randomColor[1], // g
            randomColor[2]  // b
        );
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
        .num_storage_buffers = 1, // one storage buffer to be provided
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

    // done with the code
    SDL_free(shaderCode);

    // * storing particles in storage buffer
    // read write buffer in compute shader and read-only in vertex shader
    Uint32 bufferSize{ numParticles * sizeof(Particle) };
    SDL_GPUBufferCreateInfo bufferInfo{
        .usage = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE | SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ,
        .size = bufferSize
    };
    particleBuffer = SDL_CreateGPUBuffer(device, &bufferInfo);

    // transfer the data using transfer buffer
    SDL_GPUTransferBufferCreateInfo transferInfo{
        .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD,
        .size = bufferSize
    };
    transferBuffer = SDL_CreateGPUTransferBuffer(device, &transferInfo);

    void* mapped{ SDL_MapGPUTransferBuffer(device, transferBuffer, false) };
    SDL_memcpy(mapped, particles.data(), bufferSize);
    SDL_UnmapGPUTransferBuffer(device, transferBuffer);

    SDL_GPUCommandBuffer* cmd{ SDL_AcquireGPUCommandBuffer(device) };
    SDL_GPUCopyPass* copyPass{ SDL_BeginGPUCopyPass(cmd) };

    SDL_GPUTransferBufferLocation src{ .transfer_buffer = transferBuffer, .offset = 0 };
    SDL_GPUBufferRegion dst{ .buffer = particleBuffer, .offset = 0, .size = bufferSize };
    SDL_UploadToGPUBuffer(copyPass, &src, &dst, false); // here -> transfer -> storage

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

        // begin render pass 
        SDL_GPURenderPass* renderPass{ SDL_BeginGPURenderPass(commandBuffer, &colorTargetInfo, 1, nullptr) };

        // bind the graphics pipeline
        SDL_BindGPUGraphicsPipeline(renderPass, graphicsPipeline);

        // bind vertex storage buffer
        SDL_BindGPUVertexStorageBuffers(renderPass, 0, &particleBuffer, 1);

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
    SDL_ReleaseGPUGraphicsPipeline(device, graphicsPipeline);
    SDL_ReleaseWindowFromGPUDevice(device, window);
    SDL_DestroyWindow(window);
    SDL_DestroyGPUDevice(device);
}
