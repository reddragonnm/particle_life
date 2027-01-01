#define SDL_MAIN_USE_CALLBACKS
#include <SDL3/SDL_main.h>
#include <SDL3/SDL.h>
#include <SDL3_ttf/SDL_ttf.h>

#include <vector>
#include <random>
#include <utility>
#include <string>
#include <array>
#include <algorithm>

constexpr int windowSize{ 1000 };
constexpr int numParticles{ 100'000 };
constexpr int computeThreads{ 256 };
constexpr int numColors{ 5 };
constexpr float circleRadius = 2.0f;
constexpr float rMaxFactor = 10.0f;
constexpr int gridDim{ static_cast<int>(windowSize / (circleRadius * rMaxFactor)) };
constexpr int numCells{ gridDim * gridDim };
constexpr int numSubsteps{ 1 };

std::mt19937 rng{ std::random_device{}() };
std::uniform_real_distribution<float> dist01{ 0.0f, 1.0f };

using Color = std::array<float, 4>;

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
int startCounter{ 1 };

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

SDL_GPUComputePipeline* createComputePipeline(
    const void* shaderCode,
    size_t shaderSize,
    const char* entrypoint,
    Uint32 numReadOnly,
    Uint32 numReadWrite,
    Uint32 threadCountX = computeThreads
) {
    SDL_GPUComputePipelineCreateInfo info{
        .code_size = shaderSize,
        .code = static_cast<const Uint8*>(shaderCode),
        .entrypoint = entrypoint,
        .format = SDL_GPU_SHADERFORMAT_MSL,
        .num_readonly_storage_buffers = numReadOnly,
        .num_readwrite_storage_buffers = numReadWrite,
        .num_uniform_buffers = 1,
        .threadcount_x = threadCountX,
        .threadcount_y = 1,
        .threadcount_z = 1
    };
    return SDL_CreateGPUComputePipeline(device, &info);
}

SDL_GPUBuffer* createBuffer(SDL_GPUBufferUsageFlags usage, Uint32 size) {
    SDL_GPUBufferCreateInfo info{ .usage = usage, .size = size };
    return SDL_CreateGPUBuffer(device, &info);
}

struct UploadItem {
    SDL_GPUBuffer* buffer;
    const void* data;
    Uint32 size;
};

void uploadBuffers(std::initializer_list<UploadItem> items) {
    Uint32 totalSize{ 0 };
    for (auto& [buf, data, size] : items)
        totalSize += size;

    SDL_GPUTransferBufferCreateInfo info{ .usage = SDL_GPU_TRANSFERBUFFERUSAGE_UPLOAD, .size = totalSize };
    SDL_GPUTransferBuffer* transfer{ SDL_CreateGPUTransferBuffer(device, &info) };
    Uint8* mapped{ static_cast<Uint8*>(SDL_MapGPUTransferBuffer(device, transfer, false)) };

    SDL_GPUCommandBuffer* cmd{ SDL_AcquireGPUCommandBuffer(device) };
    SDL_GPUCopyPass* copyPass{ SDL_BeginGPUCopyPass(cmd) };

    Uint32 offset{ 0 };
    for (auto& [buffer, data, size] : items) {
        SDL_memcpy(mapped + offset, data, size);
        SDL_GPUTransferBufferLocation src{ .transfer_buffer = transfer, .offset = offset };
        SDL_GPUBufferRegion dst{ .buffer = buffer, .offset = 0, .size = size };
        SDL_UploadToGPUBuffer(copyPass, &src, &dst, false);
        offset += size;
    }

    SDL_UnmapGPUTransferBuffer(device, transfer);
    SDL_EndGPUCopyPass(copyPass);
    SDL_SubmitGPUCommandBuffer(cmd);
    SDL_ReleaseGPUTransferBuffer(device, transfer);
}

void dispatchComputePass(
    SDL_GPUCommandBuffer* cmd,
    SDL_GPUComputePipeline* pipeline,
    std::initializer_list<SDL_GPUBuffer*> readOnlyBuffers,
    std::initializer_list<SDL_GPUBuffer*> readWriteBuffers,
    Uint32 groupsX
) {
    std::vector<SDL_GPUStorageBufferReadWriteBinding> rwBindings;
    for (SDL_GPUBuffer* buf : readWriteBuffers) {
        rwBindings.push_back({ .buffer = buf, .cycle = false });
    }

    SDL_GPUComputePass* pass{
        SDL_BeginGPUComputePass(cmd, nullptr, 0, rwBindings.data(), static_cast<Uint32>(rwBindings.size()))
    };
    SDL_BindGPUComputePipeline(pass, pipeline);

    if (readOnlyBuffers.size() > 0)
        SDL_BindGPUComputeStorageBuffers(pass, 0, readOnlyBuffers.begin(), static_cast<Uint32>(readOnlyBuffers.size()));

    SDL_PushGPUComputeUniformData(cmd, 0, &uniforms, sizeof(UniformBuffer));
    SDL_DispatchGPUCompute(pass, groupsX, 1, 1);
    SDL_EndGPUComputePass(pass);
}

std::vector<Particle> getRandomParticles() {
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
    return std::move(particles);
}

std::vector<Particle> getTextParticles(const std::string& text, TTF_Font* font) {
    std::vector<Particle> particles;
    if (text.empty() || !font) return particles;

    // render text on another surface
    TTF_SetFontWrapAlignment(font, TTF_HORIZONTAL_ALIGN_CENTER);
    TTF_SetFontStyle(font, TTF_STYLE_BOLD);
    SDL_Surface* surf = TTF_RenderText_Blended_Wrapped(
        font,
        text.c_str(),
        text.size(),
        { 255, 255, 255, 255 },
        0 // 0 = wrap only on explicit '\n'
    );

    SDL_LockSurface(surf);
    const auto* pixels = static_cast<const Uint8*>(surf->pixels);
    const int w = surf->w;
    const int h = surf->h;

    std::vector<std::pair<float, float>> targets;
    for (int y = 0; y < h; ++y) {
        const Uint8* row = pixels + y * surf->pitch;
        for (int x = 0; x < w; ++x) {
            Uint8 alpha = row[x * 4 + 3];
            if (alpha > 128) // pixel belongs to a letter
                targets.emplace_back(x, y);
        }
    }

    SDL_UnlockSurface(surf);
    SDL_DestroySurface(surf);

    // scale & center the sampled text to fit 80% of windowSize
    float scale = std::min(
        (windowSize * 0.8f) / static_cast<float>(w),
        (windowSize * 0.8f) / static_cast<float>(h)
    );
    float drawW = w * scale;
    float drawH = h * scale;
    float offsetX = (windowSize - drawW) * 0.5f;
    float offsetY = (windowSize - drawH) * 0.5f;

    // spawn numParticles across the text pixels
    for (int i{ 0 }; i < numParticles; ++i) {
        size_t tIdx = static_cast<size_t>(dist01(rng) * targets.size());
        auto [px, py] = targets[tIdx];

        particles.emplace_back(
            offsetX + px * scale,
            offsetY + (h - 1 - py) * scale,
            0.f,
            0.f,
            static_cast<size_t>(dist01(rng) * numColors)
        );
    }

    return particles;
}

SDL_AppResult SDL_AppInit(void** appstate, int argc, char** argv) {
    window = SDL_CreateWindow("Particle Life", windowSize, windowSize, SDL_WINDOW_RESIZABLE);
    device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_MSL, false, "metal");
    SDL_ClaimWindowForGPUDevice(device, window);

    if (!TTF_Init()) {
        SDL_Log("TTF_Init failed: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    TTF_Font* font = TTF_OpenFont("/System/Library/Fonts/Helvetica.ttc", 72.0f);
    if (!font) {
        SDL_Log("TTF_OpenFont failed: %s", SDL_GetError());
        return SDL_APP_FAILURE;
    }

    // * initialising particles
    // std::vector<Particle> particles = getRandomParticles();
    std::vector<Particle> particles = getTextParticles("Hello\nWorld", font);
    TTF_CloseFont(font);

    // * initialising colors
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
    computeCountPipeline = createComputePipeline(shaderCode, shaderSize, "computeCount", 1, 1);
    computeScanResetPipeline = createComputePipeline(shaderCode, shaderSize, "computeScanAndReset", 0, 3, 1);
    computeScatterPipeline = createComputePipeline(shaderCode, shaderSize, "computeScatter", 1, 2);
    computeVelPipeline = createComputePipeline(shaderCode, shaderSize, "computeVelocity", 2, 1);
    computePosPipeline = createComputePipeline(shaderCode, shaderSize, "computePosition", 0, 1);

    // done with the code
    SDL_free(shaderCode);

    // * storing particles in storage buffer
    constexpr auto rwCompute = SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ | SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_WRITE;
    constexpr auto rwParticle = rwCompute | SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ;

    particleBuffer = createBuffer(rwParticle, numParticles * sizeof(Particle));
    sortedParticleBuffer = createBuffer(rwParticle, numParticles * sizeof(Particle));
    colorBuffer = createBuffer(SDL_GPU_BUFFERUSAGE_GRAPHICS_STORAGE_READ, numColors * sizeof(Color));
    attrMatBuffer = createBuffer(SDL_GPU_BUFFERUSAGE_COMPUTE_STORAGE_READ, numColors * numColors * sizeof(float));
    cellCountBuffer = createBuffer(rwCompute, numCells * sizeof(Uint32));
    cellStartBuffer = createBuffer(rwCompute, (numCells + 1) * sizeof(Uint32));
    cellCursorBuffer = createBuffer(rwCompute, numCells * sizeof(Uint32));

    // transfer the data using transfer buffer
    uploadBuffers({
        { particleBuffer,  particles.data(), static_cast<Uint32>(numParticles * sizeof(Particle)) },
        { colorBuffer,     colors.data(),    static_cast<Uint32>(numColors * sizeof(Color)) },
        { attrMatBuffer,   attrMat.data(),   static_cast<Uint32>(numColors * numColors * sizeof(float)) },
        { cellCountBuffer, cellCount.data(), static_cast<Uint32>(numCells * sizeof(Uint32)) }
        });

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

        // * begin compute pass for count
        Uint32 groupsX{ (numParticles + computeThreads - 1) / computeThreads };

        if (startCounter != 0) {
            for (int s{ 0 }; s < numSubsteps; s++) {
                dispatchComputePass(commandBuffer, computeCountPipeline, { particleBuffer }, { cellCountBuffer }, 1 * groupsX);
                dispatchComputePass(commandBuffer, computeScanResetPipeline, {}, { cellCountBuffer, cellStartBuffer, cellCursorBuffer }, 1);
                dispatchComputePass(commandBuffer, computeScatterPipeline, { particleBuffer }, { cellCursorBuffer, sortedParticleBuffer }, groupsX);
                dispatchComputePass(commandBuffer, computeVelPipeline, { attrMatBuffer, cellStartBuffer }, { sortedParticleBuffer }, groupsX);
                dispatchComputePass(commandBuffer, computePosPipeline, {}, { sortedParticleBuffer }, groupsX);
                std::swap(particleBuffer, sortedParticleBuffer);
            }

            startCounter--;
            if (startCounter == -1000) startCounter = -1;
        }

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
    }

    // submit command buffer
    SDL_SubmitGPUCommandBuffer(commandBuffer);
    return SDL_APP_CONTINUE;
}

SDL_AppResult SDL_AppEvent(void* appstate, SDL_Event* event) {
    if (event->type == SDL_EVENT_WINDOW_CLOSE_REQUESTED || event->type == SDL_EVENT_QUIT)
        return SDL_APP_SUCCESS;

    if (event->type == SDL_EVENT_KEY_DOWN && !event->key.repeat) {
        if (event->key.key == SDLK_SPACE) {
            if (startCounter == 0) startCounter--;
            else startCounter = 1;
        }
    }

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

    TTF_Quit();
}
