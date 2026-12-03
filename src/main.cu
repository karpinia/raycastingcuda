#include <iostream>
#include <chrono>
#include <cstddef>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cstdio>
#include "cuda_utils.hpp"
#include "parser.hpp"
#include "kernels.cuh"

// Stałe i wskaźniki do 4 funkcji PBO (OpenGL > 1.1 na Windowsie)
#ifndef GL_PIXEL_UNPACK_BUFFER
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#endif
#ifndef GL_DYNAMIC_DRAW
#define GL_DYNAMIC_DRAW 0x88E8
#endif

using PFNGLGENBUFFERSPROC = void (APIENTRY*)(GLsizei, GLuint*);
using PFNGLBINDBUFFERPROC = void (APIENTRY*)(GLenum, GLuint);
using PFNGLBUFFERDATAPROC = void (APIENTRY*)(GLenum, ptrdiff_t, const void*, GLenum);
using PFNGLDELETEBUFFERSPROC = void (APIENTRY*)(GLsizei, const GLuint*);


static bool g_useShared = true;

void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (action == GLFW_PRESS) {
        if (key == GLFW_KEY_S) {
            g_useShared = !g_useShared;
            std::cout << "Przelaczono tryb na: "
                << (g_useShared ? "SHARED" : "GLOBAL") << std::endl;
        }
        else if (key == GLFW_KEY_ESCAPE) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
    }
}
int main() {
    const int WIDTH = 800;
    const int HEIGHT = 600;

    // 1. Sprawdzenie GPU
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    if (deviceCount == 0) {
        std::cerr << "Brak karty NVIDIA z obsługą CUDA!" << std::endl;
        return -1;
    }
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "Wykryto GPU: " << prop.name << std::endl;

    // 2. Wczytanie sceny (I/O)
    auto t0 = std::chrono::high_resolution_clock::now();
    TrianglesSoA triangles;
    LightsSoA lights;
    if (!loadOBJ("assets/model.obj", triangles)) return -1;
    if (!loadLights("assets/lights.txt", lights)) return -1;
    auto t1 = std::chrono::high_resolution_clock::now();
    double ioMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Wczytano trojkatow: " << triangles.count
        << ", swiatel: " << lights.count << " w " << ioMs << " ms" << std::endl;
    auto h2d0 = std::chrono::high_resolution_clock::now();
    GpuScene gpuScene;
    gpuScene.upload(triangles);
    uploadLightsToConstant(lights);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto h2d1 = std::chrono::high_resolution_clock::now();
    double h2dMs = std::chrono::duration<double, std::milli>(h2d1 - h2d0).count();
    std::cout << "Transfer H2D zakonczony w " << h2dMs << " ms" << std::endl;
    // 3. Inicjalizacja okna GLFW i kontekstu OpenGL
    if (!glfwInit()) return -1;
    GLFWwindow* window = glfwCreateWindow(WIDTH, HEIGHT, "Raycaster CUDA - Test PBO", nullptr, nullptr);
    if (!window) {
        glfwTerminate();
        return -1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0); // Wyłącza V-Sync, żeby mierzyć prawdziwe FPS
    glfwSetKeyCallback(window, keyCallback);
    // Pobranie 4 funkcji PBO ze sterownika
    auto glGenBuffers = reinterpret_cast<PFNGLGENBUFFERSPROC>(glfwGetProcAddress("glGenBuffers"));
    auto glBindBuffer = reinterpret_cast<PFNGLBINDBUFFERPROC>(glfwGetProcAddress("glBindBuffer"));
    auto glBufferData = reinterpret_cast<PFNGLBUFFERDATAPROC>(glfwGetProcAddress("glBufferData"));
    auto glDeleteBuffers = reinterpret_cast<PFNGLDELETEBUFFERSPROC>(glfwGetProcAddress("glDeleteBuffers"));

    // 4. Utworzenie tekstury OpenGL (cel wyświetlania)
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, WIDTH, HEIGHT, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    // 5. Utworzenie PBO i rejestracja w CUDA
    GLuint pbo = 0;
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, WIDTH * HEIGHT * sizeof(uchar4), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    cudaGraphicsResource* cudaPboResource = nullptr;
    CUDA_CHECK(cudaGraphicsGLRegisterBuffer(&cudaPboResource, pbo, cudaGraphicsMapFlagsWriteDiscard));

    // Konfiguracja siatki 2D dla kernela (bloki 16x16 = 256 wątków)
    dim3 block(16, 16);
    dim3 grid((WIDTH + block.x - 1) / block.x, (HEIGHT + block.y - 1) / block.y);
    int rotBlock = 256;
    int rotGrid = (gpuScene.count + rotBlock - 1) / rotBlock;
    // 6. Pętla główna
    double lastFpsTime = glfwGetTime();
    int frameCount = 0;
    while (!glfwWindowShouldClose(window)) {
        float time = static_cast<float>(glfwGetTime());

        // A. Mapowanie PBO -> CUDA dostaje wskaźnik d_pixels
        CUDA_CHECK(cudaGraphicsMapResources(1, &cudaPboResource, 0));
        uchar4* d_pixels = nullptr;
        size_t numBytes = 0;
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&d_pixels), &numBytes, cudaPboResource));

        // B. Uruchomienie kernela CUDA
        // B1. Kernel 1: rotacja trójkątów (1D)
        rotateTrianglesKernel << <rotGrid, rotBlock >> > (gpuScene.baseView(), gpuScene.rotView(), time);
        CUDA_CHECK(cudaGetLastError());

        // B2. Kernel 2: raycasting + Phong (2D)
        // B2. Kernel 2: raycasting + Phong (wybór wersji klawiszem S)
        if (g_useShared) {
            raycastKernelShared << <grid, block >> > (d_pixels, WIDTH, HEIGHT, gpuScene.rotView());
        }
        else {
            raycastKernel << <grid, block >> > (d_pixels, WIDTH, HEIGHT, gpuScene.rotView());
        }
        CUDA_CHECK(cudaGetLastError());

        // C. Odmapowanie PBO -> oddajemy bufor OpenGL
        CUDA_CHECK(cudaGraphicsUnmapResources(1, &cudaPboResource, 0));

        // D. Skopiowanie PBO -> tekstura (w całości w VRAM) i narysowanie na ekranie
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, WIDTH, HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

        glClear(GL_COLOR_BUFFER_BIT);
        glEnable(GL_TEXTURE_2D);
        glBegin(GL_QUADS);
        glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
        glTexCoord2f(1.0f, 0.0f); glVertex2f(1.0f, -1.0f);
        glTexCoord2f(1.0f, 1.0f); glVertex2f(1.0f, 1.0f);
        glTexCoord2f(0.0f, 1.0f); glVertex2f(-1.0f, 1.0f);
        glEnd();
        glDisable(GL_TEXTURE_2D);

        glfwSwapBuffers(window);
        frameCount++;
        double currentTime = glfwGetTime();
        double elapsed = currentTime - lastFpsTime;

        if (elapsed >= 0.5) {
            double fps = frameCount / elapsed;
            double msPerFrame = (elapsed * 1000.0) / frameCount;

            char title[128];
            std::snprintf(title, sizeof(title),
                "Raycaster CUDA | %s | %.1f FPS (%.2f ms) | Tris: %d",
                g_useShared ? "SHARED" : "GLOBAL",
                fps, msPerFrame, gpuScene.count);
            glfwSetWindowTitle(window, title);

            frameCount = 0;
            lastFpsTime = currentTime;
        }
        glfwPollEvents();
    }

    // 7. Sprzątanie zasobów
    CUDA_CHECK(cudaGraphicsUnregisterResource(cudaPboResource));
    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &tex);
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}