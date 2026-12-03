#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "scene.hpp"
#include "cuda_utils.hpp"

#define MAX_LIGHTS 64

// Pamięć stała (__constant__) na światła — szybki broadcast dla całego warpa
__constant__ float c_lightPx[MAX_LIGHTS];
__constant__ float c_lightPy[MAX_LIGHTS];
__constant__ float c_lightPz[MAX_LIGHTS];
__constant__ float c_lightR[MAX_LIGHTS];
__constant__ float c_lightG[MAX_LIGHTS];
__constant__ float c_lightB[MAX_LIGHTS];
__constant__ int   c_lightCount;

// Lekki widok surowych wskaźników przekazywany przez wartość do kerneli
struct TrianglesView {
    int count;
    float* v0x, * v0y, * v0z;
    float* v1x, * v1y, * v1z;
    float* v2x, * v2y, * v2z;
    float* nx, * ny, * nz;
    float* r, * g, * b;
};

// Zarządca pamięci GPU (RAII) — trzyma dane bazowe oraz bufor na dane po rotacji
struct GpuScene {
    int count = 0;

    // Dane bazowe (oryginalne, niezmienne)
    CudaBuffer<float> v0x, v0y, v0z;
    CudaBuffer<float> v1x, v1y, v1z;
    CudaBuffer<float> v2x, v2y, v2z;
    CudaBuffer<float> nx, ny, nz;
    CudaBuffer<float> r, g, b;

    // Dane po rotacji (nadpisywane w każdej klatce przez Kernel 1)
    CudaBuffer<float> rv0x, rv0y, rv0z;
    CudaBuffer<float> rv1x, rv1y, rv1z;
    CudaBuffer<float> rv2x, rv2y, rv2z;
    CudaBuffer<float> rnx, rny, rnz;

    void upload(const TrianglesSoA& host) {
        count = static_cast<int>(host.count);
        v0x.upload(host.v0x); v0y.upload(host.v0y); v0z.upload(host.v0z);
        v1x.upload(host.v1x); v1y.upload(host.v1y); v1z.upload(host.v1z);
        v2x.upload(host.v2x); v2y.upload(host.v2y); v2z.upload(host.v2z);
        nx.upload(host.nx);   ny.upload(host.ny);   nz.upload(host.nz);
        r.upload(host.r);     g.upload(host.g);     b.upload(host.b);

        // Alokacja buforów wyjściowych na obróconą geometrię
        rv0x.allocate(count); rv0y.allocate(count); rv0z.allocate(count);
        rv1x.allocate(count); rv1y.allocate(count); rv1z.allocate(count);
        rv2x.allocate(count); rv2y.allocate(count); rv2z.allocate(count);
        rnx.allocate(count);  rny.allocate(count);  rnz.allocate(count);
    }

    TrianglesView baseView() {
        return { count,
                 v0x.data(), v0y.data(), v0z.data(),
                 v1x.data(), v1y.data(), v1z.data(),
                 v2x.data(), v2y.data(), v2z.data(),
                 nx.data(),  ny.data(),  nz.data(),
                 r.data(),   g.data(),   b.data() };
    }

    TrianglesView rotView() {
        return { count,
                 rv0x.data(), rv0y.data(), rv0z.data(),
                 rv1x.data(), rv1y.data(), rv1z.data(),
                 rv2x.data(), rv2y.data(), rv2z.data(),
                 rnx.data(),  rny.data(),  rnz.data(),
                 r.data(),    g.data(),    b.data() }; // Kolory się nie obracają
    }
};

// Funkcja pomocnicza do wysyłania świateł do __constant__ memory
inline void uploadLightsToConstant(const LightsSoA& lights) {
    int count = static_cast<int>(lights.count);
    if (count > MAX_LIGHTS) count = MAX_LIGHTS;
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightPx, lights.px.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightPy, lights.py.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightPz, lights.pz.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightR, lights.r.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightG, lights.g.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightB, lights.b.data(), count * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lightCount, &count, sizeof(int)));
}

// =========================================================================
// KERNEL 1 (1D): Obrót trójkątów i normalnych wokół osi Y
// =========================================================================
__global__ void rotateTrianglesKernel(TrianglesView in, TrianglesView out, float angleY) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= in.count) return;

    float c = cosf(angleY);
    float s = sinf(angleY);

    // Obrót V0
    float x0 = in.v0x[i], y0 = in.v0y[i], z0 = in.v0z[i];
    out.v0x[i] = x0 * c + z0 * s;
    out.v0y[i] = y0;
    out.v0z[i] = -x0 * s + z0 * c;

    // Obrót V1
    float x1 = in.v1x[i], y1 = in.v1y[i], z1 = in.v1z[i];
    out.v1x[i] = x1 * c + z1 * s;
    out.v1y[i] = y1;
    out.v1z[i] = -x1 * s + z1 * c;

    // Obrót V2
    float x2 = in.v2x[i], y2 = in.v2y[i], z2 = in.v2z[i];
    out.v2x[i] = x2 * c + z2 * s;
    out.v2y[i] = y2;
    out.v2z[i] = -x2 * s + z2 * c;

    // Obrót wektora normalnego (rotacja zachowuje długość = 1)
    float nx = in.nx[i], ny = in.ny[i], nz = in.nz[i];
    out.nx[i] = nx * c + nz * s;
    out.ny[i] = ny;
    out.nz[i] = -nx * s + nz * c;
}

// =========================================================================
// KERNEL 2 (2D): Raycasting ortograficzny + Z-buffer + oświetlenie Phonga
// =========================================================================
__global__ void raycastKernel(uchar4* pixels, int width, int height, TrianglesView tris) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    // Współrzędne promienia w przestrzeni świata z zachowaniem proporcji okna
    float aspect = static_cast<float>(width) / static_cast<float>(height);
    float px = (2.0f * (x + 0.5f) / width - 1.0f) * aspect;
    float py = 2.0f * (y + 0.5f) / height - 1.0f;
        
    // Z-buffer w rejestrach
    float bestZ = -1e30f;
    int hitIdx = -1;

    // Pętla po wszystkich trójkątach
    for (int i = 0; i < tris.count; ++i) {
        // 1. Back-face culling: odrzucamy trójkąty odwrócone tyłem do kamery
        if (tris.nz[i] <= 0.0f) continue;

        float x0 = tris.v0x[i], y0 = tris.v0y[i];
        float x1 = tris.v1x[i], y1 = tris.v1y[i];
        float x2 = tris.v2x[i], y2 = tris.v2y[i];

        // 2. Współrzędne barycentryczne 2D
        float e1x = x1 - x0, e1y = y1 - y0;
        float e2x = x2 - x0, e2y = y2 - y0;
        float det = e1x * e2y - e1y * e2x;
        if (fabsf(det) < 1e-8f) continue;

        float invDet = 1.0f / det;
        float dx = px - x0, dy = py - y0;

        float u = (dx * e2y - dy * e2x) * invDet;
        if (u < 0.0f || u > 1.0f) continue;

        float v = (e1x * dy - e1y * dx) * invDet;
        if (v < 0.0f || (u + v) > 1.0f) continue;

        // 3. Interpolacja głębokości Z i test Z-buffera
        float w = 1.0f - u - v;
        float z = w * tris.v0z[i] + u * tris.v1z[i] + v * tris.v2z[i];

        if (z > bestZ) {
            bestZ = z;
            hitIdx = i;
        }
    }

    // Jeśli promień w nic nie trafił -> kolor tła
    if (hitIdx < 0) {
        pixels[y * width + x] = make_uchar4(18, 22, 30, 255);
        return;
    }

    // 4. Oświetlenie Phonga dla najbliższego trafionego trójkąta
    float nx = tris.nx[hitIdx];
    float ny = tris.ny[hitIdx];
    float nz = tris.nz[hitIdx];
    float mr = tris.r[hitIdx];
    float mg = tris.g[hitIdx];
    float mb = tris.b[hitIdx];

    // Składowa Ambient (delikatne światło otoczenia)
    float outR = 0.08f * mr;
    float outG = 0.08f * mg;
    float outB = 0.08f * mb;

    for (int l = 0; l < c_lightCount; ++l) {
        // Wektor L od punktu trafienia (px, py, bestZ) do światła
        float lx = c_lightPx[l] - px;
        float ly = c_lightPy[l] - py;
        float lz = c_lightPz[l] - bestZ;
        float invLen = rsqrtf(lx * lx + ly * ly + lz * lz + 1e-8f);
        lx *= invLen; ly *= invLen; lz *= invLen;

        // Składowa Diffuse (Lambert): max(0, N · L)
        float ndotl = fmaxf(0.0f, nx * lx + ny * ly + nz * lz);
        if (ndotl > 0.0f) {
            // Składowa Specular (odbicie kierunkowe): R = 2(N·L)N - L
            // Ponieważ kamera ortograficzna patrzy wzdłuż -Z, wektor V = (0, 0, 1),
            // więc R · V to po prostu składowa Rz!
            float rz = 2.0f * ndotl * nz - lz;
            float spec = powf(fmaxf(0.0f, rz), 32.0f) * 0.4f;

            // Tłumienie lekkie (żeby 12 świateł nie przepaliło modelu na biało)
            float scale = 0.25f;
            outR += scale * c_lightR[l] * (mr * ndotl + spec);
            outG += scale * c_lightG[l] * (mg * ndotl + spec);
            outB += scale * c_lightB[l] * (mb * ndotl + spec);
        }
    }

    // Przycięcie kolorów do [0, 1] i zapis do PBO
    unsigned char cr = static_cast<unsigned char>(fminf(1.0f, outR) * 255.0f);
    unsigned char cg = static_cast<unsigned char>(fminf(1.0f, outG) * 255.0f);
    unsigned char cb = static_cast<unsigned char>(fminf(1.0f, outB) * 255.0f);
    pixels[y * width + x] = make_uchar4(cr, cg, cb, 255);
}
// =========================================================================
// KERNEL 2 (2D - ZOPTYMALIZOWANY): Raycasting z pamięcią dzieloną (__shared__)
// =========================================================================
#define TILE_SIZE 256

__global__ void raycastKernelShared(uchar4* pixels, int width, int height, TrianglesView tris) {
    // 1. Pamięć dzielona (SoA) dla paczki 256 trójkątów (~10 KB na blok)
    __shared__ float s_v0x[TILE_SIZE], s_v0y[TILE_SIZE], s_v0z[TILE_SIZE];
    __shared__ float s_v1x[TILE_SIZE], s_v1y[TILE_SIZE], s_v1z[TILE_SIZE];
    __shared__ float s_v2x[TILE_SIZE], s_v2y[TILE_SIZE], s_v2z[TILE_SIZE];
    __shared__ float s_nz[TILE_SIZE];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Wszystkie wątki muszą docierać do __syncthreads()
    bool validPixel = (x < width && y < height);

    // Liniowy indeks wątku wewnątrz bloku 16x16: wartość od 0 do 255
    int tid = threadIdx.y * blockDim.x + threadIdx.x;

    float aspect = static_cast<float>(width) / static_cast<float>(height);
    float px = (2.0f * (x + 0.5f) / width - 1.0f) * aspect;
    float py = 2.0f * (y + 0.5f) / height - 1.0f;

    float bestZ = -1e30f;
    int hitIdx = -1;

    // 2. Pętla zewnętrzna: przesuwamy okno co TILE_SIZE (256) trójkątów
    for (int base = 0; base < tris.count; base += TILE_SIZE) {
        int loadIdx = base + tid;

        // A. Wspólne ładowanie z VRAM -> __shared__ (1 wątek ładuje 1 trójkąt)
        if (loadIdx < tris.count) {
            s_v0x[tid] = tris.v0x[loadIdx];
            s_v0y[tid] = tris.v0y[loadIdx];
            s_v0z[tid] = tris.v0z[loadIdx];
            s_v1x[tid] = tris.v1x[loadIdx];
            s_v1y[tid] = tris.v1y[loadIdx];
            s_v1z[tid] = tris.v1z[loadIdx];
            s_v2x[tid] = tris.v2x[loadIdx];
            s_v2y[tid] = tris.v2y[loadIdx];
            s_v2z[tid] = tris.v2z[loadIdx];
            s_nz[tid] = tris.nz[loadIdx];
        }

        // BARIERA 1: czekamy, aż cały blok załaduje swoją paczkę do __shared__
        __syncthreads();

        // B. Testy przecięcia — czytamy z __shared__
        if (validPixel) {
            int batchSize = (base + TILE_SIZE <= tris.count) ? TILE_SIZE : (tris.count - base);

            for (int j = 0; j < batchSize; ++j) {
                if (s_nz[j] <= 0.0f) continue;

                float x0 = s_v0x[j], y0 = s_v0y[j];
                float x1 = s_v1x[j], y1 = s_v1y[j];
                float x2 = s_v2x[j], y2 = s_v2y[j];

                float e1x = x1 - x0, e1y = y1 - y0;
                float e2x = x2 - x0, e2y = y2 - y0;
                float det = e1x * e2y - e1y * e2x;
                if (fabsf(det) < 1e-8f) continue;

                float invDet = 1.0f / det;
                float dx = px - x0, dy = py - y0;

                float u = (dx * e2y - dy * e2x) * invDet;
                if (u < 0.0f || u > 1.0f) continue;

                float v = (e1x * dy - e1y * dx) * invDet;
                if (v < 0.0f || (u + v) > 1.0f) continue;

                float w = 1.0f - u - v;
                float z = w * s_v0z[j] + u * s_v1z[j] + v * s_v2z[j];

                if (z > bestZ) {
                    bestZ = z;
                    hitIdx = base + j; // Globalny indeks trafionego trójkąta
                }
            }
        }

        // BARIERA 2: czekamy, aż wszyscy skończą czytać, zanim nadpiszemy __shared__
        __syncthreads();
    }

    // Po wyjściu z pętli (już bez __syncthreads) możemy odrzucić wątki spoza ekranu
    if (!validPixel) return;

    // 3. Tło
    if (hitIdx < 0) {
        pixels[y * width + x] = make_uchar4(18, 22, 30, 255);
        return;
    }

    // 4. Oświetlenie Phonga dla najbliższego trafionego trójkąta
    float nx = tris.nx[hitIdx];
    float ny = tris.ny[hitIdx];
    float nz = tris.nz[hitIdx];
    float mr = tris.r[hitIdx];
    float mg = tris.g[hitIdx];
    float mb = tris.b[hitIdx];

    float outR = 0.08f * mr;
    float outG = 0.08f * mg;
    float outB = 0.08f * mb;

    for (int l = 0; l < c_lightCount; ++l) {
        float lx = c_lightPx[l] - px;
        float ly = c_lightPy[l] - py;
        float lz = c_lightPz[l] - bestZ;
        float invLen = rsqrtf(lx * lx + ly * ly + lz * lz + 1e-8f);
        lx *= invLen; ly *= invLen; lz *= invLen;

        float ndotl = fmaxf(0.0f, nx * lx + ny * ly + nz * lz);
        if (ndotl > 0.0f) {
            float rz = 2.0f * ndotl * nz - lz;
            float spec = powf(fmaxf(0.0f, rz), 32.0f) * 0.4f;

            float scale = 0.25f;
            outR += scale * c_lightR[l] * (mr * ndotl + spec);
            outG += scale * c_lightG[l] * (mg * ndotl + spec);
            outB += scale * c_lightB[l] * (mb * ndotl + spec);
        }
    }

    unsigned char cr = static_cast<unsigned char>(fminf(1.0f, outR) * 255.0f);
    unsigned char cg = static_cast<unsigned char>(fminf(1.0f, outG) * 255.0f);
    unsigned char cb = static_cast<unsigned char>(fminf(1.0f, outB) * 255.0f);
    pixels[y * width + x] = make_uchar4(cr, cg, cb, 255);
}