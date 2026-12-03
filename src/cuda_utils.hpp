#pragma once
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                \
    do {                                                                \
        cudaError_t err = call;                                         \
        if (err != cudaSuccess) {                                       \
            std::cerr << "Błąd CUDA w " << __FILE__ << " (linia "       \
                      << __LINE__ << "): " << cudaGetErrorString(err)   \
                      << std::endl;                                     \
            exit(EXIT_FAILURE);                                         \
        }                                                               \
    } while (0)

template <typename T>
class CudaBuffer {
public:
    CudaBuffer() = default;

    explicit CudaBuffer(size_t count) {
        allocate(count);
    }

    ~CudaBuffer() {
        free();
    }

    // Blokujemy kopiowanie (ochrona przed podwójnym cudaFree)
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    // Pozwalamy na przenoszenie (move semantics)
    CudaBuffer(CudaBuffer&& other) noexcept : ptr_(other.ptr_), count_(other.count_) {
        other.ptr_ = nullptr;
        other.count_ = 0;
    }

    CudaBuffer& operator=(CudaBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            count_ = other.count_;
            other.ptr_ = nullptr;
            other.count_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        free();
        if (count > 0) {
            CUDA_CHECK(cudaMalloc(&ptr_, count * sizeof(T)));
            count_ = count;
        }
    }

    void upload(const std::vector<T>& hostData) {
        if (hostData.size() != count_) {
            allocate(hostData.size());
        }
        if (count_ > 0) {
            CUDA_CHECK(cudaMemcpy(ptr_, hostData.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
        }
    }

    void free() {
        if (ptr_) {
            cudaFree(ptr_);
            ptr_ = nullptr;
            count_ = 0;
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return count_; }

private:
    T* ptr_ = nullptr;
    size_t count_ = 0;
};