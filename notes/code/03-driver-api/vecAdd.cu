// vecAdd.cu — 与 vecAddDrv 功能相同的 Runtime API 写法，用来对照理解两种 API。
// 构建：make vecAdd

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define N 50000
#define THREADS_PER_BLOCK 256

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA runtime error %s (%d) at %s\n",               \
                    cudaGetErrorString(err), (int)err, #call);                  \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

__global__ void VecAdd(const float* A, const float* B, float* C, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}

int main(void)
{
    size_t size = (size_t)N * sizeof(float);
    int ok = 1;

    float* h_A = (float*)malloc(size);
    float* h_B = (float*)malloc(size);
    float* h_C = (float*)malloc(size);
    if (!h_A || !h_B || !h_C) {
        fprintf(stderr, "host memory allocation failed\n");
        return EXIT_FAILURE;
    }
    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    float* d_A = NULL;
    float* d_B = NULL;
    float* d_C = NULL;
    CUDA_CHECK(cudaMalloc(&d_A, size));
    CUDA_CHECK(cudaMalloc(&d_B, size));
    CUDA_CHECK(cudaMalloc(&d_C, size));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice));

    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;
    VecAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; i++) {
        if (h_C[i] != 3.0f) { ok = 0; break; }
    }
    printf("vecAdd(Runtime): vecadd result is %s (A=1.0, B=2.0, expect C=3.0)\n",
           ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
