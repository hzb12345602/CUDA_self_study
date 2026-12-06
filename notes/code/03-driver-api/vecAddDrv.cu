// vecAddDrv.cu — CUDA Driver API 版向量加法（主机端）。
// 流程：cuInit -> cuDeviceGetCount/Get -> cuCtxCreate -> cuModuleLoad(PTX)
//       -> cuModuleGetFunction -> cuMemAlloc/cuMemcpyHtoD -> cuLaunchKernel
//       -> cuMemcpyDtoH -> 清理
// 构建：make vecAddDrv（需要 vecAdd_kernel.ptx 与可执行文件在同一目录运行）
//
// 对应 CUDA Programming Guide 3.3 节（vectorAddDrv sample），加了逐调用错误检查。

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>

#define N 50000
#define THREADS_PER_BLOCK 256

static void cuCheck(CUresult result, const char* what)
{
    if (result != CUDA_SUCCESS) {
        const char* name = NULL;
        const char* msg  = NULL;
        cuGetErrorName(result, &name);
        cuGetErrorString(result, &msg);
        fprintf(stderr, "CUDA Driver API error %s (%s) at %s\n",
                name ? name : "?", msg ? msg : "?", what);
        exit(EXIT_FAILURE);
    }
}

int main(void)
{
    int deviceCount = 0;
    int ok = 1;
    size_t size = (size_t)N * sizeof(float);

    // ---- 1) 主机端准备输入 ----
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

    // ---- 2) 初始化 Driver API ----
    cuCheck(cuInit(0), "cuInit");
    cuCheck(cuDeviceGetCount(&deviceCount), "cuDeviceGetCount");
    if (deviceCount == 0) {
        fprintf(stderr, "There is no device supporting CUDA.\n");
        return EXIT_FAILURE;
    }

    CUdevice cuDevice;
    cuCheck(cuDeviceGet(&cuDevice, 0), "cuDeviceGet");

    // 创建 context 后自动成为本线程 current context
    CUcontext cuContext;
    cuCheck(cuCtxCreate(&cuContext, 0, cuDevice), "cuCtxCreate");

    // ---- 3) 从 PTX 加载 module，取 kernel 入口 ----
    CUmodule cuModule;
    cuCheck(cuModuleLoad(&cuModule, "vecAdd_kernel.ptx"), "cuModuleLoad");

    CUfunction vecAdd;
    cuCheck(cuModuleGetFunction(&vecAdd, cuModule, "VecAdd"), "cuModuleGetFunction");

    // ---- 4) 设备内存分配与数据拷贝 ----
    CUdeviceptr d_A, d_B, d_C;
    cuCheck(cuMemAlloc(&d_A, size), "cuMemAlloc d_A");
    cuCheck(cuMemAlloc(&d_B, size), "cuMemAlloc d_B");
    cuCheck(cuMemAlloc(&d_C, size), "cuMemAlloc d_C");

    cuCheck(cuMemcpyHtoD(d_A, h_A, size), "cuMemcpyHtoD A");
    cuCheck(cuMemcpyHtoD(d_B, h_B, size), "cuMemcpyHtoD B");

    // ---- 5) 启动 kernel ----
    int threadsPerBlock = THREADS_PER_BLOCK;
    int blocksPerGrid   = (N + threadsPerBlock - 1) / threadsPerBlock;
    int n = N;

    // 指针数组方式传参：每个元素指向一个参数在主机侧的内存
    void* args[] = { &d_A, &d_B, &d_C, &n };
    cuCheck(cuLaunchKernel(vecAdd,
                           blocksPerGrid, 1, 1,   // grid 维度
                           threadsPerBlock, 1, 1, // block 维度
                           0,                     // dynamic shared memory
                           0,                     // stream
                           args, 0),              // params, extra
            "cuLaunchKernel");

    // ---- 6) 回拷并校验 ----
    cuCheck(cuMemcpyDtoH(h_C, d_C, size), "cuMemcpyDtoH");
    for (int i = 0; i < N; i++) {
        if (h_C[i] != 3.0f) { ok = 0; break; }
    }
    printf("vecAddDrv: vecadd result is %s (A=1.0, B=2.0, expect C=3.0)\n",
           ok ? "PASS" : "FAIL");

    // ---- 7) 清理（与创建顺序大致对称）----
    cuCheck(cuMemFree(d_A), "cuMemFree d_A");
    cuCheck(cuMemFree(d_B), "cuMemFree d_B");
    cuCheck(cuMemFree(d_C), "cuMemFree d_C");
    cuCheck(cuModuleUnload(cuModule), "cuModuleUnload");
    cuCheck(cuCtxDestroy(cuContext), "cuCtxDestroy");

    free(h_A);
    free(h_B);
    free(h_C);
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
