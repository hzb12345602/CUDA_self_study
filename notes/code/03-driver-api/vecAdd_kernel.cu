// vecAdd_kernel.cu — 只含 device 代码，供 vecAddDrv 通过 PTX 动态加载。
// 编译：nvcc -arch=sm_53 -ptx -o vecAdd_kernel.ptx vecAdd_kernel.cu
// 对应 CUDA Programming Guide 3.3 节 Driver API 示例（vectorAddDrv sample）。

extern "C" __global__ void VecAdd(const float* A, const float* B, float* C, int n)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        C[i] = A[i] + B[i];
    }
}
