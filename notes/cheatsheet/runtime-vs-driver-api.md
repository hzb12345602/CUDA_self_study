# 速查表：CUDA Runtime API ↔ Driver API

> 日常写代码用 Runtime；需要精细控制/新接口/理解底层时看 Driver。
> 经验法则：Runtime 能做的 Driver 未必直接对应（例如 `<<<>>>` 到 `cuLaunchKernel` 有参数/对齐差异），但功能可以一一映射。

## 生命周期与设备

| 用途 | Runtime API | Driver API |
|---|---|---|
| 初始化（等价于 runtime 隐式初始化） | `cudaSetDevice` / 首次调用隐式 | `cuInit` |
| 设备数 | `cudaGetDeviceCount` | `cuDeviceGetCount` |
| 获取设备 | `cudaSetDevice(i)` 设置当前设备 | `cuDeviceGet(&dev, i)` 获取句柄 |
| 设备属性 | `cudaGetDeviceProperties` | `cuDeviceGetAttribute`（原子接口） |
| 创建/销毁 context | 无直接对应（`cudaSetDevice` 隐式建主 context；`cudaDeviceReset` 重置） | `cuCtxCreate` / `cuCtxDestroy` |
| 当前 context | 无直接对应（`cudaGetDevice` 能取设备号） | `cuCtxGetCurrent` / `cuCtxPushCurrent` / `cuCtxPopCurrent` |
| 流同步 / 设备同步 | `cudaStreamSynchronize` / `cudaDeviceSynchronize` | `cuStreamSynchronize` / `cuCtxSynchronize` |
| 设备重置 | `cudaDeviceReset` | `cuCtxDestroy` + 重建 |

## 内存

| 用途 | Runtime API | Driver API |
|---|---|---|
| 设备内存分配/释放 | `cudaMalloc` / `cudaFree` | `cuMemAlloc` / `cuMemFree` |
| 主机→设备拷贝 | `cudaMemcpy(..., HostToDevice)` | `cuMemcpyHtoD` |
| 设备→主机拷贝 | `cudaMemcpy(..., DeviceToHost)` | `cuMemcpyDtoH` |
| 设备→设备拷贝 | `cudaMemcpy(..., DeviceToDevice)` | `cuMemcpyDtoD` |
| 统一内存分配 | `cudaMallocManaged` | `cuMemAllocManaged` |
| 统一内存预取（需较新硬件） | `cudaMemPrefetchAsync` | `cuMemPrefetchAsync` |
| 指针类型 | `void*`（`float*` 等） | `CUdeviceptr`（整数指针语义，可强转） |

## Kernel 执行与加载

| 用途 | Runtime API | Driver API |
|---|---|---|
| 编译单元 | 源码内嵌，`<<< >>>` 直接调用 | 先 `nvcc -ptx`/`-cubin`，运行期加载 |
| 加载 module | 无（隐式） | `cuModuleLoad` / `cuModuleLoadData` / `cuModuleLoadDataEx` |
| 取 kernel 入口 | 无（符号直接可用） | `cuModuleGetFunction` |
| 启动 kernel | `<<<grid, block, shared, stream>>>` | `cuLaunchKernel`（参数指针数组或参数缓冲） |
| 错误检查 | `cudaGetLastError` / `cudaPeekAtLastError` | 各函数返回 `CUresult`；`cuGetErrorName/String` 转文字 |
| 卸载 module | 无（隐式） | `cuModuleUnload` |

## 流与事件

| 用途 | Runtime API | Driver API |
|---|---|---|
| 创建流 | `cudaStreamCreate` | `cuStreamCreate` |
| 销毁流 | `cudaStreamDestroy` | `cuStreamDestroy` |
| 创建事件 | `cudaEventCreate` | `cuEventCreate` |
| 记录事件 | `cudaEventRecord` | `cuEventRecord` |
| 等待事件 | `cudaStreamWaitEvent` | `cuStreamWaitEvent` |
| 事件计时 | `cudaEventElapsedTime` | `cuEventElapsedTime` |
| 同步流 | `cudaStreamSynchronize` | `cuStreamSynchronize` |

## 其它值得知道

| 用途 | Runtime API | Driver API |
|---|---|---|
| 统一内存页错误并发访问（sm_60+） | — | 无直接 API，由硬件/驱动决定 |
| 虚拟内存管理（VMM） | 无（仅 Driver） | `cuMemCreate` / `cuMemMap` / `cuMemSetAccess` … |
| 内核 JIT 选项 | 编译期固定 | `CUjit_option`（错误日志、多线程加载等） |
| CUDA Graphs | `cudaGraphCreate` 等 | `cuGraphCreate` 等（Driver 版本） |

## 互操作要点

1. 同一 context 内 `CUdeviceptr` ↔ `void*` 双向强转安全。
2. 先 Driver 建 context → Runtime 沿用；先 Runtime 初始化 → `cuCtxGetCurrent` 拿 primary context。
3. Driver 分配的内存可以喂给 cuFFT/cuBLAS 等 Runtime 库，反之亦然。
