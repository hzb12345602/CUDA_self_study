# Notes 索引：官方章节 ↔ 笔记 ↔ 实验

> 官方文档：[CUDA Programming Guide（v13.5）](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)
> 状态：✅ 笔记已整理 | ⬜ 待写
> Nano 可练：✅ 板端可练 | ⚠️ 部分可练/需变通 | ✖ 需新硬件或新 CUDA（先读、后置） | —— 纯阅读

| 章节 | 标题 | 笔记 | Nano 可练 | 实验/备注 |
|---|---|---|---|---|
| 1.1 | Introduction | ⬜ | —— | 速读，了解 CUDA 是什么 |
| 1.2 | Programming Model | ✅ `02-basics/00-execution-model.md` | ✅ | 线程/block/grid 心智模型（合成笔记第 3 节），必读 |
| 1.3 | The CUDA platform | ⬜ | ✅ | 平台组件（toolkit/驱动/库） |
| 2.1 | Intro to CUDA C++ | ⬜ | ✅ | 第一闭环：hello world + vectorAdd |
| 2.2 | Intro to CUDA Python | ⬜ | ⚠️ | numba/cuda-python 在 py3.6 版本受限，看情况 |
| 2.3 | Writing SIMT Kernels | ⬜ | ✅ | 核心练习：coalescing、shared memory |
| 2.4 | Writing Tile Kernels | ⬜ | ✅ | 矩阵乘 tiled、合并访存 |
| 2.5 | Asynchronous Execution | ✅ `02-basics/00-execution-model.md` | ✅ | stream/event、多流重叠（合成笔记第 2 节；CUDA Graphs 见 4.2） |
| 2.6 | Unified and System Memory | ⬜ | ⚠️ | 基础 API 可用；无并发页错误访问（需 sm_60+） |
| 2.7 | NVCC: The NVIDIA CUDA Compiler | ⬜ | ✅ | `-ptx`/`-cubin`/`--ptxas-options=-v` 必会 |
| 3.1 | Advanced CUDA APIs and Features | ⬜ | ✅ | 3.x 章导读 |
| 3.2 | Advanced Kernel Programming | ⬜ | ✅ | |
| 3.3 | **The CUDA Driver API** | ✅ `03-advanced/03-driver-api.md` | ✅ | 配套代码 `code/03-driver-api/`，Lab 见笔记第 9 节 |
| 3.4 | Programming Systems with Multiple GPUs | ⬜ | ✖ | 单卡，读代码/读原理即可 |
| 3.5 | A Tour of CUDA Features | ⬜ | ✅ | 特性全景图，用于索引 |
| 4.1 | Unified Memory | ⬜ | ⚠️ | UM 基础可用；无并发访问，prefetch 受限 |
| 4.2 | CUDA Graphs | ⬜ | ✅ | 10.2 支持，适合演示 launch 开销优化 |
| 4.3 | Stream-Ordered Memory Allocator | ⬜ | ✖ | `cudaMallocAsync` 需 sm_60+/CUDA 11.2+ |
| 4.4 | Cooperative Groups | ⬜ | ⚠️ | block 级可用；grid.sync 联合启动需 sm_60+ |
| 4.5 | PDL 程序化依赖启动 | ⬜ | ✖ | 需 sm_90+ |
| 4.6 | Fine-Grained Synchronization | ⬜ | ⚠️ | 部分机制需新硬件 |
| 4.7 | Green Contexts | ⬜ | ✖ | 需 sm_90+ |
| 4.8 | Locality Domains | ⬜ | ✖ | 新架构特性 |
| 4.9 | Lazy Loading | ⬜ | ✖ | 需 CUDA 11.7+ |
| 4.10 | Error Log Management | ⬜ | ✖ | 需 CUDA 12+（cuLogs） |
| 4.11 | Asynchronous Barriers | ⬜ | ✖ | mbarrier 需 sm_80+ |
| 4.12 | Pipelines | ⬜ | ✖ | 依赖 cp.async / 异步 barrier |
| 4.13 | Asynchronous Data Copies | ⬜ | ✖ | cp.async 需 sm_80+ |
| 4.14 | Work Stealing with Cluster Launch Control | ⬜ | ✖ | 需 sm_90+ |
| 4.15 | L2 Cache Control | ⬜ | ✖ | 持久化 L2 需 sm_80+ |
| 4.16 | Memory Synchronization Domains | ⬜ | ✖ | 新架构特性 |
| 4.17 | Interprocess Communication | ⬜ | ⚠️ | 同机多进程 IPC 部分可用（cudaIpc*） |
| 4.18 | Virtual Memory Management | ⬜ | ✖ | VMM 需 sm_60+；恰好是 Driver API 独有接口，读本章时与 3.3 对照 |
| 4.19 | Compute Fabric Transport | ⬜ | ✖ | Grace/Blackwell 特性 |
| 4.20 | Extended GPU Memory | ⬜ | ✖ | Grace Hopper 特性 |
| 4.21 | CUDA Dynamic Parallelism | ⬜ | ⚠️ | sm_35+ 支持，Nano 可试但受限 |
| 4.22 | CUDA Interoperability with APIs | ⬜ | ⚠️ | GL/Vulkan 互操作，Nano 上有限 |
| 4.23 | Driver Entry Point Access | ⬜ | ✖ | `cuGetProcAddress` 需 CUDA 11.3+ |
| 5.1 | Compute Capabilities | ⬜ | ✅ | 精读 `sm_53` 相关：寄存器、共享内存上限、无 TC |
| 5.2 | CUDA Environment Variables | ⬜ | ✅ | 学会 `CUDA_LAUNCH_BLOCKING` 等排错开关 |
| 5.3 | C++ Language Support | ⬜ | ⚠️ | 10.2 编译器特性受限 |
| 5.4 | C/C++ Language Extensions | ⬜ | ✅ | `__global__`/`__shared__`/`__restrict__` 速查 |
| 5.5 | Improving CUDA Compilation Time | ⬜ | ✅ | 对日常迭代很实用 |
| 5.6 | Floating-Point Computation | ⬜ | ✅ | FMA、精度、`--use_fast_math`，做数值实验 |
| 5.7 | Device-Callable APIs and Intrinsics | ⬜ | ⚠️ | libdevice 可用；部分 intrinsics 需新硬件 |
| 5.8 | CUDA C++ Memory Model | ⬜ | ✅ | 理解 `__threadfence`，与面试常问的可见性相关 |
| 5.9 | CUDA C++ Execution Model | ✅ `02-basics/00-execution-model.md` | ✅ | 线程调度/占用率理论（合成笔记第 4 节） |

## 说明

- 映射目的：**先读（—/读）再练（✅）**；✖ 项先读懂原理，等新显卡/JetPack 6 到位后补实验（每条 ✖ 都是新卡的价值点）。
- 每写一章笔记，请在表格"笔记"列填文件名（如 `02-basics/03-simt-kernels.md`），并更新根 README 的进度。
- `02-basics/00-execution-model.md` 是跨章节合成笔记（覆盖 1.2 / 2.5 / 5.9 的执行模型心智模型），三行"笔记"列共用同一文件；后续若拆分为章节独立笔记，在此注明。
- 实验清单见 `exercises/README.md`，按阶段排期。
