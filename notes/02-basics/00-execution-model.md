# 执行模型速记：三个维度（流/事件 · 软件层级 · 硬件调度）

> 覆盖章节：**1.2 Programming Model / 2.5 Asynchronous Execution / 5.9 CUDA C++ Execution Model**（[CUDA Programming Guide（v13.5）](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)）
> 学习环境：Jetson Nano（Maxwell，`sm_53`，JetPack 4.6 / CUDA 10.2）
> 写法约定：本篇只记**概念、语义与易错点**；**代码一律看原文**——2.1 的 vectorAdd、2.3 的 shared memory/归约写法、2.5 的多流/事件示例，比转抄更权威。

---

## 0. 这一篇在纠正什么

初次理解 CUDA 层级时，很容易排出这样一条"链"：

```text
Stream → Kernel → Grid → Block → Thread → SM → Warp → SIMT
```

但它**不是一条自上而下的父子链**，而是三种性质不同的东西混在了一起：

> **Stream 是任务队列，Kernel 是任务本身，Grid/Block/Thread 是任务的逻辑拆分，SM/Warp/SIMT 是任务在 GPU 芯片上真实的物理执行形态。四者不是父子关系，而是"提交 → 拆解 → 物理落地"的转换关系。**

---

## 1. 三个维度总览

```mermaid
flowchart LR
    subgraph HOST["维度一：宏观调度层（Host 侧，谁先跑）"]
        S["Stream 任务队列"]
        K["Kernel 任务"]
        E["Event 路标"]
    end
    subgraph DEV["维度二：软件逻辑层（Device 侧，怎么拆）"]
        G["Grid"] --> B["Block"] --> T["Thread"]
    end
    subgraph HW["维度三：硬件执行层（物理，芯片怎么跑）"]
        SM2["SM"] --> W["Warp 32 线程"] --> SIMT["SIMT"]
    end

    S --> K --> G
    B -. 驻留/调度 .-> SM2
    E -. 同步标记 .-> S
```

| 维度 | 单位 | 是什么 | 一句话 |
|---|---|---|---|
| 一 宏观调度 | Stream | 任务队列（FIFO，有序） | 决定"谁先跑、谁和谁重叠" |
| 一 宏观调度 | Event | 队列里的路标 | 跨流同步 / 计时 |
| 一 宏观调度 | Kernel | 一个任务（函数 + 启动配置） | 发射到某个 Stream 里排队，**不是层级** |
| 二 软件逻辑 | Grid | 一个 kernel 的全部线程 | 1 kernel = 1 grid |
| 二 软件逻辑 | Block | 线程块 | 同块可共享 Shared Memory、可 `__syncthreads()`；固定在**一个** SM 上 |
| 二 软件逻辑 | Thread | 最小逻辑单元 | 有自己的寄存器，跑相同代码、不同数据 |
| 三 硬件执行 | SM | 流多处理器（物理核） | 同时驻留多个 Block |
| 三 硬件执行 | Warp | 32 线程一组 | **真正的执行单位**（取指/译码/发射的最小粒度） |
| 三 硬件执行 | SIMT | 单指令多线程 | Warp 内 32 线程同一条指令、同进同退 |

---

## 2. 维度一：事件流（宏观调度，Host 侧控制）

- **Stream**：一条**有序、异步**的任务队列。Host 提交后立即返回、不等待执行完成，才可能让多个流排队、让拷贝与计算重叠。同一流内严格按序、不会重叠；不同流**允许**重叠但不保证（取决于资源与依赖）。
- **默认流陷阱**：legacy 语义下默认流与其它阻塞流隐式同步，是"多流不生效"的元凶。解决：`cudaStreamCreateWithFlags(..., cudaStreamNonBlocking)`，或 `-default-stream per-thread`。
- **Event**：`cudaEventRecord` 在流内打路标；`cudaStreamWaitEvent` 让另一条流等待路标——跨流依赖的唯一手段。事件也是比 host 计时更准的 GPU 侧计时工具（`cudaEventElapsedTime`）。
- **多流重叠三要素**：数据切块 × 每块一条流 × `cudaMemcpyAsync` 配 **pinned 内存**（可分页内存会让异步拷贝退化为同步，重叠消失）。

> 具体示例见原文 2.5 节及 CUDA Samples 的 `simpleStreams`。

---

## 3. 维度二：软件层级（逻辑网格，Device 侧视图）

- **Kernel 是任务**：一个 `__global__` 函数通过 `<<<gridDim, blockDim, sharedMem, stream>>>` 发射；**1 个 kernel 启动 = 1 个 grid**。
- **Block 的边界很硬**：同块线程可共享 Shared Memory、可用 `__syncthreads()` 同步；**不同 block 间无同步手段**（标准模型下），且一个 block 只在一个 SM 上执行。
- **Thread**：最小逻辑单元，每线程独立寄存器/局部内存，`threadIdx` 区分数据。

启动约束（会被 driver 检查）：

| 约束 | 值 |
|---|---|
| `blockDim.x/y/z` | 各 ≤ 1024，且三者乘积 ≤ 1024 |
| `gridDim.x` | 可达 2³¹−1；y/z ≤ 65535 |

线程线性化（必背）：`tid = threadIdx.x + blockIdx.x * blockDim.x`，越界保护 `if (tid < N)` 必写；block 内按 `threadIdx` 线性化后**前 32 个编号构成一个 warp**（维度二 → 维度三的接口）。

> shared memory 协作的完整写法（树形归约等）见原文 2.3 节。

---

## 4. 维度三：硬件调度（物理执行）

- **SM**：物理计算单元。block 驻留的前提是资源足够——寄存器文件、Shared Memory（与 L1 物理上同一块存储）、线程槽位。一个 SM 可同时驻留多个 block。
- **Warp**：32 线程打包，共享同一份取指/译码/控制逻辑（SIMT）。分清两个单位：**block 是"调度分配单位"，warp 是"执行单位"**。
- **Warp Divergence**：同一 warp 内分支分裂时，硬件**串行执行两侧**（活跃掩码屏蔽另一侧），该 warp 指令数翻倍。`sm_53` 是 legacy 严格锁步，**没有** sm_70+ 的 independent thread scheduling；短分支常被优化成 predication，不一定翻倍。应对：重排数据让 warp 走同一分支、或用数学写法消除分支。
- **Block 调度**：block 被**贪心、任意顺序**分配到有资源的 SM，一旦上 SM 就运行到结束。推论：**不能依赖 block 执行顺序**；grid 非整除时出现**尾波**（末批 block 单独跑、SM 空闲）。
- **占用率**：每 SM 活跃 warp / 最大 warp。受限量：寄存器/线程、Shared Memory/block、block 上限、`maxThreadsPerMultiProcessor`。**占用率不是越高越好**——寄存器用得多常换来单线程更快，要做吞吐权衡。观察工具：`nvcc --ptxas-options=-v`、`cudaOccupancyMaxActiveBlocksPerMultiprocessor`、`__launch_bounds__`。

> 设备具体上限以实机 `cudaDeviceProp` / `deviceQuery` 为准，不要背死数字。

---

## 5. 三层映射：一次 kernel 的完整旅程

以 `y[i] = 2*x[i]` 为例：

1. **Host（维度一）**：`cudaMemcpyAsync` 上行 → `kernel<<<ceil(N/256), 256, 0, stream>>>` 发射 → 立即返回。
2. **逻辑拆解（维度二）**：kernel 在 stream 里排队 → 展开成 `gridDim.x` 个 block、每块 256 线程。
3. **物理落地（维度三）**：block 贪心分配到 SM → 每块打包成 8 个 warp → warp 调度器轮流发射就绪 warp 的指令，访存经 L1/L2/DRAM → block 全部 warp 完成后退场释放资源。
4. **收尾（维度一）**：`cudaStreamSynchronize` 或事件等待 → 回拷 → 读取。

---

## 6. 易错点汇总

| 维度 | 问题 | 症状 | 对策 |
|---|---|---|---|
| 一 | 提交后不等就回读 | 读到旧数据/随机数据 | 回拷前用流同步或事件等待 |
| 一 | `cudaMemcpyAsync` 配 pageable 内存 | 重叠消失，退化为同步拷贝 | 用 pinned 内存 |
| 一 | 默认流隐式同步 | 开多流后总时间不降 | 用 non-blocking 流或 per-thread 默认流 |
| 二 | 忘写 `if (tid < N)` | 越界/结果错 | 每个访存前检查；用 `compute-sanitizer` |
| 二 | 在发散分支内调 `__syncthreads()` | 死锁或行为未定义 | 屏障必须所有线程共同到达 |
| 二 | 以为 block 间能同步、block 有顺序 | 数据竞争、结果时对时错 | block 间只经 kernel 边界；顺序不可依赖 |
| 三 | 以"线程独立取指"思考性能 | 对指令/带宽预期错误 | 以 warp（32 线程共享指令流）为单位 |
| 三 | 数据导致 warp 内分支分裂 | 耗时不降反翻倍 | 数据重排/消除分支/拆 kernel |
| 三 | 占用率拉满当最优 | 单线程变慢、收益不及预期 | 以整体吞吐（带宽/GFLOPS）决策 |

---

## 7. 结合 FPGA 背景的类比（速记）

| CUDA | FPGA 类比 | 锚点 |
|---|---|---|
| Kernel | 一个 Verilog top module | 任务 = 逻辑 + 启动配置 |
| Grid/Block/Thread | `generate for` 展开的实例矩阵 | 同一逻辑的参数化实例 |
| Warp + SIMT | 32 位 SIMD 总线 + 一个控制器 | 控制一份，数据 32 路并行 |
| Stream | DMA 控制器 + FIFO | 独立搬运通道，与计算重叠 |

---

## 8. 与文档其他章节的关联

- **1.2 / 2.3 / 2.4**：本篇是心智模型，kernel 写法与访存优化（coalescing、shared memory、tiled）在 2.3/2.4。
- **2.5**：本篇第 2 节是其骨架；CUDA Graphs 见 4.2，异步拷贝（cp.async）见 4.13。
- **2.7 NVCC**：`-ptxas-options=-v`、`-maxrregcount`、`-default-stream per-thread` 服务本篇第 4 节。
- **3.3 Driver API**：`CUstream`/`CUevent` 对象模型见 `03-advanced/03-driver-api.md`；API 对照见 `cheatsheet/runtime-vs-driver-api.md`。
- **5.9 Execution Model**：本篇第 4 节为其入门版，深入调度细节回到 5.9 原文。
