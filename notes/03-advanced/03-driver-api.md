# 3.3 The CUDA Driver API 学习笔记

> 原文：[CUDA Programming Guide 3.3 The CUDA Driver API](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/driver-api.html)（CUDA 13.5 版）
> 学习环境：Jetson Nano（Maxwell，`sm_53`，JetPack 4.6 / CUDA 10.2，远程 SSH）
> 配套代码：`notes/code/03-driver-api/`（可直接在 Nano 上 `make run`）
> 学习日期：____-____，用时：约 __ 小时

---

## 0. 这一节讲什么，为什么值得读

原文开头就点明：**绝大多数应用只用 CUDA Runtime API 就够了，完全不需要碰 Driver API**。但它给出三个必须读的理由：

1. **新接口先出现在 Driver API**：Runtime API 是 Driver API 之上的一层封装，NVIDIA 往往先发布 Driver 侧接口（例如 VMM 虚拟内存管理、Driver Entry Point Access），Runtime 随后跟进。
2. **部分高级能力只在 Driver API 暴露**：如 Virtual Memory Management（4.18 章）、Green Contexts 等。
3. **理解 Runtime 的实现本质**：`cudaMalloc` / `<<<>>>` 背后是什么，是面试常问、也是排错时的心智模型。

> 一句话结论：**Driver API 的意义在于"看穿 Runtime"，而不是替代它。** 日常写代码继续用 Runtime，需要精细控制时再下沉。

---

## 1. 基本定位与对象模型

- **实现位置**：Driver API 实现在 CUDA 驱动动态库中（Linux `libcuda.so`，Windows `cuda.dll`），随**显卡驱动**安装，而不是随 CUDA Toolkit 安装。
- **命名**：所有入口函数以 `cu` 为前缀（Runtime 以 `cuda` 前缀，`__global__` 函数除外）。
- **风格**：handle-based imperative API，对象用不透明句柄（opaque handle）引用。

表 6（原文）转写 + 记忆锚点：

| 对象 | 句柄类型 | 类比 | 记忆要点 |
|---|---|---|---|
| Device | `CUdevice` | 一块 GPU 卡 | 通过 index 获取（`cuDeviceGet`） |
| Context | `CUcontext` | **CPU 进程** | 一切资源的容器，销毁自动清理 |
| Module | `CUmodule` | **动态库（DLL）** | 设备代码/数据的可加载包 |
| Function | `CUfunction` | 内核入口 | 从 module 里按名字取 |
| Heap memory | `CUdeviceptr` | 设备内存指针 | 本质是整数，可强转 `void*` |
| CUDA array | `CUarray` | 设备上一维/二维数据 | 只能经 texture/surface 访问 |
| Texture object | `CUtexref` | 纹理描述符 | 描述如何解释纹理数据 |
| Surface reference | `CUsurfref` | Surface 描述符 | 描述如何读写 CUDA array |
| Stream | `CUstream` | 执行队列 | 异步执行与并发 |
| Event | `CUevent` | 计时/同步标记 | 配合 stream 使用 |

**记忆法**：`Device → Context（进程）→ Module（DLL）→ Function（入口）`，再加内存（`CUdeviceptr`/`CUarray`）与并发（`CUstream`/`CUevent`）。

---

## 2. 标准生命周期（初始化 → 执行 → 清理）

```
cuInit(0)
  → cuDeviceGetCount / cuDeviceGet        # 探测设备
  → cuCtxCreate(&ctx, 0, dev)             # 创建 context，自动成为当前线程的 current
  → cuModuleLoad(&mod, "kernel.ptx")      # 加载 PTX（或 cubin）
  → cuModuleGetFunction(&fn, mod, "VecAdd")
  → cuMemAlloc / cuMemcpyHtoD             # 设备内存 + 数据上行
  → cuLaunchKernel(fn, gridXYZ, blockXYZ, sharedMem, stream, params, extra)
  → cuMemcpyDtoH                          # 结果下行
  → cuCtxDestroy(ctx)                     # 清理（或交给系统自动清理）
```

```mermaid
flowchart TD
    A[cuInit 0] --> B[cuDeviceGetCount / cuDeviceGet]
    B --> C[cuCtxCreate 成为当前线程 current context]
    C --> D[cuModuleLoad 加载 PTX/cubin]
    D --> E[cuModuleGetFunction 取 kernel 入口]
    E --> F[cuMemAlloc / cuMemcpyHtoD]
    F --> G[cuLaunchKernel 配置 grid/block/args]
    G --> H[cuMemcpyDtoH 回拷结果]
    H --> I[cuCtxDestroy / cuMemFree / cuModuleUnload]
```

关键事实（原文）：

- `cuInit()` 必须在调用任何 Driver API 函数**之前**调用（注意：`cuCtx*`、`cuDevice*`、`cuModule*` 等大部分 cu 函数都受此约束）。
- Kernel 由 **host 代码显式加载**（PTX 或二进制对象）；C++ 写的 kernel 必须**先单独编译成 PTX 或二进制**再加载 —— 这是 driver API 与 `<<<>>>` 用法的本质区别：**编译期与运行期解耦**。
- **跨架构兼容**：想在**未来新架构 GPU** 上运行，必须加载 **PTX 而不是二进制**（cubin）。原因：二进制是架构专属的；PTX 是虚拟 ISA，在加载时由**驱动**编译成目标架构的机器码。

官方示例（`vectorAddDrv` 主机端流程，与配套代码 `vecAddDrv.cu` 一致）：

```c
cuInit(0); cuDeviceGetCount(&deviceCount); cuDeviceGet(&cuDevice, 0);
cuCtxCreate(&cuContext, 0, cuDevice);
cuModuleLoad(&cuModule, "VecAdd.ptx");
cuModuleGetFunction(&vecAdd, cuModule, "VecAdd");
// ... cuMemAlloc / cuMemcpyHtoD ...
void* args[] = { &d_A, &d_B, &d_C, &N };
cuLaunchKernel(vecAdd, blocksPerGrid,1,1, threadsPerBlock,1,1, 0,0, args, 0);
```

---

## 3. Context（3.3.1）

**核心类比：Context ≈ CPU 进程。**

- 所有 Driver API 资源与操作都封装在 context 内；**context 销毁时系统自动清理**其中的模块、内存等资源。
- **每个 context 有独立地址空间**：不同 context 的 `CUdeviceptr` 指向不同内存位置（数值相同也不行）。
- **当前线程唯一性**：一个 host 线程同一时刻只能有一个 current context。`cuCtxCreate()` 会把新 context **push** 到该线程的 current 栈顶并使其 current。
- **栈语义**：每个 host 线程有 current context 栈。`cuCtxPopCurrent()` 把 context 从线程分离（变"floating"，可再被任意线程 push 成 current），并**恢复之前压栈的 context**。
- **引用计数（usage count）**：`cuCtxCreate()` 创建时计数 = 1；`cuCtxAttach()` 加 1，`cuCtxDetach()` 减 1；计数归零时（`cuCtxDetach` 或 `cuCtxDestroy` 使之为 0）context 被销毁。
  - 用途：**第三方库共享同一个 context 时**，各库 attach/detach 管理生命周期，避免互相踩踏。
  - 库自管 context 的写法：`cuCtxPushCurrent()` / `cuCtxPopCurrent()` 包住自己的操作，不污染调用方的 current context。
- **错误行为**：没有 current context 时调用需要 context 的函数，返回 `CUDA_ERROR_INVALID_CONTEXT`。
- **主 context（primary context）**：Runtime 初始化时隐式创建。Driver API 侧可用 `cuCtxGetCurrent()` 取到它，或用 `cuDevicePrimaryCtxRetain()` 从 Driver 侧保留/访问（Runtime 初始化一章）。

> 心得：`cuCtxCreate` 后不必立即 `cuCtxPopCurrent`，因为创建即 current。但**每线程一个 current context** 的规则意味着多线程程序要自己管好上下文（如多线程共享 GPU：主线程创建，子线程 `cuCtxPushCurrent`/`cuCtxPopCurrent`）。

---

## 4. Module（3.3.2）

**核心类比：Module ≈ 动态库 DLL。**

- Module 由 **nvcc 输出**，是设备代码 + 数据的动态可加载包。
- **符号在 module 作用域维护**：函数、全局变量、texture/surface reference 的名字都在 module 内可见，因此独立第三方编写的 module 可以在**同一 context** 中互操作。
- 加载方式三兄弟：
  - `cuModuleLoad(&mod, "file.ptx")`：从文件加载；
  - `cuModuleLoadData(&mod, buffer)`：从内存中的 PTX/cubin 加载；
  - `cuModuleLoadDataEx(&mod, buffer, n, options, values)`：带 JIT 选项加载。
- **JIT 选项**（`CUjit_option`，原文示例用法）：
  - `CU_JIT_ERROR_LOG_BUFFER` + `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`：JIT 编译/链接错误日志；
  - `CU_JIT_INFO_LOG_BUFFER` + size：JIT 信息日志；
  - `CU_JIT_TARGET_FROM_CUCONTEXT`：以当前 context 所在设备为 JIT 目标；
  - `CU_JIT_WALL_TIME`：回写 JIT 墙钟耗时；
  - `CU_JIT_LOG_VERBOSE`：详细日志；
  - `CU_JIT_BINARY_LOADER_THREAD_COUNT`：**多线程加载 cubin 的速度优化**（0 = 用满 CPU 核数）。
  - ⚠️ 版本提示：文档为 v13.5，`CU_JIT_BINARY_LOADER_THREAD_COUNT`、`CU_JIT_WALL_TIME` 等选项在 **CUDA 10.2（Nano）上不存在**，板端实验时只使用 10.2 支持的选项（错误/信息日志这类老选项可用）；新选项留到新 CUDA 再验证。
- **多阶段链接** `cuLinkCreate → cuLinkAddData(PTX0) → cuLinkAddData(PTX1) → cuLinkComplete → cuModuleLoadData(cubin) → cuLinkDestroy`：把多个 PTX 链接成一个 cubin 再加载（`ptxjit` sample）。

```c
// 带错误日志的 JIT 加载（原文示例简化）
CUjit_option options[] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_TARGET_FROM_CUCONTEXT };
void* values[] = { error_log, (void*)BUFFER_SIZE, 0 };
err = cuModuleLoadDataEx(&cuModule, PTXCode, 3, options, values);
if (err != CUDA_SUCCESS) printf("Link error:\n%s\n", error_log);
```

> **踩坑提醒**：
> 1. 用 `nvcc -arch=sm_53` 在 Nano 上生成 PTX，**PTX 虚拟架构不能高于设备**（`compute_53` 的 PTX 才能在 5.3 上 JIT）。
> 2. `cuModuleLoad` 的路径**相对当前工作目录**，脚本切换了目录就跑不起来（`vecAdd.ptx` 找不到）。
> 3. Module 加载的 JIT 耗时会体现在启动开销上，热启动（缓存）后消失；对延迟敏感的部署应用要有意识。

---

## 5. Kernel Execution（3.3.3）—— 本章最易错的地方

`cuLaunchKernel()` 与 `<<< >>>` 的对应关系：

| 概念 | `<<< >>>` | `cuLaunchKernel` 参数 |
|---|---|---|
| grid 维度 | `gridDim.x/y/z` | `gridDimX/Y/Z` |
| block 维度 | `blockDim.x/y/z` | `blockDimX/Y/Z` |
| 动态共享内存 | `<<<g, b, shared, stream>>>` | `sharedMemBytes` |
| stream | `<<<g, b, 0, s>>>` | `hStream` |

**传参有两种方式**：

1. **指针数组方式**（倒数第二个参数）：`void* args[] = { &d_A, &d_B, &d_C, &N }`，第 n 个指针指向第 n 个参数所在的**主机内存**，值会被**逐字节拷贝**进 kernel 参数区。→ 传指针即传指针的值；别把"指向内容的指针"搞混。
2. **参数缓冲方式**（`extra` 选项）：`CU_LAUNCH_PARAM_BUFFER_POINTER` + `CU_LAUNCH_PARAM_BUFFER_SIZE` + `CU_LAUNCH_PARAM_END`，要求缓冲区里参数**按各自对齐要求依次排布**。

**对齐规则（原文重点）**：

- 设备端对齐要求：
  - 内置向量类型：`float4` = 16 字节、`float2` = 8 字节等（见附录 Table 49）；
  - 其他基本类型：与 host 一致，用 `__alignof__()` 获取；
  - 例外：`double`、`long long`、64 位 `long` 在设备端**强制按两个 word 对齐**（host 端若用 `gcc -mno-align-double` 只按一个 word 对齐就对不齐了）；
  - `CUdeviceptr` 是整数但语义是指针，对齐 = `__alignof(void*)`。
- **结构体对齐陷阱**：结构体对齐 = 各字段对齐的最大值。含内置向量类型 / `CUdeviceptr` / 非对齐 double 的结构体，host 与 device 的**对齐和 padding 可能不同**。
  - 示例：`struct { float f; float4 f4; }` —— host 端无 padding；device 端因 `f4` 要求 16 字节对齐，`f` 后会被 padding 12 字节。**跨 host/device 传结构体必须显式对齐或用编译期检查。**

参数缓冲的对齐实现（原文宏）：

```c
#define ALIGN_UP(offset, alignment) \
      (offset) = ((offset) + (alignment) - 1) & ~((alignment) - 1)

#define ADD_TO_PARAM_BUFFER(value, alignment)                   \
    do {                                                        \
        paramBufferSize = ALIGN_UP(paramBufferSize, alignment); \
        memcpy(paramBuffer + paramBufferSize, &(value), sizeof(value)); \
        paramBufferSize += sizeof(value);                       \
    } while (0)
```

> 面试题预警：**"`<<<>>>` 和 `cuLaunchKernel` 的参数传递有什么区别？"** —— 指针数组方式按参数顺序逐个拷贝；参数缓冲方式要求手工按对齐排布，等价但更底层，是很多框架/自定义 runner 的实现方式。

---

## 6. Runtime 与 Driver API 互操作（3.3.4）

- **混用合法**：
  - 先 Driver 建 context → 之后 Runtime 调用**沿用**这个 context（不再新建）；
  - 先 Runtime 初始化 → `cuCtxGetCurrent()` 拿到 primary context，之后 Driver 调用也能用。
- **内存互转合法**（同一 context 内）：`CUdeviceptr` ↔ 指针直接强转：

```c
CUdeviceptr devPtr; float* d_data;
cuMemAlloc(&devPtr, size); d_data = (float*)devPtr;         // driver 分配，runtime 用
cudaMalloc(&d_data, size); devPtr = (CUdeviceptr)d_data;    // runtime 分配，driver 用
```

- **因此**：用 Driver API 写的应用可以调用 Runtime API 写的库（cuFFT、cuBLAS 等）。
- **设备与版本管理类函数可互换使用**（原文：device and version management sections）。

> 心得：这就是"渐进式迁移"的可行性来源——老项目不用推倒重来，可以把关键路径（如 VMM、特殊 launch）局部下沉到 Driver API，其余保留 Runtime。

---

## 7. 踩坑清单（自己写代码时对照检查）

| # | 坑 | 症状 | 对策 |
|---|---|---|---|
| 1 | 忘了 `cuInit` | 所有调用返回 `CUDA_ERROR_NOT_INITIALIZED` | 程序入口第一行 |
| 2 | 没有 current context | `CUDA_ERROR_INVALID_CONTEXT` | `cuCtxCreate` 即 current；多线程注意 push/pop |
| 3 | PTX arch 错误 | `cuModuleLoad` 失败 / "unsupported toolchain" | Nano 用 `-arch=sm_53` |
| 4 | 参数/结构体对齐 | 结果错乱但不报错 | 用 `ALIGN_UP`/显式 padding/`__alignof__` |
| 5 | 参数传参方式混淆 | kernel 收到垃圾值 | 指针数组：放参数**地址**；buffer：按对齐排布 |
| 6 | 忘记 `cuMemFree`/`cuModuleUnload`/`cuCtxDestroy` | 资源泄漏（进程退出前系统会回收，但长驻服务会堆积） | 与创建顺序对称清理 |
| 7 | `cuModuleLoad` 相对路径 | 换个目录启动就失败 | 用绝对路径或固定工作目录 |
| 8 | 把 PTX 当二进制缓存 | 换 GPU 架构后崩 | 缓存/分发用 PTX；cubin 仅限同架构 |

---

## 8. 自测题（先答再看答案）

<details>
<summary>Q1：哪些场景必须（或推荐）用 Driver API？</summary>

A：① 需要 VMM 等只暴露在 Driver API 的高级能力；② 想做显式的 module 加载/内核符号管理（引擎/JIT 风格）；③ 需要精细控制 context（多库协作、多线程、进程级资源隔离）；④ 学习 Runtime 原理/面试。
</details>

<details>
<summary>Q2：为什么"未来新架构"必须加载 PTX 而不是 cubin？</summary>

A：cubin 是面向特定架构的机器码（如 sm_86 的 SASS），新架构无法执行；PTX 是虚拟 ISA，加载时由驱动 JIT 成目标机器码，因此跨代兼容。代价是首次加载有 JIT 编译耗时。
</details>

<details>
<summary>Q3：`cuCtxCreate` 之后为什么还要 `cuCtxPopCurrent`？</summary>

A：创建时 context 已是当前线程的 current。pop 用于把 context 从线程分离（变 floating，可被其他线程 push），并恢复线程原来压栈的 context——库代码自管上下文时常用 `push/pop` 包裹。
</details>

<details>
<summary>Q4：kernel 参数"指针数组"方式里，传 `&d_A` 传的是什么？</summary>

A：`&d_A` 是 `CUdeviceptr`（8 字节整数）的**地址**，Driver 从该地址拷贝 8 字节进 kernel 参数区。所以 args[] 里放的是每个参数在 host 侧的地址，参数值被逐字节拷贝。
</details>

<details>
<summary>Q5：为什么含 `float4` 的结构体在 host/device 上大小可能不同？</summary>

A：结构体对齐取字段对齐最大值；`float4` 要求 16 字节对齐，host 端编译器可能只在 4 字节边界排布（无 padding），device 端按 16 字节对齐并在字段间插 padding。跨宿主机/设备传结构体必须按设备端布局显式对齐。
</details>

<details>
<summary>Q6：Runtime 和 Driver 混用时，谁来创建 context？</summary>

A：谁先建谁负责。Driver 先建 → Runtime 沿用（不会再建）；Runtime 先初始化 → 拿 `cuCtxGetCurrent()` 得到的 primary context 用。两个方向都合法。
</details>

<details>
<summary>Q7：`CU_JIT_BINARY_LOADER_THREAD_COUNT` 解决什么问题？</summary>

A：加速 cubin/PTX 的模块加载：用多线程（0 = 用满 CPU 核数）并行处理加载的部分，降低大 module 的首加载延迟（如大型推理引擎）。
</details>

<details>
<summary>Q8：`CUdeviceptr` 和 `void*` 是什么关系？</summary>

A：同一 context 内地址空间共享，可双向强转；它是"带指针语义的整数"。跨 context 的 `CUdeviceptr` 数值相同也指向不同内存。
</details>

<details>
<summary>Q9：`cuModuleLoadDataEx` 的 `CU_JIT_TARGET_FROM_CUCONTEXT` 有什么用？</summary>

A：让 JIT 以当前 context 绑定的设备为目标架构生成代码，避免对目标 GPU 架构做错误的猜测（例如程序里有多个设备时）。
</details>

<details>
<summary>Q10：为什么说"绝大多数应用不需要 Driver API"，但本章仍值得读？</summary>

A：Runtime API 能覆盖 99% 使用场景且性能一致；Driver API 的价值在底层控制、新接口先行、以及理解 Runtime 行为——排错和面试都吃得开。
</details>

---

## 9. 对应练习（Nano 实操，配合 `notes/code/03-driver-api/`）

- [ ] **Lab 3.3-1（必做）**：`make run` 跑通 `vecAddDrv`（driver 版）+ `vecAdd`（runtime 版），确认结果 PASS，对比两种写法差异。
- [ ] **Lab 3.3-2（必做）**：给 `vecAddDrv` 加计时（host 侧 clock 或 `cuEvent`），对比两个版本耗时。
- [ ] **Lab 3.3-3（进阶）**：改用**参数缓冲方式**传参（`CU_LAUNCH_PARAM_BUFFER_POINTER`），先用 `ALIGN_UP` 对齐跑通；再故意不对齐 `float4` 参数，观察错误/异常结果。
- [ ] **Lab 3.3-4（进阶）**：用 `cuModuleLoadDataEx` + `CU_JIT_ERROR_LOG_BUFFER` / `CU_JIT_INFO_LOG_BUFFER` 打印 JIT 日志与耗时（10.2 可用）；`CU_JIT_WALL_TIME`、`CU_JIT_BINARY_LOADER_THREAD_COUNT` 等新选项记录在案，留给新 CUDA 再验证。
- [ ] **Lab 3.3-5（挑战）**：编写两个 PTX（如 `vecAdd` 与 `saxpy`），用 `cuLink*` 链接成一个 cubin 加载调用。
- [ ] **Lab 3.3-6（排错训练）**：故意制造 `CUDA_ERROR_INVALID_CONTEXT`（先 pop 再 launch），用 `cuGetErrorName/String` 打印错误码并修复。

---

## 10. 面试话术（10 秒钟版本）

> "Driver API 是 Runtime API 的底层依赖，在驱动里实现、`cu` 前缀、handle 式风格。核心对象是 Device → Context（约等于进程）→ Module（约等于 DLL）→ Function。典型流程 cuInit → cuCtxCreate → cuModuleLoad(PTX) → cuModuleGetFunction → cuLaunchKernel。它跨架构兼容的关键是加载 PTX 而不是 cubin——PTX 在加载时由驱动 JIT。日常开发用 Runtime 就够，Driver API 用于 VMM 等高级接口、模块显式管理和理解 Runtime 行为。"

---

## 11. 本章与文档其他章节的关联

- **2.7 NVCC**：module 从哪来（`nvcc -ptx` / `nvcc -cubin`）。
- **3.4 多 GPU**：Context 与设备绑定、多 context 的地址空间隔离。
- **4.1 Unified Memory**：`cuMemAllocManaged` 是 Driver 侧的统一内存接口。
- **4.18 Virtual Memory Management**：只在 Driver API 暴露的高级内存接口，是本章"为什么需要 driver API"的最好例证。
- **4.2 CUDA Graphs**：graph 的实例化/启动也有 Driver 版接口。
