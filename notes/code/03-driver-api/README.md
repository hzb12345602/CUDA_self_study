# 3.3 Driver API 配套代码

对应笔记：`notes/03-advanced/03-driver-api.md`

## 文件

| 文件 | 说明 |
|---|---|
| `vecAdd_kernel.cu` | 只含 kernel 的 device 代码，被编译为 `vecAdd_kernel.ptx` |
| `vecAddDrv.cu` | Driver API 主机端程序：显式加载 PTX、分配内存、`cuLaunchKernel` |
| `vecAdd.cu` | Runtime API 版本，用于对照 |
| `Makefile` | 面向 Jetson Nano（`sm_53` / CUDA 10.2）的构建脚本 |

## 构建与运行（在 Nano 上）

```bash
cd notes/code/03-driver-api
make run
```

等价的手动步骤（便于理解 Makefile）：

```bash
# 1) 生成 PTX（注意 -arch=sm_53：PTX 架构不能高于设备）
/usr/local/cuda/bin/nvcc -arch=sm_53 -ptx -o vecAdd_kernel.ptx vecAdd_kernel.cu

# 2) 编译 driver 版（链接 libcuda）
/usr/local/cuda/bin/nvcc -arch=sm_53 -o vecAddDrv vecAddDrv.cu -lcuda

# 3) 运行（必须有 vecAdd_kernel.ptx 且在当前目录）
./vecAddDrv
```

预期输出：

```
vecAddDrv: vecadd result is PASS (A=1.0, B=2.0, expect C=3.0)
vecAdd(Runtime): vecadd result is PASS (A=1.0, B=2.0, expect C=3.0)
```

## 排错速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `cuModuleLoad` 失败，错误日志提到架构 | PTX 与设备架构不匹配 | 确认 `-arch=sm_53`（或新卡对应的 `sm_xx`） |
| `cuModuleLoad` 报文件不存在 | 工作目录不对，`vecAdd_kernel.ptx` 相对路径找不到 | 在代码目录内运行，或改用绝对路径 |
| `CUDA_ERROR_INVALID_CONTEXT` | 当前线程没有 current context | `cuCtxCreate` 之后直接调用；多线程用 push/pop |
| `CUDA_ERROR_NOT_INITIALIZED` | 忘了 `cuInit` | 入口第一步调用 |
| 链接报 `undefined reference to cu*` | 没加 `-lcuda` | Makefile 已带 `LDLIBS := -lcuda` |

## 下一步练习建议

1. 用 `cuEvent` 给 kernel 计时（对应笔记第 9 节 Lab 3.3-2）。
2. 改成参数缓冲方式传参（Lab 3.3-3）。
3. 试 `cuModuleLoadDataEx` + `CU_JIT_LOG_VERBOSE`，观察 JIT 过程（Lab 3.3-4）。
