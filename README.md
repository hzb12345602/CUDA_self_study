# CUDA 学习仓库（Jetson Nano 远程版）

以 Jetson Nano 为载体的 CUDA 编程 / Transformer 推理部署学习记录与作品集仓库。

- **主目标**：系统掌握 CUDA 编程（从 SIMT kernel 到高级特性），并把 PyTorch / TensorFlow 模型部署进推理引擎（ONNX → TensorRT），最终形成可展示的工程作品。
- **文档依据**：[CUDA Programming Guide（官方 v13.5）](https://docs.nvidia.com/cuda/cuda-programming-guide/index.html)
- **当前硬件**：Jetson Nano 4GB 开发者套件（远程 SSH，无显示器），就绪；未来计划上独立显卡。
  - 关键约束：Maxwell 架构 / `sm_53`、**无 Tensor Core**、无 DP4A、CUDA 10.2、Ubuntu 18.04（JetPack 4.x 已停止维护）。详见 `plan/study-plan.md` 的硬件画像。
- **用法**：本仓库按"官方章节 → 笔记 → 可运行实验 → 报告"组织，全部代码在 Nano 上可构建运行。

## 目录结构

```
CUDA_GPU_coding/
├── README.md                       # 本文件：仓库导览与进度
├── notes/                          # 官方文档笔记
│   ├── README.md                   #   笔记索引 + 官方章节 ↔ 笔记 ↔ 实验映射表
│   ├── _template.md                #   笔记模板（新章节照此写）
│   ├── cheatsheet/                 #   速查表（Runtime ↔ Driver API 对照等）
│   ├── 02-basics/
│   │   └── 00-execution-model.md   #   执行模型合成笔记：流/事件 · 软件层级 · 硬件调度（✅）
│   ├── 03-advanced/
│   │   └── 03-driver-api.md        #   3.3 Driver API 笔记（已完成 ✅）
│   └── code/03-driver-api/         #   3.3 配套代码：vecAddDrv / vecAdd / Makefile
├── plan/
│   └── study-plan.md               # 学习方法评估 + 分阶段计划 + 作品集设计
└── exercises/README.md             # 实验题库：每章做什么实验（按阶段分组）
```

## 快速开始

```bash
# 在 Nano 上
cd notes/code/03-driver-api
make run        # 构建 PTX + 两个可执行文件并运行
# 预期输出：
# vecAddDrv: vecadd result is PASS (A=1.0, B=2.0, expect C=3.0)
# vecAdd(Runtime): vecadd result is PASS (A=1.0, B=2.0, expect C=3.0)
```

## 学习进度

> 每完成一章笔记/实验，勾选并更新 `notes/README.md`。保持"一章一闭环"（笔记 + 可运行代码 + 一句话报告）。

### 笔记进度（按官方章节）

- [x] 3.3 The CUDA Driver API
- [ ] 1.1–1.3 基础概念（1.2 已并入执行模型笔记；1.1/1.3 待读）
- [x] 执行模型合成笔记：1.2 编程模型 / 2.5 异步执行（流/事件）/ 5.9 硬件执行模型（`notes/02-basics/00-execution-model.md`）
- [ ] 2.1 CUDA C++ / 2.3 SIMT Kernels / 2.4 Tile Kernels
- [ ] 2.6 Unified & System Memory / 2.7 NVCC
- [ ] 3.1–3.2 高级 API 与 kernel 编程
- [ ] 4.1 Unified Memory / 4.2 CUDA Graphs / 4.4 Cooperative Groups / 4.21 Dynamic Parallelism
- [ ] 5.1 Compute Capabilities（结合自己设备 `sm_53` 精读）

### 作品路线（详见 `plan/study-plan.md`）

- [ ] 作品 1：CUDA kernel 优化报告（矩阵乘 / 归约 / softmax，含对比表与 nsys/手写计时）
- [ ] 作品 2：端到端部署 pipeline（YOLO 视频流 → TensorRT FP16/INT8 → 性能与精度报告）
- [ ] 作品 3：Transformer 推理优化实证（ONNX → TensorRT/量化，batch/序列长度扫描，延迟-精度权衡报告）

## 同步到 GitHub

```bash
git init
git add .
git commit -m "init: CUDA learning notes (3.3 Driver API) + study plan"
git remote add origin git@github.com:<你的用户名>/<仓库名>.git
git push -u origin main
```

- `.gitignore` 已忽略编译产物（`*.ptx`、可执行文件等），笔记与源码可放心入库。
- 建议开分支做实验：`lab/<章节>-<实验名>`，可用 PR 保留"实验-结论"的演进痕迹，面试展示时很有说服力。

## 免责说明

本仓库笔记基于官方文档整理并加入个人理解与实验记录；硬件为 Jetson Nano，个别章节特性受硬件限制（见映射表中的"Nano 可练"列），不代表新硬件不可用。
