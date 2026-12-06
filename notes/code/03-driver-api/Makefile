# 3.3 Driver API 示例构建脚本 — 面向 Jetson Nano (JetPack 4.6, CUDA 10.2, sm_53)
# 用法：
#   make        构建 ptx + 两个可执行文件
#   make run    构建并运行（在本目录内执行，PTX 按相对路径加载）
#   make clean  清理
# 换新显卡/新 JetPack 时把 ARCH 改掉即可（例如 sm_87 / sm_89）。

CUDA_PATH ?= /usr/local/cuda
NVCC      ?= $(CUDA_PATH)/bin/nvcc
ARCH      ?= sm_53
NVCCFLAGS := -arch=$(ARCH)
LDLIBS    := -lcuda

BINS := vecAddDrv vecAdd

.PHONY: all run clean

all: vecAdd_kernel.ptx $(BINS)

# kernel 单独编译为 PTX（driver 版在运行时加载它）
vecAdd_kernel.ptx: vecAdd_kernel.cu
	$(NVCC) $(NVCCFLAGS) -ptx -o $@ $<

# driver 版：主机程序链接 libcuda，运行期加载 vecAdd_kernel.ptx
vecAddDrv: vecAddDrv.cu vecAdd_kernel.ptx
	$(NVCC) $(NVCCFLAGS) -o $@ vecAddDrv.cu $(LDLIBS)

# runtime 版：常规 nvcc 编译（自动链接 cudart）
vecAdd: vecAdd.cu
	$(NVCC) $(NVCCFLAGS) -o $@ vecAdd.cu

run: all
	./vecAddDrv
	./vecAdd

clean:
	rm -f $(BINS) *.ptx
