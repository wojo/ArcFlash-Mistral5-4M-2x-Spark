# Modified for ArcFlash (2026), see NOTICE.
# NemoChonk-Nano-95B-A7B-Preview Custom CUDA 13 Engine
# Targets both NVIDIA RTX PRO 6000 Blackwell (sm_120a) and DGX Spark GB10 (sm_121a).
#
# Usage:
#   make -j8                    # Build fatbin for BOTH sm_120a and sm_121a
#   make -j8 TARGET=spark       # Build for DGX Spark (sm_121a) only
#   make -j8 TARGET=pro6000     # Build for RTX PRO 6000 (sm_120a) only
#   make test                   # Run host tests, then GPU numerical parity + microbench suite
#   make test-host              # Build and run the C++ host tests only (no CUDA or GPU needed)

NVCC      ?= nvcc
CXX       ?= g++
CC        ?= gcc
BUILD_DIR ?= build
TARGET    ?= both

ifeq ($(TARGET),spark)
  GENCODE := -gencode arch=compute_121a,code=sm_121a
else ifeq ($(TARGET),pro6000)
  GENCODE := -gencode arch=compute_120a,code=sm_120a
else
  GENCODE := -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_121a,code=sm_121a
endif

CUDA_INC  := /usr/local/cuda/include
COMMON_INC := -Iinclude -I$(CUDA_INC)
DEPFLAGS  := -MMD -MP

HAVE_IBVERBS := $(wildcard /usr/include/infiniband/verbs.h)
ifneq ($(HAVE_IBVERBS),)
  RDMA_CFLAGS := -DNC_HAVE_IBVERBS=1
  RDMA_LIBS   := -libverbs
else
  RDMA_CFLAGS :=
  RDMA_LIBS   :=
endif

CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter -pthread $(COMMON_INC) $(RDMA_CFLAGS) $(DEPFLAGS)
CFLAGS    := -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -pthread -fPIC $(COMMON_INC) $(DEPFLAGS)
NVCCFLAGS := -O3 -std=c++17 $(GENCODE) --use_fast_math -Xptxas=-v $(COMMON_INC) $(RDMA_CFLAGS) $(DEPFLAGS) \
             -Xcompiler "-Wall -Wno-unused-parameter -pthread"
LDFLAGS   := -lcublasLt -lcublas -lcuda -lpthread -ldl -lrt $(RDMA_LIBS)

KERNEL_SRCS := \
	src/kernels/wide_residual.cu \
	src/kernels/quant_gemm.cu \
	src/kernels/fitq_kernels.cu \
	src/kernels/gdp_kernels.cu \
	src/kernels/sparse_mqa_kernels.cu \
	src/kernels/moe_kernels.cu \
	src/kernels/lm_head_mtp.cu \
	src/kernels/vision_kernels.cu \
	src/kernels/rdma_collectives.cu

KERNEL_OBJS := $(patsubst src/kernels/%.cu,$(BUILD_DIR)/k_%.o,$(KERNEL_SRCS))
# ArcFlash sources: every src/af/*.cu and src/af/*.cpp is built and linked automatically
AF_CU_SRCS  := $(sort $(wildcard src/af/*.cu))
AF_CPP_SRCS := $(sort $(wildcard src/af/*.cpp))
AF_OBJS     := $(patsubst src/af/%.cu,$(BUILD_DIR)/af_%.cu.o,$(AF_CU_SRCS)) $(patsubst src/af/%.cpp,$(BUILD_DIR)/af_%.cpp.o,$(AF_CPP_SRCS))
LOADER_OBJ  := $(BUILD_DIR)/weight_loader.o
TP_OBJ      := $(BUILD_DIR)/tp_comm.o
RDMA_OBJ    := $(BUILD_DIR)/rdma_mesh.o
SHM_OBJ     := $(BUILD_DIR)/shm_ring.o
SHM_SO      := $(BUILD_DIR)/libnc_shm.so
ENGINE_OBJ  := $(BUILD_DIR)/engine.o
MAIN_OBJ    := $(BUILD_DIR)/main.o
TEST_OBJ    := $(BUILD_DIR)/test_kernels.o

HOST_TESTS  := $(BUILD_DIR)/test_tool_choice $(BUILD_DIR)/test_prefill_chunk $(BUILD_DIR)/test_copy_draft $(BUILD_DIR)/test_think_budget $(BUILD_DIR)/test_graph_lru $(BUILD_DIR)/test_weight_overlay $(BUILD_DIR)/test_time_accounting $(BUILD_DIR)/test_json_constraint
IPC_HOST_TESTS := $(BUILD_DIR)/test_async_ipc_cancel
# ArcFlash host tests: tests/test_af_*.cpp, linked with the host-only sources in src/af/*.cpp
AF_HOST_TESTS := $(patsubst tests/%.cpp,$(BUILD_DIR)/%,$(sort $(wildcard tests/test_af_*.cpp)))

ALL_BINS := $(BUILD_DIR)/nemochonk_engine $(BUILD_DIR)/test_kernels $(SHM_SO)

all: $(ALL_BINS)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/k_%.o: src/kernels/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(BUILD_DIR)/af_%.cu.o: src/af/%.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(BUILD_DIR)/af_%.cpp.o: src/af/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(LOADER_OBJ): src/weight_loader.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(TP_OBJ): src/tp_comm.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(RDMA_OBJ): src/rdma_mesh.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(SHM_OBJ): src/shm_ring.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(SHM_SO): $(SHM_OBJ) | $(BUILD_DIR)
	$(CC) -shared -o $@ $< -lpthread -lrt

$(ENGINE_OBJ): src/engine.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(MAIN_OBJ): src/main.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(TEST_OBJ): tests/test_kernels.cu | $(BUILD_DIR)
	$(NVCC) $(NVCCFLAGS) -MF $(@:.o=.d) -c $< -o $@

$(BUILD_DIR)/nemochonk_engine: $(KERNEL_OBJS) $(AF_OBJS) $(LOADER_OBJ) $(TP_OBJ) $(RDMA_OBJ) $(SHM_OBJ) $(ENGINE_OBJ) $(MAIN_OBJ)
	$(NVCC) $(GENCODE) $^ -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_kernels: $(KERNEL_OBJS) $(AF_OBJS) $(LOADER_OBJ) $(TP_OBJ) $(RDMA_OBJ) $(SHM_OBJ) $(ENGINE_OBJ) $(TEST_OBJ)
	$(NVCC) $(GENCODE) $^ -o $@ $(LDFLAGS)

$(HOST_TESTS): $(BUILD_DIR)/%: tests/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MT $@ -MF $@.d $< -o $@

$(IPC_HOST_TESTS): $(BUILD_DIR)/%: tests/%.cpp src/main.cpp $(patsubst src/af/%.cpp,$(BUILD_DIR)/af_%.cpp.o,$(AF_CPP_SRCS)) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -O0 -ffunction-sections -fdata-sections -MT $@ -MF $@.d $< $(filter %.o,$^) -Wl,--gc-sections -o $@

$(AF_HOST_TESTS): $(BUILD_DIR)/%: tests/%.cpp $(patsubst src/af/%.cpp,$(BUILD_DIR)/af_%.cpp.o,$(AF_CPP_SRCS)) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -MT $@ -MF $@.d $(filter %.cpp,$^) $(filter %.o,$^) -o $@

# ArcFlash GPU tests with a main() of their own, linked with all engine objects: `make TARGET=spark build/af/rdma_fault` builds
# tests/af/rdma_fault.cu. tools/gpuemu holds fake_mesh.h, which starts two ranks in one process.
$(BUILD_DIR)/af/%: tests/af/%.cu $(KERNEL_OBJS) $(AF_OBJS) $(LOADER_OBJ) $(TP_OBJ) $(RDMA_OBJ) $(SHM_OBJ) $(ENGINE_OBJ)
	mkdir -p $(@D)
	$(NVCC) $(NVCCFLAGS) -Itools/gpuemu -MF $@.d -c $< -o $@.o
	$(NVCC) $(GENCODE) $@.o $(filter %.o,$^) -o $@ $(LDFLAGS)

test-host: $(HOST_TESTS) $(IPC_HOST_TESTS) $(AF_HOST_TESTS)
	@set -e; for t in $^; do echo "$$t"; ./$$t; done

test: test-host $(BUILD_DIR)/test_kernels
	./$(BUILD_DIR)/test_kernels

clean:
	rm -rf $(BUILD_DIR)

-include $(wildcard $(BUILD_DIR)/*.d $(BUILD_DIR)/af/*.d)

.PHONY: all test test-host clean
