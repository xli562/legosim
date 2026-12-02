BENCHMARK_ROOT = $(SIMULATOR_ROOT)/simulations/waferscale_gemm
RUN_DIR ?= $(CURDIR)
SRC_DIR = $(RUN_DIR)/src
OBJ_DIR = $(RUN_DIR)/obj
BIN_DIR = $(RUN_DIR)/bin

# Compiler environment
CC = g++
CFLAGS = -Wall -Werror -g -std=c++11 \
         -I$(SIMULATOR_ROOT)/dependencies/interchiplet/includes \
         -I$(SIMULATOR_ROOT)/dependencies/interchiplet/thirdparty/spdlog/include
INTERCHIPLET_C_LIB=$(SIMULATOR_ROOT)/dependencies/interchiplet/lib/libinterchiplet_c.a
INTERCHIPLET=../../dependencies/interchiplet/bin/interchiplet

# Targets
.PHONY: all gemm urt clean
all: urt
gemm: $(BIN_DIR)/gemm_asic $(BIN_DIR)/gemm_cpu
urt: $(BIN_DIR)/urt_asic $(BIN_DIR)/urt_cpu

$(OBJ_DIR)/gemm_asic.o $(OBJ_DIR)/gemm_cpu.o: CFLAGS += -DDO_GEMM_ASSERT

# Native ASIC model: header-only sync protocol, no interchiplet library.
$(BIN_DIR)/gemm_asic: $(OBJ_DIR)/gemm_asic.o | $(BIN_DIR)
	$(CC) $< -o "$@" -pthread

$(BIN_DIR)/urt_asic: $(OBJ_DIR)/urt_asic.o | $(BIN_DIR)
	$(CC) $< -o "$@" -pthread

$(BIN_DIR)/urt_cpu: $(OBJ_DIR)/urt_cpu.o | $(BIN_DIR)
	$(CC) $< -o "$@"

# CPU program run under Sniper: needs the syscall API library.
$(BIN_DIR)/gemm_cpu: $(OBJ_DIR)/gemm_cpu.o $(INTERCHIPLET_C_LIB) | $(BIN_DIR)
	$(CC) $< $(INTERCHIPLET_C_LIB) -o "$@" -pthread

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.cpp $(SRC_DIR)/comms_protocol.h | $(OBJ_DIR)
	$(CC) $(CFLAGS) -c "$<" -o "$@"

$(BIN_DIR) $(OBJ_DIR):
	mkdir -p "$@"

# Clean this run's build outputs, preserving simulation results.
clean:
	rm -rf -- "$(OBJ_DIR)" "$(BIN_DIR)"
