BENCHMARK_ROOT = $(SIMULATOR_ROOT)/simulations/waferscale_gemm
CXXUTILS_DIR = $(SIMULATOR_ROOT)/dependencies/cxxutils

# Compiler environment
CC = g++
CFLAGS = -Wall -Werror -g -std=c++11 \
         -I$(SIMULATOR_ROOT)/dependencies/interchiplet/includes \
         -I$(SIMULATOR_ROOT)/dependencies/interchiplet/thirdparty/spdlog/include \
         -I$(CXXUTILS_DIR)
INTERCHIPLET_C_LIB=$(SIMULATOR_ROOT)/dependencies/interchiplet/lib/libinterchiplet_c.a
INTERCHIPLET=../../dependencies/interchiplet/bin/interchiplet

# Targets
ASIC_TARGET = bin/asic
MEM_TARGET  = bin/mem
CPU_TARGET  = bin/cpu

all: bin_dir obj_dir $(ASIC_TARGET) $(CPU_TARGET) $(MEM_TARGET)

# Native ASIC model: header-only sync protocol, no interchiplet library.
$(ASIC_TARGET): obj/asic.o
	$(CC) $< -o $@ -pthread

# Memory ASIC
$(MEM_TARGET): obj/mem.o
	$(CC) $< -o $@ -pthread

# CPU program run under Sniper: needs the syscall API library.
$(CPU_TARGET): obj/cpu.o
	$(CC) $< $(INTERCHIPLET_C_LIB) -o $@ -pthread

# Rule for C object
obj/%.o: src/%.cpp src/comms_protocol.h $(CXXUTILS_DIR)/logging.h
	$(CC) $(CFLAGS) -c $< -o $@

# Directory for binary files.
bin_dir:
	mkdir -p bin

# Directory for object files for C.
obj_dir:
	mkdir -p obj

# Clean generated files.
clean:
	rm -rf bench.txt delayInfo.txt buffer* message_record.txt
	rm -rf proc_r*_t* *.log
	rm -rf obj bin
