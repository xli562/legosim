BENCHMARK_ROOT = $(SIMULATOR_ROOT)/simulations/waferscale_gemm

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
gemm: bin/asic bin/cpu
urt: bin/urt_asic bin/urt_cpu

# Native ASIC model: header-only sync protocol, no interchiplet library.
bin/asic: obj/gemm_asic.o | bin
	$(CC) $< -o $@ -pthread

bin/urt_asic: obj/urt_asic.o | bin
	$(CC) $< -o $@ -pthread

bin/urt_cpu: src/urt_cpu.cpp | bin
	$(CC) $(CFLAGS) $< -o $@

# CPU program run under Sniper: needs the syscall API library.
bin/cpu: obj/gemm_cpu.o | bin
	$(CC) $< $(INTERCHIPLET_C_LIB) -o $@ -pthread

obj/%.o: src/%.cpp src/comms_protocol.h | obj
	$(CC) $(CFLAGS) -c $< -o $@

bin obj:
	mkdir -p $@

# Clean generated files.
clean:
	rm -rf bench.txt delayInfo.txt buffer* message_record.txt
	rm -rf proc_r*_t* *.log
	rm -rf obj bin
