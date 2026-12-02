LLVM_MC ?= llvm-mc
LLD     ?= ld.lld
CC      ?= gcc
CFLAGS  ?= -O3 -Wall -Wextra -std=c11

.PHONY: all clean test disasm

all: kernels.hsaco bench

kernels.o: kernels.s
	$(LLVM_MC) -triple amdgcn-amd-amdhsa -mcpu=gfx1151 -filetype=obj $< -o $@

kernels.hsaco: kernels.o
	$(LLD) -shared $< -o $@

bench: bench.c
	$(CC) $(CFLAGS) $< -o $@ -ldl -lm

test: all
	./bench --cpu-test

disasm: kernels.hsaco
	llvm-objdump -d --mcpu=gfx1151 $<

clean:
	rm -f kernels.o kernels.hsaco bench
