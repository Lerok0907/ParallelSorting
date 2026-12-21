CC = gcc
CFLAGS = -O3 -std=c11 -Wall -Wextra -Wpedantic
OMPFLAGS = -fopenmp
ifeq ($(shell uname),Darwin)
OMPFLAGS = -Xpreprocessor -fopenmp -isystem /opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp
endif

.PHONY: all test clean
all: bin/sort_pthreads bin/sort_openmp bin/sort_mpi

bin:
	mkdir -p bin

bin/sort_pthreads: src/sort_pthreads.c src/shared.h src/common.h | bin
	$(CC) $(CFLAGS) $< -o $@ -pthread

bin/sort_openmp: src/sort_openmp.c src/shared.h src/common.h | bin
	$(CC) $(CFLAGS) $< -o $@ $(OMPFLAGS)

bin/sort_mpi: src/sort_mpi.c src/common.h | bin
	mpicc $(CFLAGS) $< -o $@

test: all
	python3 tests/run_tests.py

clean:
	$(RM) bin/sort_pthreads bin/sort_openmp bin/sort_mpi
