CXX ?= g++
CXXFLAGS = -O3 -std=c++17 -march=native

all: bench

bench: bench.cpp
	$(CXX) $(CXXFLAGS) bench.cpp -o bench

run: bench
	./bench --in 4096 --out 4096 --iters 1 --warmup 0 --seed 1

clean:
	rm -f bench
