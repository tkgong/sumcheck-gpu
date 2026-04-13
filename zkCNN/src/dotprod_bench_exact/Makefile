CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -march=native

all: dotprod_bench_exact

dotprod_bench_exact: bench_dotprod.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f dotprod_bench_exact
