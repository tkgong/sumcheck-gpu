ZKCNN_ROOT ?= /home/tkgong/zkCNN_complete
CONDA_PREFIX ?= /home/tkgong/miniconda3/envs/zkp
CXX ?= $(CONDA_PREFIX)/bin/x86_64-conda-linux-gnu-g++
CXXFLAGS ?= -O3 -std=gnu++14 -fPIC
CPPFLAGS ?= -DMCLBN_NO_AUTOLINK -DMCL_DONT_USE_OPENSSL -DMCL_NO_AUTOLINK -DMCL_USE_LLVM=1

INCLUDES = -I$(ZKCNN_ROOT)/src -I$(ZKCNN_ROOT)/3rd -I$(ZKCNN_ROOT)/3rd/hyrax-bls12-381/3rd/mcl/include -isystem $(CONDA_PREFIX)/include
LIBDIRS = -L$(ZKCNN_ROOT)/build/lib -L$(CONDA_PREFIX)/lib
LIBS = -lmcl -lmclbn384_256 -lgmpxx -lgmp
RPATH = -Wl,-rpath,$(ZKCNN_ROOT)/build/lib -Wl,-rpath,$(CONDA_PREFIX)/lib
SOURCES = \
	bench_fc.cpp \
	$(ZKCNN_ROOT)/src/prover.cpp \
	$(ZKCNN_ROOT)/src/utils.cpp \
	$(ZKCNN_ROOT)/src/polynomial.cpp \
	$(ZKCNN_ROOT)/src/circuit.cpp \
	$(ZKCNN_ROOT)/3rd/hyrax-bls12-381/src/polyProver.cpp \
	$(ZKCNN_ROOT)/3rd/hyrax-bls12-381/src/polyVerifier.cpp \
	$(ZKCNN_ROOT)/3rd/hyrax-bls12-381/src/utils.cpp \
	$(ZKCNN_ROOT)/3rd/hyrax-bls12-381/src/timer.cpp

all: fc_bench_exact

fc_bench_exact: $(SOURCES)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(INCLUDES) $(SOURCES) -o $@ $(LIBDIRS) $(LIBS) $(RPATH)

run: fc_bench_exact
	./fc_bench_exact --parallel 1 --in 128 --out 128 --iters 3 --warmup 1 --seed 7

clean:
	rm -f fc_bench_exact
