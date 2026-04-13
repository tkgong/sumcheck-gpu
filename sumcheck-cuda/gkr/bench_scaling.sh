#!/bin/bash

BINARY=./gkr_sumcheck_v4

echo "========================================"
echo "  PART 1: Warm runtime (no profiler)"
echo "========================================"
echo ""
echo "nv,avg_prove_ms"
for nv in 10 12 14 16 18 20 22 24 25; do
  avg=$(${BINARY} --prove-bench $nv 10 2>&1 | grep avg_prove_ms | cut -d= -f2)
  echo "$nv,$avg"
done

echo ""
echo "========================================"
echo "  PART 2: Profiled runs (5 iters each)"
echo "========================================"

for nv in 10 12 14 16 18 20 22 24 25; do
  echo ""
  echo "=== nv=$nv ==="

  # Warm up (discard)
  ${BINARY} --prove-bench $nv 3 > /dev/null 2>&1

  # Profile 5 iterations
  nsys profile --output=prof_nv${nv} --force-overwrite=true \
    ${BINARY} --prove-bench $nv 5 > /dev/null 2>&1

  echo "--- CUDA API ---"
  nsys stats --report cuda_api_sum --force-export=true prof_nv${nv}.nsys-rep 2>&1 \
    | grep -E "cudaMalloc|cudaFree|cudaMemcpy |cudaDeviceSynchronize|cudaLaunchKernel"

  echo "--- GPU Kernels ---"
  nsys stats --report cuda_gpu_kern_sum --force-export=true prof_nv${nv}.nsys-rep 2>&1 \
    | grep -E "round_eval|fix_round|fix_g|build_f1gu|build_hg|reduce_fp|RadixSort|ReduceByKey|scale_dense|scatter"

  echo "--- Mem Size ---"
  nsys stats --report cuda_gpu_mem_size_sum --force-export=true prof_nv${nv}.nsys-rep 2>&1 \
    | grep -E "Host-to-Device|Device-to-Host|Device-to-Device|memset"
done