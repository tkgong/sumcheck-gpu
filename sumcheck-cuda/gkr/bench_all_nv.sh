#!/bin/bash
for nv in 10 12 14 16 18 20 22 24 25; do
  echo "=== nv=$nv ==="
  # Warm up first, then profile 5 iterations
  ./gkr_sumcheck_v4 --prove-bench $nv 3 > /dev/null 2>&1
  nsys profile --stats=true --output=prof_nv${nv} --force-overwrite=true \
    ./gkr_sumcheck_v4 --prove-bench $nv 5 2>&1 | grep -E "avg_prove_ms|prove_match"
  echo "--- API ---"
  nsys stats --report cuda_api_sum --force-export=true prof_nv${nv}.nsys-rep 2>&1 | grep -E "cudaMalloc|cudaFree|cudaMemcpy|cudaDeviceSynchronize|cudaLaunchKernel"
  echo "--- Kernels ---"
  nsys stats --report cuda_gpu_kern_sum --force-export=true prof_nv${nv}.nsys-rep 2>&1 | grep -E "Total Time|round_eval|fix_round|fix_g|build_f1gu|build_hg|reduce_fp|RadixSort|ReduceByKey|scale_dense|scatter"
  echo ""
done