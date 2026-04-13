#!/bin/bash
set -e

NVCC=/usr/local/cuda-12.6/bin/nvcc
FLAGS="-O3 -arch=sm_89 -I$HOME/.local/include -L$HOME/.local/lib -lmcl -ccbin /usr/bin/g++-11"
NV=20
WARMUP_ITERS=10
PROFILE_ITERS=5

echo "=== Compiling all versions ==="
$NVCC $FLAGS -o gkr_v1 sumcheck.cu host_format.cpp -lstdc++
$NVCC $FLAGS -o gkr_v2 sumcheck_v2.cu host_format.cpp -lstdc++
$NVCC $FLAGS -o gkr_v3 sumcheck_v3.cu host_format.cpp -lstdc++
$NVCC $FLAGS -o gkr_v4 sumcheck_v4.cu host_format.cpp -lstdc++
echo "All compiled."

echo ""
echo "=== Runtime benchmarks (warm, $WARMUP_ITERS iterations) ==="
for v in 1 2 3 4; do
  echo "--- v${v} ---"
  ./gkr_v${v} --prove-bench $NV $WARMUP_ITERS | grep avg_prove_ms
done

echo ""
echo "=== Profiling each version ($PROFILE_ITERS iterations) ==="
for v in 1 2 3 4; do
  echo "--- Profiling v${v} ---"
  nsys profile --stats=true --output=prof_v${v} --force-overwrite=true \
    ./gkr_v${v} --prove-bench $NV $PROFILE_ITERS 2>&1 | head -5

  {
    echo "============================================"
    echo "  PROFILE: v${v}  (nv=$NV, iters=$PROFILE_ITERS)"
    echo "============================================"
    echo ""
    echo "--- CUDA API Summary ---"
    nsys stats --report cuda_api_sum --force-export=true prof_v${v}.nsys-rep 2>&1 | grep -A 30 "CUDA API Summary"
    echo ""
    echo "--- CUDA GPU Kernel Summary ---"
    nsys stats --report cuda_gpu_kern_sum --force-export=true prof_v${v}.nsys-rep 2>&1 | grep -A 30 "CUDA GPU Kernel Summary"
    echo ""
    echo "--- CUDA GPU MemOps Summary (by Size) ---"
    nsys stats --report cuda_gpu_mem_size_sum --force-export=true prof_v${v}.nsys-rep 2>&1 | grep -A 20 "CUDA GPU MemOps"
  } > profile_v${v}.txt

  echo "  Written to profile_v${v}.txt"
done

echo ""
echo "=== Done. Results in profile_v1.txt through profile_v4.txt ==="