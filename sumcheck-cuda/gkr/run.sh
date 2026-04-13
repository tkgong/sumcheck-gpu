#!/bin/bash
set -e

# === EDIT THESE ===
BINARY="./gkr_sumcheck"          # adjust to your actual binary path
NV=20
ITERS=1

# Find the binary
if [ ! -f "$BINARY" ]; then
  echo "Binary not found at $BINARY"
  echo "Looking for it..."
  find . -name "gkr*" -executable -type f 2>/dev/null
  echo "Edit BINARY= in this script to point to the correct path"
  exit 1
fi

# Check what profiling tools are available
echo "=== Checking available tools ==="
which nsys 2>/dev/null && echo "nsys found" || echo "nsys NOT found"
which ncu 2>/dev/null && echo "ncu found" || echo "ncu NOT found"
which nvprof 2>/dev/null && echo "nvprof found" || echo "nvprof NOT found"

# Try to find ncu in common CUDA paths
if ! which ncu &>/dev/null; then
  for p in /usr/local/cuda/bin /opt/nvidia/nsight-compute/ncu /usr/local/NVIDIA-Nsight-Compute*/ncu; do
    if [ -x "$p/ncu" ]; then
      export PATH="$p:$PATH"
      echo "Found ncu at $p"
      break
    fi
  done
fi

echo ""
echo "=== Method 1: nvprof (works on older setups) ==="
if which nvprof &>/dev/null; then
  echo "Running nvprof GPU trace..."
  nvprof --print-gpu-trace --csv $BINARY --prove-bench $NV $ITERS 2> gkr_trace.csv
  echo "Trace saved to gkr_trace.csv"
  echo ""
  echo "Running nvprof summary..."
  nvprof --print-gpu-summary $BINARY --prove-bench $NV $ITERS 2> gkr_summary.txt
  cat gkr_summary.txt
  echo ""
  echo "=== Parsing nvprof trace ==="
  python3 << 'PYEOF'
import csv, sys

# nvprof --print-gpu-trace --csv puts header junk then CSV
lines = open("gkr_trace.csv").readlines()

# Find the CSV header line
header_idx = None
for i, line in enumerate(lines):
    if line.startswith('"Start"') or "Start" in line and "Duration" in line:
        header_idx = i
        break

if header_idx is None:
    print("Could not find CSV header in gkr_trace.csv")
    print("First 10 lines:")
    for l in lines[:10]:
        print(l.rstrip())
    sys.exit(1)

reader = csv.DictReader(lines[header_idx:])
rows = list(reader)

kernel_stats = {}
memcpy_stats = {"HtoD": {"count": 0, "total_us": 0}, "DtoH": {"count": 0, "total_us": 0}}

def parse_duration(s):
    """Parse nvprof duration string to microseconds"""
    s = s.strip()
    if s.endswith("us"):
        return float(s[:-2])
    elif s.endswith("ms"):
        return float(s[:-2]) * 1000
    elif s.endswith("s"):
        return float(s[:-1]) * 1e6
    elif s.endswith("ns"):
        return float(s[:-2]) / 1000
    else:
        return float(s)

for row in rows:
    name = row.get("Name", "").strip().strip('"')
    dur_str = row.get("Duration", "0").strip().strip('"')
    grid = row.get("Grid X", "").strip().strip('"')

    if not name or not dur_str:
        continue

    try:
        dur_us = parse_duration(dur_str)
    except:
        continue

    if "memcpy" in name.lower() or "[CUDA" in name:
        if "HtoD" in name:
            memcpy_stats["HtoD"]["count"] += 1
            memcpy_stats["HtoD"]["total_us"] += dur_us
        elif "DtoH" in name:
            memcpy_stats["DtoH"]["count"] += 1
            memcpy_stats["DtoH"]["total_us"] += dur_us
    elif "memset" not in name.lower():
        if name not in kernel_stats:
            kernel_stats[name] = {"count": 0, "total_us": 0, "max_grid": 0}
        kernel_stats[name]["count"] += 1
        kernel_stats[name]["total_us"] += dur_us
        try:
            kernel_stats[name]["max_grid"] = max(kernel_stats[name]["max_grid"], int(grid))
        except:
            pass

print(f"\n{'Kernel':<45} {'Count':>6} {'Total ms':>10} {'Avg us':>10} {'Max Grid':>10}")
print("-" * 85)

total_kernel_us = 0
total_launches = 0
for name in sorted(kernel_stats.keys(), key=lambda k: -kernel_stats[k]["total_us"]):
    info = kernel_stats[name]
    total_kernel_us += info["total_us"]
    total_launches += info["count"]
    avg = info["total_us"] / info["count"] if info["count"] else 0
    print(f"{name[:44]:<45} {info['count']:>6} {info['total_us']/1000:>10.3f} {avg:>10.1f} {info['max_grid']:>10}")

print(f"\nTotal kernel time:  {total_kernel_us/1000:.3f} ms")
print(f"Total launches:     {total_launches}")

print(f"\nMemcpy HtoD: {memcpy_stats['HtoD']['count']} calls, {memcpy_stats['HtoD']['total_us']/1000:.3f} ms")
print(f"Memcpy DtoH: {memcpy_stats['DtoH']['count']} calls, {memcpy_stats['DtoH']['total_us']/1000:.3f} ms")

# Estimate idle time
print(f"\nNote: gap/idle time requires timeline analysis.")
print(f"Run 'nvprof --print-gpu-trace' and look at Start times to compute gaps.")
PYEOF

elif which nsys &>/dev/null; then
  echo "=== Method 2: nsys ==="
  nsys profile --stats=true --output=gkr_timeline --force-overwrite=true \
    $BINARY --prove-bench $NV $ITERS

  echo ""
  echo "Exporting to sqlite..."
  nsys export --type=sqlite --output=gkr_timeline.sqlite gkr_timeline.nsys-rep 2>/dev/null || true
  nsys stats --report cuda_gpu_kern_sum gkr_timeline.nsys-rep
  nsys stats --report cuda_gpu_mem_size_sum gkr_timeline.nsys-rep

else
  echo "No profiling tools found."
  echo "Install CUDA toolkit or run:"
  echo "  sudo apt install nvidia-cuda-toolkit"
  echo ""
  echo "Or just add CUDA events manually. Here's a minimal instrumented version:"
  echo "Add this around prove_full_gkr_cuda and print per-phase timing."
fi