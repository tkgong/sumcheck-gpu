// sumcheck_v4.cu — three independent optimizations over the baseline:
//
//  [v2 — D2H elimination]
//    build_hg / build_f1gu now scatter-add entirely on the GPU (CUB radix-sort +
//    ReduceByKey).  The old host-reduce path copied ~80 MB D2H and ~64 MB H2D per
//    prove call.  The new dataflow is:
//      H2D  :  f1, f2, f3, g  (one time, ~107 MB)
//      D2H  :  40 × fp3 round messages (~3.8 KB)  +  1 × f2_u (32 B)
//
//  [v3 — round malloc elimination]
//    The baseline called cudaMalloc ~394 times per prove (43 ms at 83% of total).
//    All round working buffers are now pre-allocated once before the round loops and
//    reused via ping-pong.  Per-round allocation count drops to 0.
//
//  [v4 — CUB scratch malloc elimination]
//    v3 still had ~19 mallocs inside build_hg / build_f1gu (7 per CUB call × 2 calls
//    + caller's d_keys/d_vals × 2 + d_u = 19).  BuildDenseWS holds all 10 buffers
//    pre-allocated once; both build calls share the same workspace.
//
//  malloc budget (nv = 20):
//    static data   :  5   (d_f1, d_f2, d_f3, d_g, d_f1_g)
//    ping-pong     :  4   (d_a[2], d_b[2])
//    eval scratch  :  3   (d_eval[3])
//    reduce ws     :  2   (d_ws[2])
//    BuildDenseWS  : 10   (d_keys, d_vals, d_keys_s, d_vals_s, d_sort_tmp,
//                          d_ukeys, d_uvals, d_nruns, d_reduce_tmp, d_u)
//    per round     :  0
//    per build     :  0
//    total         : ~24  vs ~394 baseline

#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_reduce.cuh>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_set>
#include <vector>

#define HD __host__ __device__ __forceinline__

struct fp {
  uint64_t limb[4];
};

struct SparseEntry {
  uint64_t index;
  fp value;
};

struct Instance {
  int nv = 0;
  std::vector<SparseEntry> f1;
  std::vector<fp> f2;
  std::vector<fp> f3;
  std::vector<fp> g;
  fp rust_claimed_sum;
  fp rust_direct_sum;
};

struct TimingBreakdown {
  float h2d_ms = 0.0f;
  float kernel_ms = 0.0f;
  float reduction_ms = 0.0f;
  float d2h_ms = 0.0f;
};

struct fp3 {
  fp v0;
  fp v1;
  fp v2;
};

struct GkrProofLike {
  std::vector<fp3> phase1_msgs;
  std::vector<fp3> phase2_msgs;
  fp claimed_sum;
};

void init_bls();
std::string dec(const fp& v);

HD fp fp_zero()
{
  fp out = {{0ULL, 0ULL, 0ULL, 0ULL}};
  return out;
}

HD fp fp_one()
{
  fp out = {{1ULL, 0ULL, 0ULL, 0ULL}};
  return out;
}

HD fp fp_mont_one()
{
  fp out = {{
    0x00000001fffffffeULL,
    0x5884b7fa00034802ULL,
    0x998c4fefecbc4ff5ULL,
    0x1824b159acc5056fULL,
  }};
  return out;
}

HD fp fp_modulus()
{
  fp out = {{
    0xffffffff00000001ULL,
    0x53bda402fffe5bfeULL,
    0x3339d80809a1d805ULL,
    0x73eda753299d7d48ULL,
  }};
  return out;
}

HD fp fp_r2()
{
  fp out = {{
    0xc999e990f3f29c6dULL,
    0x2b6cedcb87925c23ULL,
    0x05d314967254398fULL,
    0x0748d9d99f59ff11ULL,
  }};
  return out;
}

HD bool fp_is_zero(const fp& a)
{
  return (a.limb[0] | a.limb[1] | a.limb[2] | a.limb[3]) == 0ULL;
}

HD int fp_cmp(const fp& a, const fp& b)
{
  for (int i = 3; i >= 0; --i) {
    if (a.limb[i] < b.limb[i]) return -1;
    if (a.limb[i] > b.limb[i]) return 1;
  }
  return 0;
}

HD bool fp_equal(const fp& a, const fp& b)
{
  return fp_cmp(a, b) == 0;
}

HD uint64_t add_carry_u64(uint64_t a, uint64_t b, uint64_t carry_in, uint64_t* out)
{
  const uint64_t sum = a + b;
  const uint64_t carry0 = (sum < a) ? 1ULL : 0ULL;
  const uint64_t sum2 = sum + carry_in;
  const uint64_t carry1 = (sum2 < sum) ? 1ULL : 0ULL;
  *out = sum2;
  return carry0 | carry1;
}

HD uint64_t sub_borrow_u64(uint64_t a, uint64_t b, uint64_t borrow_in, uint64_t* out)
{
  const uint64_t tmp = a - b;
  const uint64_t borrow0 = (a < b) ? 1ULL : 0ULL;
  const uint64_t res = tmp - borrow_in;
  const uint64_t borrow1 = (tmp < borrow_in) ? 1ULL : 0ULL;
  *out = res;
  return borrow0 | borrow1;
}

HD fp fp_add_raw(const fp& a, const fp& b, uint64_t* carry_out)
{
  fp out;
  uint64_t carry = 0ULL;
  carry = add_carry_u64(a.limb[0], b.limb[0], carry, &out.limb[0]);
  carry = add_carry_u64(a.limb[1], b.limb[1], carry, &out.limb[1]);
  carry = add_carry_u64(a.limb[2], b.limb[2], carry, &out.limb[2]);
  carry = add_carry_u64(a.limb[3], b.limb[3], carry, &out.limb[3]);
  *carry_out = carry;
  return out;
}

HD fp fp_sub_raw(const fp& a, const fp& b, uint64_t* borrow_out)
{
  fp out;
  uint64_t borrow = 0ULL;
  borrow = sub_borrow_u64(a.limb[0], b.limb[0], borrow, &out.limb[0]);
  borrow = sub_borrow_u64(a.limb[1], b.limb[1], borrow, &out.limb[1]);
  borrow = sub_borrow_u64(a.limb[2], b.limb[2], borrow, &out.limb[2]);
  borrow = sub_borrow_u64(a.limb[3], b.limb[3], borrow, &out.limb[3]);
  *borrow_out = borrow;
  return out;
}

HD fp fp_add(const fp& a, const fp& b)
{
  const fp mod = fp_modulus();
  uint64_t carry = 0ULL;
  fp sum = fp_add_raw(a, b, &carry);
  if (carry || fp_cmp(sum, mod) >= 0) {
    uint64_t borrow_unused = 0ULL;
    sum = fp_sub_raw(sum, mod, &borrow_unused);
  }
  return sum;
}

HD fp fp_sub(const fp& a, const fp& b)
{
  const fp mod = fp_modulus();
  uint64_t borrow = 0ULL;
  fp diff = fp_sub_raw(a, b, &borrow);
  if (borrow) {
    uint64_t carry_unused = 0ULL;
    diff = fp_add_raw(diff, mod, &carry_unused);
  }
  return diff;
}

HD fp fp_mont_mul_raw(const fp& a, const fp& b)
{
  const fp mod = fp_modulus();
  const uint64_t mont_inv = 0xfffffffeffffffffULL;
  uint64_t t[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};

  for (int i = 0; i < 4; ++i) {
    unsigned __int128 carry = 0;
    for (int j = 0; j < 4; ++j) {
      const unsigned __int128 prod =
        (unsigned __int128)a.limb[j] * b.limb[i] + t[j] + carry;
      t[j] = (uint64_t)prod;
      carry = prod >> 64;
    }
    t[4] = (uint64_t)carry;

    const uint64_t m = t[0] * mont_inv;
    carry = 0;
    for (int j = 0; j < 4; ++j) {
      const unsigned __int128 red =
        (unsigned __int128)m * mod.limb[j] + t[j] + carry;
      if (j > 0) {
        t[j - 1] = (uint64_t)red;
      }
      carry = red >> 64;
    }
    const unsigned __int128 top = (unsigned __int128)t[4] + carry;
    t[3] = (uint64_t)top;
    t[4] = (uint64_t)(top >> 64);
  }

  fp out = {{t[0], t[1], t[2], t[3]}};
  if (t[4] != 0ULL || fp_cmp(out, mod) >= 0) {
    uint64_t borrow_unused = 0ULL;
    out = fp_sub_raw(out, mod, &borrow_unused);
  }
  return out;
}

HD fp fp_to_mont(const fp& a)
{
  return fp_mont_mul_raw(a, fp_r2());
}

HD fp fp_from_mont(const fp& a)
{
  return fp_mont_mul_raw(a, fp_one());
}

HD fp fp_mul(const fp& a, const fp& b)
{
  const fp a_mont = fp_to_mont(a);
  const fp b_mont = fp_to_mont(b);
  const fp prod_mont = fp_mont_mul_raw(a_mont, b_mont);
  return fp_from_mont(prod_mont);
}

HD fp fp_mul_mont(const fp& a, const fp& b)
{
  return fp_mont_mul_raw(a, b);
}

HD fp fp_from_u64(uint64_t x)
{
  fp out = {{x, 0ULL, 0ULL, 0ULL}};
  const fp mod = fp_modulus();
  if (fp_cmp(out, mod) >= 0) {
    uint64_t borrow_unused = 0ULL;
    out = fp_sub_raw(out, mod, &borrow_unused);
  }
  return out;
}

HD fp limbs_to_fp(uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3)
{
  fp out = {{l0, l1, l2, l3}};
  return out;
}

HD fp lagrange_weight_mont(uint32_t bits, const fp* point, int nv)
{
  const fp one_mont = fp_mont_one();
  fp acc = one_mont;
  for (int i = 0; i < nv; ++i) {
    const fp term = ((bits >> i) & 1U) ? point[i] : fp_sub(one_mont, point[i]);
    acc = fp_mul_mont(acc, term);
  }
  return acc;
}

__global__ void compute_claimed_sum_terms(
  const SparseEntry* f1,
  size_t f1_count,
  const fp* f2,
  const fp* f3,
  const fp* g,
  int nv,
  uint64_t mask,
  fp* partials)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= f1_count) return;

  const SparseEntry entry = f1[idx];
  const uint64_t g_bits = entry.index & mask;
  const uint64_t x_bits = (entry.index >> nv) & mask;
  const uint64_t y_bits = (entry.index >> (2 * nv)) & mask;

  const fp f1_at_g = fp_mul_mont(entry.value, lagrange_weight_mont((uint32_t)g_bits, g, nv));
  const fp temp = fp_mul_mont(f2[x_bits], f3[y_bits]);
  partials[idx] = fp_mul_mont(f1_at_g, temp);
}

__global__ void reduce_fp_sums(const fp* input, size_t count, fp* output)
{
  extern __shared__ fp shmem[];
  const unsigned int tid = threadIdx.x;
  const size_t start = 2ULL * blockIdx.x * blockDim.x + tid;

  fp sum = fp_zero();
  if (start < count) {
    sum = input[start];
  }
  if (start + blockDim.x < count) {
    sum = fp_add(sum, input[start + blockDim.x]);
  }
  shmem[tid] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shmem[tid] = fp_add(shmem[tid], shmem[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[blockIdx.x] = shmem[0];
  }
}

struct fp_add_functor {
  HD fp operator()(const fp& a, const fp& b) const { return fp_add(a, b); }
};

struct fp3_add_functor {
  HD fp3 operator()(const fp3& a, const fp3& b) const
  {
    fp3 out;
    out.v0 = fp_add(a.v0, b.v0);
    out.v1 = fp_add(a.v1, b.v1);
    out.v2 = fp_add(a.v2, b.v2);
    return out;
  }
};

__global__ void fix_g_kernel(
  const SparseEntry* f1, size_t count, const fp* g, int nv, uint64_t mask, SparseEntry* f1_g)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;

  const SparseEntry entry = f1[idx];
  const uint64_t g_bits = entry.index & mask;
  const uint64_t xy_bits = entry.index >> nv;

  f1_g[idx].index = xy_bits;
  f1_g[idx].value = fp_mul_mont(entry.value, lagrange_weight_mont((uint32_t)g_bits, g, nv));
}

__global__ void build_hg_terms_kernel(
  const SparseEntry* f1_g, size_t count, const fp* f3, int nv, uint64_t mask, uint64_t* keys, fp* vals)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;

  const SparseEntry entry = f1_g[idx];
  const uint64_t x_bits = entry.index & mask;
  const uint64_t y_bits = entry.index >> nv;

  keys[idx] = x_bits;
  vals[idx] = fp_mul_mont(entry.value, f3[y_bits]);
}

__global__ void build_f1gu_terms_kernel(
  const SparseEntry* f1_g, size_t count, const fp* u, int nv, uint64_t mask, uint64_t* keys, fp* vals)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;

  const SparseEntry entry = f1_g[idx];
  const uint64_t x_bits = entry.index & mask;
  const uint64_t y_bits = entry.index >> nv;

  keys[idx] = y_bits;
  vals[idx] = fp_mul_mont(entry.value, lagrange_weight_mont((uint32_t)x_bits, u, nv));
}

__global__ void scatter_sparse_to_dense_kernel(
  const uint64_t* keys, const fp* vals, size_t count, fp* dense)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dense[keys[idx]] = vals[idx];
}

__global__ void scale_dense_kernel(fp* out, const fp* in, fp scalar, size_t count)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = fp_mul_mont(in[idx], scalar);
}

__global__ void round_eval_terms_kernel(
  const fp* a, const fp* b, size_t pair_count, fp* eval0, fp* eval1, fp* eval2)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pair_count) return;

  const fp a0 = a[2 * idx];
  const fp a1 = a[2 * idx + 1];
  const fp b0 = b[2 * idx];
  const fp b1 = b[2 * idx + 1];

  const fp da = fp_sub(a1, a0);
  const fp db = fp_sub(b1, b0);
  const fp two_mont = fp_add(fp_mont_one(), fp_mont_one());

  eval0[idx] = fp_mul_mont(a0, b0);
  eval1[idx] = fp_mul_mont(a1, b1);
  eval2[idx] = fp_mul_mont(fp_add(a0, fp_mul_mont(da, two_mont)), fp_add(b0, fp_mul_mont(db, two_mont)));
}

__global__ void fix_round_kernel(const fp* in, fp* out, fp r_mont, size_t pair_count)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= pair_count) return;
  const fp one_minus_r = fp_sub(fp_mont_one(), r_mont);
  out[idx] = fp_add(fp_mul_mont(in[2 * idx], one_minus_r), fp_mul_mont(in[2 * idx + 1], r_mont));
}

static fp compute_claimed_sum_host(const Instance& inst)
{
  const uint64_t mask = (1ULL << inst.nv) - 1ULL;
  fp acc = fp_zero();

  for (const SparseEntry& entry : inst.f1) {
    const uint64_t g_bits = entry.index & mask;
    const uint64_t x_bits = (entry.index >> inst.nv) & mask;
    const uint64_t y_bits = (entry.index >> (2 * inst.nv)) & mask;

    const fp f1_at_g =
      fp_mul_mont(entry.value, lagrange_weight_mont((uint32_t)g_bits, inst.g.data(), inst.nv));
    const fp temp = fp_mul_mont(inst.f2[x_bits], inst.f3[y_bits]);
    acc = fp_add(acc, fp_mul_mont(f1_at_g, temp));
  }

  return acc;
}

static void check_cuda(cudaError_t err, const char* what)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

static void convert_instance_to_montgomery(Instance* inst)
{
  for (SparseEntry& entry : inst->f1) {
    entry.value = fp_to_mont(entry.value);
  }
  for (fp& v : inst->f2) {
    v = fp_to_mont(v);
  }
  for (fp& v : inst->f3) {
    v = fp_to_mont(v);
  }
  for (fp& v : inst->g) {
    v = fp_to_mont(v);
  }
}

static fp random_fp(std::mt19937_64* rng)
{
  fp out = {{(*rng)(), (*rng)(), (*rng)(), (*rng)() & 0x7fffffffffffffffULL}};
  const fp mod = fp_modulus();
  if (fp_cmp(out, mod) >= 0) {
    uint64_t borrow_unused = 0ULL;
    out = fp_sub_raw(out, mod, &borrow_unused);
  }
  return out;
}

static Instance generate_benchmark_instance(int nv, uint64_t seed)
{
  if (nv <= 0 || nv > 26) {
    throw std::runtime_error("benchmark nv must be in [1, 21]");
  }

  std::mt19937_64 rng(seed);
  Instance inst;
  inst.nv = nv;

  const size_t dense_count = size_t(1) << nv;
  const size_t sparse_count = size_t(1) << nv;

  inst.f1.reserve(sparse_count);
  inst.f2.reserve(dense_count);
  inst.f3.reserve(dense_count);
  inst.g.reserve(nv);

  std::unordered_set<uint64_t> seen;
  seen.reserve(sparse_count * 2);
  while (inst.f1.size() < sparse_count) {
    const uint64_t idx0 = rng() & ((uint64_t(1) << nv) - 1ULL);
    const uint64_t idx1 = rng() & ((uint64_t(1) << nv) - 1ULL);
    const uint64_t idx2 = rng() & ((uint64_t(1) << nv) - 1ULL);
    const uint64_t index = idx0 | (idx1 << nv) | (idx2 << (2 * nv));
    if (seen.insert(index).second) {
      inst.f1.push_back({index, random_fp(&rng)});
    }
  }

  for (size_t i = 0; i < dense_count; ++i) {
    inst.f2.push_back(random_fp(&rng));
    inst.f3.push_back(random_fp(&rng));
  }
  for (int i = 0; i < nv; ++i) {
    inst.g.push_back(random_fp(&rng));
  }

  inst.rust_claimed_sum = fp_zero();
  inst.rust_direct_sum = fp_zero();
  return inst;
}

// ---------------------------------------------------------------------------
// run_cuda_claimed_sum — unchanged from v1 (used by --bench mode only)
// ---------------------------------------------------------------------------
static fp run_cuda_claimed_sum(const Instance& inst, TimingBreakdown* timing)
{
  const uint64_t mask = (1ULL << inst.nv) - 1ULL;
  SparseEntry* d_f1 = nullptr;
  fp* d_f2 = nullptr;
  fp* d_f3 = nullptr;
  fp* d_g = nullptr;
  fp* d_partials = nullptr;
  fp* d_reduce_in = nullptr;
  fp* d_reduce_out = nullptr;

  const size_t f1_bytes = inst.f1.size() * sizeof(SparseEntry);
  const size_t f2_bytes = inst.f2.size() * sizeof(fp);
  const size_t f3_bytes = inst.f3.size() * sizeof(fp);
  const size_t g_bytes = inst.g.size() * sizeof(fp);
  const size_t partial_bytes = inst.f1.size() * sizeof(fp);

  cudaEvent_t ev_h2d_start, ev_h2d_stop, ev_kernel_start, ev_kernel_stop, ev_reduce_start, ev_reduce_stop,
    ev_d2h_start, ev_d2h_stop;
  check_cuda(cudaEventCreate(&ev_h2d_start), "cudaEventCreate(h2d_start)");
  check_cuda(cudaEventCreate(&ev_h2d_stop), "cudaEventCreate(h2d_stop)");
  check_cuda(cudaEventCreate(&ev_kernel_start), "cudaEventCreate(kernel_start)");
  check_cuda(cudaEventCreate(&ev_kernel_stop), "cudaEventCreate(kernel_stop)");
  check_cuda(cudaEventCreate(&ev_reduce_start), "cudaEventCreate(reduce_start)");
  check_cuda(cudaEventCreate(&ev_reduce_stop), "cudaEventCreate(reduce_stop)");
  check_cuda(cudaEventCreate(&ev_d2h_start), "cudaEventCreate(d2h_start)");
  check_cuda(cudaEventCreate(&ev_d2h_stop), "cudaEventCreate(d2h_stop)");

  check_cuda(cudaMalloc(&d_f1, f1_bytes), "cudaMalloc(f1)");
  check_cuda(cudaMalloc(&d_f2, f2_bytes), "cudaMalloc(f2)");
  check_cuda(cudaMalloc(&d_f3, f3_bytes), "cudaMalloc(f3)");
  check_cuda(cudaMalloc(&d_g, g_bytes), "cudaMalloc(g)");
  check_cuda(cudaMalloc(&d_partials, partial_bytes), "cudaMalloc(partials)");

  check_cuda(cudaEventRecord(ev_h2d_start), "cudaEventRecord(h2d_start)");
  check_cuda(cudaMemcpy(d_f1, inst.f1.data(), f1_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f1)");
  check_cuda(cudaMemcpy(d_f2, inst.f2.data(), f2_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f2)");
  check_cuda(cudaMemcpy(d_f3, inst.f3.data(), f3_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f3)");
  check_cuda(cudaMemcpy(d_g, inst.g.data(), g_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(g)");
  check_cuda(cudaEventRecord(ev_h2d_stop), "cudaEventRecord(h2d_stop)");
  check_cuda(cudaEventSynchronize(ev_h2d_stop), "cudaEventSynchronize(h2d_stop)");
  check_cuda(cudaEventElapsedTime(&timing->h2d_ms, ev_h2d_start, ev_h2d_stop), "cudaEventElapsedTime(h2d)");

  const int threads = 256;
  const int blocks = static_cast<int>((inst.f1.size() + threads - 1) / threads);
  check_cuda(cudaEventRecord(ev_kernel_start), "cudaEventRecord(kernel_start)");
  compute_claimed_sum_terms<<<blocks, threads>>>(
    d_f1, inst.f1.size(), d_f2, d_f3, d_g, inst.nv, mask, d_partials);
  check_cuda(cudaGetLastError(), "kernel launch");
  check_cuda(cudaEventRecord(ev_kernel_stop), "cudaEventRecord(kernel_stop)");
  check_cuda(cudaEventSynchronize(ev_kernel_stop), "cudaEventSynchronize(kernel_stop)");
  check_cuda(cudaEventElapsedTime(&timing->kernel_ms, ev_kernel_start, ev_kernel_stop), "cudaEventElapsedTime(kernel)");

  size_t reduce_count = inst.f1.size();
  d_reduce_in = d_partials;
  check_cuda(cudaEventRecord(ev_reduce_start), "cudaEventRecord(reduce_start)");
  while (reduce_count > 1) {
    const int reduce_blocks = static_cast<int>((reduce_count + (2 * threads) - 1) / (2 * threads));
    check_cuda(cudaMalloc(&d_reduce_out, reduce_blocks * sizeof(fp)), "cudaMalloc(reduce_out)");
    reduce_fp_sums<<<reduce_blocks, threads, threads * sizeof(fp)>>>(d_reduce_in, reduce_count, d_reduce_out);
    check_cuda(cudaGetLastError(), "reduce kernel launch");
    if (d_reduce_in != d_partials) {
      check_cuda(cudaFree(d_reduce_in), "cudaFree(reduce_in)");
    }
    d_reduce_in = d_reduce_out;
    d_reduce_out = nullptr;
    reduce_count = reduce_blocks;
  }
  check_cuda(cudaEventRecord(ev_reduce_stop), "cudaEventRecord(reduce_stop)");
  check_cuda(cudaEventSynchronize(ev_reduce_stop), "cudaEventSynchronize(reduce_stop)");
  check_cuda(cudaEventElapsedTime(&timing->reduction_ms, ev_reduce_start, ev_reduce_stop), "cudaEventElapsedTime(reduce)");

  fp claimed_gpu;
  check_cuda(cudaEventRecord(ev_d2h_start), "cudaEventRecord(d2h_start)");
  check_cuda(cudaMemcpy(&claimed_gpu, d_reduce_in, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(claimed_gpu)");
  check_cuda(cudaEventRecord(ev_d2h_stop), "cudaEventRecord(d2h_stop)");
  check_cuda(cudaEventSynchronize(ev_d2h_stop), "cudaEventSynchronize(d2h_stop)");
  check_cuda(cudaEventElapsedTime(&timing->d2h_ms, ev_d2h_start, ev_d2h_stop), "cudaEventElapsedTime(d2h)");

  check_cuda(cudaFree(d_f1), "cudaFree(f1)");
  check_cuda(cudaFree(d_f2), "cudaFree(f2)");
  check_cuda(cudaFree(d_f3), "cudaFree(f3)");
  check_cuda(cudaFree(d_g), "cudaFree(g)");
  if (d_reduce_in != d_partials) {
    check_cuda(cudaFree(d_partials), "cudaFree(partials)");
  }
  check_cuda(cudaFree(d_reduce_in), "cudaFree(reduce_in_final)");

  check_cuda(cudaEventDestroy(ev_h2d_start), "cudaEventDestroy(h2d_start)");
  check_cuda(cudaEventDestroy(ev_h2d_stop), "cudaEventDestroy(h2d_stop)");
  check_cuda(cudaEventDestroy(ev_kernel_start), "cudaEventDestroy(kernel_start)");
  check_cuda(cudaEventDestroy(ev_kernel_stop), "cudaEventDestroy(kernel_stop)");
  check_cuda(cudaEventDestroy(ev_reduce_start), "cudaEventDestroy(reduce_start)");
  check_cuda(cudaEventDestroy(ev_reduce_stop), "cudaEventDestroy(reduce_stop)");
  check_cuda(cudaEventDestroy(ev_d2h_start), "cudaEventDestroy(d2h_start)");
  check_cuda(cudaEventDestroy(ev_d2h_stop), "cudaEventDestroy(d2h_stop)");

  return claimed_gpu;
}

// ---------------------------------------------------------------------------
// v4 prover internals
// ---------------------------------------------------------------------------

// All buffers needed for one build_dense_from_terms call — allocated once,
// reused for both the h_g and f1_gu builds.
struct BuildDenseWS {
  uint64_t* d_keys;        // input keys  (count × uint64_t, written by terms kernel)
  fp*       d_vals;        // input vals  (count × fp,       written by terms kernel)
  uint64_t* d_keys_s;      // sorted keys output  (count × uint64_t)
  fp*       d_vals_s;      // sorted vals output  (count × fp)
  void*     d_sort_tmp;    // CUB SortPairs scratch
  size_t    sort_tmp_sz;
  uint64_t* d_ukeys;       // unique keys after ReduceByKey  (count × uint64_t)
  fp*       d_uvals;       // aggregated vals after ReduceByKey  (count × fp)
  int*      d_nruns;       // run count output (1 × int)
  void*     d_reduce_tmp;  // CUB ReduceByKey scratch
  size_t    reduce_tmp_sz;
  fp*       d_u;           // u_mont point for f1gu  (nv × fp)
};

// Allocate all buffers once.  Queries CUB scratch sizes via null-calls so the
// actual alloc matches exactly what CUB will use — no over-allocation.
static BuildDenseWS alloc_build_dense_ws(size_t count, int nv)
{
  BuildDenseWS ws = {};
  const int n = static_cast<int>(count);

  // Input key/val buffers (written by build_*_terms_kernel before each call)
  check_cuda(cudaMalloc(&ws.d_keys, count * sizeof(uint64_t)), "cudaMalloc(ws.d_keys)");
  check_cuda(cudaMalloc(&ws.d_vals, count * sizeof(fp)),       "cudaMalloc(ws.d_vals)");

  // Sorted output buffers
  check_cuda(cudaMalloc(&ws.d_keys_s, count * sizeof(uint64_t)), "cudaMalloc(ws.d_keys_s)");
  check_cuda(cudaMalloc(&ws.d_vals_s, count * sizeof(fp)),       "cudaMalloc(ws.d_vals_s)");

  // CUB SortPairs scratch — null-call to query required size, then allocate once
  ws.sort_tmp_sz = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, ws.sort_tmp_sz,
    ws.d_keys, ws.d_keys_s, ws.d_vals, ws.d_vals_s, n);
  check_cuda(cudaMalloc(&ws.d_sort_tmp, ws.sort_tmp_sz), "cudaMalloc(ws.d_sort_tmp)");

  // ReduceByKey output buffers
  check_cuda(cudaMalloc(&ws.d_ukeys, count * sizeof(uint64_t)), "cudaMalloc(ws.d_ukeys)");
  check_cuda(cudaMalloc(&ws.d_uvals, count * sizeof(fp)),       "cudaMalloc(ws.d_uvals)");
  check_cuda(cudaMalloc(&ws.d_nruns, sizeof(int)),              "cudaMalloc(ws.d_nruns)");

  // CUB ReduceByKey scratch — null-call to query required size, then allocate once
  ws.reduce_tmp_sz = 0;
  cub::DeviceReduce::ReduceByKey(nullptr, ws.reduce_tmp_sz,
    ws.d_keys_s, ws.d_ukeys, ws.d_vals_s, ws.d_uvals, ws.d_nruns, fp_add_functor(), n);
  check_cuda(cudaMalloc(&ws.d_reduce_tmp, ws.reduce_tmp_sz), "cudaMalloc(ws.d_reduce_tmp)");

  // u_mont point buffer for build_f1gu
  check_cuda(cudaMalloc(&ws.d_u, static_cast<size_t>(nv) * sizeof(fp)), "cudaMalloc(ws.d_u)");

  return ws;
}

static void free_build_dense_ws(BuildDenseWS& ws)
{
  check_cuda(cudaFree(ws.d_keys),       "cudaFree(ws.d_keys)");
  check_cuda(cudaFree(ws.d_vals),       "cudaFree(ws.d_vals)");
  check_cuda(cudaFree(ws.d_keys_s),     "cudaFree(ws.d_keys_s)");
  check_cuda(cudaFree(ws.d_vals_s),     "cudaFree(ws.d_vals_s)");
  check_cuda(cudaFree(ws.d_sort_tmp),   "cudaFree(ws.d_sort_tmp)");
  check_cuda(cudaFree(ws.d_ukeys),      "cudaFree(ws.d_ukeys)");
  check_cuda(cudaFree(ws.d_uvals),      "cudaFree(ws.d_uvals)");
  check_cuda(cudaFree(ws.d_nruns),      "cudaFree(ws.d_nruns)");
  check_cuda(cudaFree(ws.d_reduce_tmp), "cudaFree(ws.d_reduce_tmp)");
  check_cuda(cudaFree(ws.d_u),          "cudaFree(ws.d_u)");
}

// GPU scatter-add using pre-allocated workspace — zero internal malloc.
// Caller must have already filled ws.d_keys and ws.d_vals with count entries.
static void build_dense_from_terms_into_gpu(
  size_t count, size_t dense_count, fp* d_out, BuildDenseWS& ws)
{
  const int n = static_cast<int>(count);

  // 1. Radix-sort (key, val) pairs by key.
  cub::DeviceRadixSort::SortPairs(ws.d_sort_tmp, ws.sort_tmp_sz,
    ws.d_keys, ws.d_keys_s, ws.d_vals, ws.d_vals_s, n);
  check_cuda(cudaDeviceSynchronize(), "SortPairs sync");

  // 2. Reduce consecutive equal keys using fp_add_functor.
  cub::DeviceReduce::ReduceByKey(ws.d_reduce_tmp, ws.reduce_tmp_sz,
    ws.d_keys_s, ws.d_ukeys, ws.d_vals_s, ws.d_uvals, ws.d_nruns, fp_add_functor(), n);
  check_cuda(cudaDeviceSynchronize(), "ReduceByKey sync");

  // 3. Retrieve unique-key count (4-byte D2H, negligible).
  int num_runs = 0;
  check_cuda(cudaMemcpy(&num_runs, ws.d_nruns, sizeof(int), cudaMemcpyDeviceToHost), "cudaMemcpy(num_runs)");

  // 4. Zero-init d_out and scatter unique results (no write conflicts after reduce).
  check_cuda(cudaMemset(d_out, 0, dense_count * sizeof(fp)), "cudaMemset(d_out)");
  if (num_runs > 0) {
    const int threads = 256;
    const int blk = (num_runs + threads - 1) / threads;
    scatter_sparse_to_dense_kernel<<<blk, threads>>>(
      ws.d_ukeys, ws.d_uvals, static_cast<size_t>(num_runs), d_out);
    check_cuda(cudaGetLastError(), "scatter_sparse_to_dense_kernel");
    check_cuda(cudaDeviceSynchronize(), "scatter_sparse_to_dense_kernel sync");
  }
}

// Build the H(g)*f3 dense polynomial into a caller-provided output buffer.
// Writes key/val pairs directly into ws.d_keys / ws.d_vals — no malloc.
static void build_hg_dense_into(
  const SparseEntry* d_f1_g, size_t count, const fp* d_f3, int nv, fp* d_out, BuildDenseWS& ws)
{
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  const uint64_t mask = (1ULL << nv) - 1ULL;
  build_hg_terms_kernel<<<blocks, threads>>>(d_f1_g, count, d_f3, nv, mask, ws.d_keys, ws.d_vals);
  check_cuda(cudaGetLastError(), "build_hg_terms_kernel");
  check_cuda(cudaDeviceSynchronize(), "build_hg_terms_kernel sync");
  build_dense_from_terms_into_gpu(count, size_t(1) << nv, d_out, ws);
}

// Build the F1(g,u) dense polynomial into a caller-provided output buffer.
// Uploads u_mont into ws.d_u (tiny H2D), writes key/val pairs into ws — no malloc.
static void build_f1gu_dense_into(
  const SparseEntry* d_f1_g, size_t count, const std::vector<fp>& u_mont, int nv, fp* d_out, BuildDenseWS& ws)
{
  check_cuda(cudaMemcpy(ws.d_u, u_mont.data(), u_mont.size() * sizeof(fp), cudaMemcpyHostToDevice),
             "cudaMemcpy(ws.d_u)");
  const int threads = 256;
  const int blocks = static_cast<int>((count + threads - 1) / threads);
  const uint64_t mask = (1ULL << nv) - 1ULL;
  build_f1gu_terms_kernel<<<blocks, threads>>>(d_f1_g, count, ws.d_u, nv, mask, ws.d_keys, ws.d_vals);
  check_cuda(cudaGetLastError(), "build_f1gu_terms_kernel");
  check_cuda(cudaDeviceSynchronize(), "build_f1gu_terms_kernel sync");
  build_dense_from_terms_into_gpu(count, size_t(1) << nv, d_out, ws);
}

// Tree-reduce d_input[0..count) to a single fp, using two pre-allocated scratch
// buffers (d_ws[0], d_ws[1]) instead of malloc/free at every reduction level.
// d_ws[i] must hold at least ceil(count / 512) fps.
static fp device_reduce_fp_array_v2(
  const fp* d_input, size_t count, fp* d_ws0, fp* d_ws1)
{
  if (count == 0) return fp_zero();
  if (count == 1) {
    fp out;
    check_cuda(cudaMemcpy(&out, d_input, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce1)");
    return out;
  }

  const int threads = 256;
  const fp* cur_in  = d_input;
  size_t    cur_cnt = count;
  fp* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;

  while (cur_cnt > 1) {
    const int blk = static_cast<int>((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp_sums<<<blk, threads, threads * sizeof(fp)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp_sums(v2)");
    check_cuda(cudaDeviceSynchronize(), "reduce_fp_sums(v2) sync");
    cur_in  = ws[ws_idx];
    cur_cnt = static_cast<size_t>(blk);
    ws_idx ^= 1;
  }

  fp out;
  check_cuda(cudaMemcpy(&out, cur_in, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_final)");
  return out;
}

// Execute one sumcheck round with zero internal malloc/free.
static fp3 run_sumcheck_round_v2(
  const fp* d_a, const fp* d_b, size_t pair_count, fp r_mont,
  fp* d_eval0, fp* d_eval1, fp* d_eval2,
  fp* d_ws0, fp* d_ws1,
  fp* d_next_a, fp* d_next_b)
{
  const int threads = 256;
  const int blocks  = static_cast<int>((pair_count + threads - 1) / threads);

  if (pair_count > 0) {
    round_eval_terms_kernel<<<blocks, threads>>>(d_a, d_b, pair_count, d_eval0, d_eval1, d_eval2);
    check_cuda(cudaGetLastError(), "round_eval_terms_kernel");
    check_cuda(cudaDeviceSynchronize(), "round_eval_terms_kernel sync");
  }

  fp3 msg;
  msg.v0 = device_reduce_fp_array_v2(d_eval0, pair_count, d_ws0, d_ws1);
  msg.v1 = device_reduce_fp_array_v2(d_eval1, pair_count, d_ws0, d_ws1);
  msg.v2 = device_reduce_fp_array_v2(d_eval2, pair_count, d_ws0, d_ws1);

  if (pair_count > 0) {
    fix_round_kernel<<<blocks, threads>>>(d_a, d_next_a, r_mont, pair_count);
    check_cuda(cudaGetLastError(), "fix_round_kernel(a)");
    fix_round_kernel<<<blocks, threads>>>(d_b, d_next_b, r_mont, pair_count);
    check_cuda(cudaGetLastError(), "fix_round_kernel(b)");
    check_cuda(cudaDeviceSynchronize(), "fix_round_kernel sync");
  }

  return msg;
}

// ---------------------------------------------------------------------------
// prove_full_gkr_cuda — v4: all working buffers pre-allocated once.
//
// malloc budget (nv = 20):
//   static data    :  5   (d_f1, d_f2, d_f3, d_g, d_f1_g)
//   ping-pong      :  4   (d_a[2], d_b[2])
//   eval scratch   :  3   (d_eval[3])
//   reduce ws      :  2   (d_ws[2])
//   BuildDenseWS   : 10   (see alloc_build_dense_ws)
//   per round      :  0
//   per build      :  0
//   total          : ~24  vs ~394 baseline
// ---------------------------------------------------------------------------
static GkrProofLike prove_full_gkr_cuda(const Instance& inst, uint64_t seed)
{
  GkrProofLike proof;
  const int    nv          = inst.nv;
  const size_t f1_count    = inst.f1.size();
  const size_t dense_count = size_t(1) << nv;
  const size_t half_count  = dense_count / 2;    // max pair_count across all rounds

  // --- Static data: uploaded once, never freed until the end ---
  SparseEntry* d_f1  = nullptr;
  fp*          d_f2  = nullptr;
  fp*          d_f3  = nullptr;
  fp*          d_g   = nullptr;
  SparseEntry* d_f1_g = nullptr;
  check_cuda(cudaMalloc(&d_f1,   f1_count    * sizeof(SparseEntry)), "cudaMalloc(d_f1)");
  check_cuda(cudaMalloc(&d_f2,   dense_count * sizeof(fp)),          "cudaMalloc(d_f2)");
  check_cuda(cudaMalloc(&d_f3,   dense_count * sizeof(fp)),          "cudaMalloc(d_f3)");
  check_cuda(cudaMalloc(&d_g,    nv          * sizeof(fp)),          "cudaMalloc(d_g)");
  check_cuda(cudaMalloc(&d_f1_g, f1_count    * sizeof(SparseEntry)), "cudaMalloc(d_f1_g)");
  check_cuda(cudaMemcpy(d_f1,  inst.f1.data(), f1_count    * sizeof(SparseEntry), cudaMemcpyHostToDevice), "cudaMemcpy(d_f1)");
  check_cuda(cudaMemcpy(d_f2,  inst.f2.data(), dense_count * sizeof(fp),          cudaMemcpyHostToDevice), "cudaMemcpy(d_f2)");
  check_cuda(cudaMemcpy(d_f3,  inst.f3.data(), dense_count * sizeof(fp),          cudaMemcpyHostToDevice), "cudaMemcpy(d_f3)");
  check_cuda(cudaMemcpy(d_g,   inst.g.data(),  nv          * sizeof(fp),          cudaMemcpyHostToDevice), "cudaMemcpy(d_g)");

  // --- BuildDenseWS: all CUB scratch allocated once, shared by both build calls ---
  BuildDenseWS build_ws = alloc_build_dense_ws(f1_count, nv);

  // --- Ping-pong polynomial buffers (2 slots each for A and B) ---
  fp* d_a[2] = {nullptr, nullptr};
  fp* d_b[2] = {nullptr, nullptr};
  check_cuda(cudaMalloc(&d_a[0], dense_count * sizeof(fp)), "cudaMalloc(d_a[0])");
  check_cuda(cudaMalloc(&d_a[1], dense_count * sizeof(fp)), "cudaMalloc(d_a[1])");
  check_cuda(cudaMalloc(&d_b[0], dense_count * sizeof(fp)), "cudaMalloc(d_b[0])");
  check_cuda(cudaMalloc(&d_b[1], dense_count * sizeof(fp)), "cudaMalloc(d_b[1])");

  // --- Eval scratch: one buffer per evaluation point, sized for largest round ---
  fp* d_eval[3] = {nullptr, nullptr, nullptr};
  check_cuda(cudaMalloc(&d_eval[0], half_count * sizeof(fp)), "cudaMalloc(d_eval[0])");
  check_cuda(cudaMalloc(&d_eval[1], half_count * sizeof(fp)), "cudaMalloc(d_eval[1])");
  check_cuda(cudaMalloc(&d_eval[2], half_count * sizeof(fp)), "cudaMalloc(d_eval[2])");

  // --- Reduction workspace: two tiny buffers for device_reduce_fp_array_v2 ---
  const size_t ws_count = (half_count + 511) / 512;
  fp* d_ws[2] = {nullptr, nullptr};
  check_cuda(cudaMalloc(&d_ws[0], ws_count * sizeof(fp)), "cudaMalloc(d_ws[0])");
  check_cuda(cudaMalloc(&d_ws[1], ws_count * sizeof(fp)), "cudaMalloc(d_ws[1])");

  // --- Apply g to f1 ---
  {
    const int threads = 256;
    const int blocks  = static_cast<int>((f1_count + threads - 1) / threads);
    const uint64_t mask = (1ULL << nv) - 1ULL;
    fix_g_kernel<<<blocks, threads>>>(d_f1, f1_count, d_g, nv, mask, d_f1_g);
    check_cuda(cudaGetLastError(), "fix_g_kernel");
    check_cuda(cudaDeviceSynchronize(), "fix_g_kernel sync");
  }

  // --- Phase 1 setup ---
  // Build H(g)*f3 directly into d_a[0] — zero malloc.
  build_hg_dense_into(d_f1_g, f1_count, d_f3, nv, d_a[0], build_ws);
  // f2 is already on device — use D2D copy, no extra H2D.
  check_cuda(cudaMemcpy(d_b[0], d_f2, dense_count * sizeof(fp), cudaMemcpyDeviceToDevice),
             "cudaMemcpy(d_b[0] <- d_f2)");

  std::mt19937_64 rng(seed);
  std::vector<fp> u_mont;
  u_mont.reserve(nv);
  proof.phase1_msgs.reserve(nv);

  int    ab       = 0;
  size_t cur_size = dense_count;

  // --- Phase 1 rounds (zero malloc per round) ---
  for (int round = 0; round < nv; ++round) {
    const size_t pair_count = cur_size / 2;
    const fp r_mont = fp_to_mont(random_fp(&rng));
    proof.phase1_msgs.push_back(
      run_sumcheck_round_v2(
        d_a[ab], d_b[ab], pair_count, r_mont,
        d_eval[0], d_eval[1], d_eval[2],
        d_ws[0], d_ws[1],
        d_a[ab ^ 1], d_b[ab ^ 1]));
    u_mont.push_back(r_mont);
    ab      ^= 1;
    cur_size = pair_count;
  }

  // After all Phase 1 folds d_b[ab] holds the 1-element f2(u) evaluation.
  fp f2_u;
  check_cuda(cudaMemcpy(&f2_u, d_b[ab], sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(f2_u)");

  // --- Phase 2 setup: reuse d_a[0] and d_b[0], build_ws reused as-is ---
  ab = 0;
  build_f1gu_dense_into(d_f1_g, f1_count, u_mont, nv, d_a[ab], build_ws);
  {
    const int threads     = 256;
    const int scale_blocks = static_cast<int>((dense_count + threads - 1) / threads);
    scale_dense_kernel<<<scale_blocks, threads>>>(d_b[ab], d_f3, f2_u, dense_count);
    check_cuda(cudaGetLastError(), "scale_dense_kernel");
    check_cuda(cudaDeviceSynchronize(), "scale_dense_kernel sync");
  }

  proof.phase2_msgs.reserve(nv);
  cur_size = dense_count;

  // --- Phase 2 rounds (zero malloc per round) ---
  for (int round = 0; round < nv; ++round) {
    const size_t pair_count = cur_size / 2;
    const fp r_mont = fp_to_mont(random_fp(&rng));
    proof.phase2_msgs.push_back(
      run_sumcheck_round_v2(
        d_a[ab], d_b[ab], pair_count, r_mont,
        d_eval[0], d_eval[1], d_eval[2],
        d_ws[0], d_ws[1],
        d_a[ab ^ 1], d_b[ab ^ 1]));
    ab      ^= 1;
    cur_size = pair_count;
  }

  proof.claimed_sum = fp_from_mont(fp_add(proof.phase1_msgs[0].v0, proof.phase1_msgs[0].v1));

  // --- Cleanup ---
  free_build_dense_ws(build_ws);
  check_cuda(cudaFree(d_f1),    "cudaFree(d_f1)");
  check_cuda(cudaFree(d_f2),    "cudaFree(d_f2)");
  check_cuda(cudaFree(d_f3),    "cudaFree(d_f3)");
  check_cuda(cudaFree(d_g),     "cudaFree(d_g)");
  check_cuda(cudaFree(d_f1_g),  "cudaFree(d_f1_g)");
  check_cuda(cudaFree(d_a[0]),  "cudaFree(d_a[0])");
  check_cuda(cudaFree(d_a[1]),  "cudaFree(d_a[1])");
  check_cuda(cudaFree(d_b[0]),  "cudaFree(d_b[0])");
  check_cuda(cudaFree(d_b[1]),  "cudaFree(d_b[1])");
  check_cuda(cudaFree(d_eval[0]), "cudaFree(d_eval[0])");
  check_cuda(cudaFree(d_eval[1]), "cudaFree(d_eval[1])");
  check_cuda(cudaFree(d_eval[2]), "cudaFree(d_eval[2])");
  check_cuda(cudaFree(d_ws[0]),   "cudaFree(d_ws[0])");
  check_cuda(cudaFree(d_ws[1]),   "cudaFree(d_ws[1])");
  return proof;
}

// ---------------------------------------------------------------------------
// Benchmark / main — unchanged from baseline
// ---------------------------------------------------------------------------

static int benchmark_mode(int nv, int iterations)
{
  if (iterations <= 0) {
    throw std::runtime_error("iterations must be positive");
  }

  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_count == 0) {
    throw std::runtime_error("no CUDA-capable device is detected");
  }

  Instance inst = generate_benchmark_instance(nv, 0xC0DEC0DEULL + uint64_t(nv));
  convert_instance_to_montgomery(&inst);

  TimingBreakdown timing_total;
  fp last_sum_mont = fp_zero();

  for (int i = 0; i < iterations; ++i) {
    TimingBreakdown timing_iter;
    last_sum_mont = run_cuda_claimed_sum(inst, &timing_iter);
    timing_total.h2d_ms += timing_iter.h2d_ms;
    timing_total.kernel_ms += timing_iter.kernel_ms;
    timing_total.reduction_ms += timing_iter.reduction_ms;
    timing_total.d2h_ms += timing_iter.d2h_ms;
  }

  const auto cpu_start = std::chrono::steady_clock::now();
  const fp cpu_sum = compute_claimed_sum_host(inst);
  const auto cpu_end = std::chrono::steady_clock::now();
  const double cpu_ms =
    std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(cpu_end - cpu_start).count();

  const fp gpu_sum = fp_from_mont(last_sum_mont);
  const fp cpu_sum_canonical = fp_from_mont(cpu_sum);
  const bool match = fp_equal(gpu_sum, cpu_sum_canonical);

  std::cout << "mode=bench\n";
  std::cout << "nv=" << nv << '\n';
  std::cout << "iterations=" << iterations << '\n';
  std::cout << "avg_h2d_ms=" << (timing_total.h2d_ms / iterations) << '\n';
  std::cout << "avg_kernel_ms=" << (timing_total.kernel_ms / iterations) << '\n';
  std::cout << "avg_reduction_ms=" << (timing_total.reduction_ms / iterations) << '\n';
  std::cout << "avg_d2h_ms=" << (timing_total.d2h_ms / iterations) << '\n';
  std::cout << "cpu_claimed_sum_ms=" << cpu_ms << '\n';
  std::cout << "gpu_claimed_sum=" << dec(gpu_sum) << '\n';
  std::cout << "cpu_claimed_sum=" << dec(cpu_sum_canonical) << '\n';
  std::cout << "bench_match=" << (match ? "true" : "false") << '\n';

  return match ? 0 : 1;
}

static int prove_benchmark_mode(int nv, int iterations)
{
  if (iterations <= 0) {
    throw std::runtime_error("iterations must be positive");
  }

  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_count == 0) {
    throw std::runtime_error("no CUDA-capable device is detected");
  }

  Instance inst = generate_benchmark_instance(nv, 0xFACEB00CULL + uint64_t(nv));
  convert_instance_to_montgomery(&inst);
  const fp direct_sum = fp_from_mont(compute_claimed_sum_host(inst));

  double total_ms = 0.0;
  GkrProofLike last_proof;
  for (int i = 0; i < iterations; ++i) {
    const auto start = std::chrono::steady_clock::now();
    last_proof = prove_full_gkr_cuda(inst, 0x12340000ULL + uint64_t(nv * 97 + i));
    const auto end = std::chrono::steady_clock::now();
    total_ms +=
      std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(end - start).count();
  }

  const bool match = fp_equal(last_proof.claimed_sum, direct_sum);
  std::cout << "mode=prove_bench\n";
  std::cout << "nv=" << nv << '\n';
  std::cout << "iterations=" << iterations << '\n';
  std::cout << "avg_prove_ms=" << (total_ms / iterations) << '\n';
  std::cout << "phase1_rounds=" << last_proof.phase1_msgs.size() << '\n';
  std::cout << "phase2_rounds=" << last_proof.phase2_msgs.size() << '\n';
  std::cout << "proof_claimed_sum=" << dec(last_proof.claimed_sum) << '\n';
  std::cout << "direct_claimed_sum=" << dec(direct_sum) << '\n';
  std::cout << "prove_match=" << (match ? "true" : "false") << '\n';
  return match ? 0 : 1;
}

static Instance load_instance(const std::string& path)
{
  std::ifstream in(path);
  if (!in) throw std::runtime_error("failed to open instance file: " + path);

  Instance inst;
  std::string tag;
  while (in >> tag) {
    if (tag == "nv") {
      in >> inst.nv;
    } else if (tag == "modulus") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
    } else if (tag == "f1_count") {
      size_t count;
      in >> count;
      inst.f1.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t index;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> index >> l0 >> l1 >> l2 >> l3;
        inst.f1.push_back({index, limbs_to_fp(l0, l1, l2, l3)});
      }
    } else if (tag == "f2_count") {
      size_t count;
      in >> count;
      inst.f2.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.f2.push_back(limbs_to_fp(l0, l1, l2, l3));
      }
    } else if (tag == "f3_count") {
      size_t count;
      in >> count;
      inst.f3.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.f3.push_back(limbs_to_fp(l0, l1, l2, l3));
      }
    } else if (tag == "g_count") {
      size_t count;
      in >> count;
      inst.g.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        std::string item_tag;
        uint64_t l0, l1, l2, l3;
        in >> item_tag >> l0 >> l1 >> l2 >> l3;
        inst.g.push_back(limbs_to_fp(l0, l1, l2, l3));
      }
    } else if (tag == "rust_claimed_sum") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
      inst.rust_claimed_sum = limbs_to_fp(l0, l1, l2, l3);
    } else if (tag == "rust_direct_sum") {
      uint64_t l0, l1, l2, l3;
      in >> l0 >> l1 >> l2 >> l3;
      inst.rust_direct_sum = limbs_to_fp(l0, l1, l2, l3);
    } else {
      throw std::runtime_error("unexpected tag: " + tag);
    }
  }
  return inst;
}

int main(int argc, char** argv)
{
  init_bls();

  if (argc >= 4 && std::string(argv[1]) == "--bench") {
    return benchmark_mode(std::stoi(argv[2]), std::stoi(argv[3]));
  }
  if (argc >= 4 && std::string(argv[1]) == "--prove-bench") {
    return prove_benchmark_mode(std::stoi(argv[2]), std::stoi(argv[3]));
  }

  const std::string path =
    argc > 1 ? argv[1] : std::string("/home/tkgong/sumcheck/sumcheck-c/rust_gkr_instance_nv10.txt");
  Instance inst = load_instance(path);
  convert_instance_to_montgomery(&inst);
  fp claimed_sum_mont = fp_zero();
  const char* execution_mode = "cuda";
  float h2d_ms = 0.0f;
  float kernel_ms = 0.0f;
  float reduction_ms = 0.0f;
  float d2h_ms = 0.0f;

  int device_count = 0;
  const cudaError_t count_err = cudaGetDeviceCount(&device_count);
  if (count_err != cudaSuccess || device_count == 0) {
    if (count_err != cudaSuccess) {
      cudaGetLastError();
    }
    claimed_sum_mont = compute_claimed_sum_host(inst);
    execution_mode = "cpu_fallback";
  } else {
    const uint64_t mask = (1ULL << inst.nv) - 1ULL;

    SparseEntry* d_f1 = nullptr;
    fp* d_f2 = nullptr;
    fp* d_f3 = nullptr;
    fp* d_g = nullptr;
    fp* d_partials = nullptr;
    fp* d_reduce_in = nullptr;
    fp* d_reduce_out = nullptr;

    const size_t f1_bytes = inst.f1.size() * sizeof(SparseEntry);
    const size_t f2_bytes = inst.f2.size() * sizeof(fp);
    const size_t f3_bytes = inst.f3.size() * sizeof(fp);
    const size_t g_bytes = inst.g.size() * sizeof(fp);
    const size_t partial_bytes = inst.f1.size() * sizeof(fp);

    cudaEvent_t ev_h2d_start, ev_h2d_stop, ev_kernel_start, ev_kernel_stop, ev_reduce_start, ev_reduce_stop,
      ev_d2h_start, ev_d2h_stop;
    check_cuda(cudaEventCreate(&ev_h2d_start), "cudaEventCreate(h2d_start)");
    check_cuda(cudaEventCreate(&ev_h2d_stop), "cudaEventCreate(h2d_stop)");
    check_cuda(cudaEventCreate(&ev_kernel_start), "cudaEventCreate(kernel_start)");
    check_cuda(cudaEventCreate(&ev_kernel_stop), "cudaEventCreate(kernel_stop)");
    check_cuda(cudaEventCreate(&ev_reduce_start), "cudaEventCreate(reduce_start)");
    check_cuda(cudaEventCreate(&ev_reduce_stop), "cudaEventCreate(reduce_stop)");
    check_cuda(cudaEventCreate(&ev_d2h_start), "cudaEventCreate(d2h_start)");
    check_cuda(cudaEventCreate(&ev_d2h_stop), "cudaEventCreate(d2h_stop)");

    check_cuda(cudaMalloc(&d_f1, f1_bytes), "cudaMalloc(f1)");
    check_cuda(cudaMalloc(&d_f2, f2_bytes), "cudaMalloc(f2)");
    check_cuda(cudaMalloc(&d_f3, f3_bytes), "cudaMalloc(f3)");
    check_cuda(cudaMalloc(&d_g, g_bytes), "cudaMalloc(g)");
    check_cuda(cudaMalloc(&d_partials, partial_bytes), "cudaMalloc(partials)");

    check_cuda(cudaEventRecord(ev_h2d_start), "cudaEventRecord(h2d_start)");
    check_cuda(cudaMemcpy(d_f1, inst.f1.data(), f1_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f1)");
    check_cuda(cudaMemcpy(d_f2, inst.f2.data(), f2_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f2)");
    check_cuda(cudaMemcpy(d_f3, inst.f3.data(), f3_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(f3)");
    check_cuda(cudaMemcpy(d_g, inst.g.data(), g_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(g)");
    check_cuda(cudaEventRecord(ev_h2d_stop), "cudaEventRecord(h2d_stop)");
    check_cuda(cudaEventSynchronize(ev_h2d_stop), "cudaEventSynchronize(h2d_stop)");
    check_cuda(cudaEventElapsedTime(&h2d_ms, ev_h2d_start, ev_h2d_stop), "cudaEventElapsedTime(h2d)");

    const int threads = 256;
    const int blocks = static_cast<int>((inst.f1.size() + threads - 1) / threads);
    check_cuda(cudaEventRecord(ev_kernel_start), "cudaEventRecord(kernel_start)");
    compute_claimed_sum_terms<<<blocks, threads>>>(
      d_f1, inst.f1.size(), d_f2, d_f3, d_g, inst.nv, mask, d_partials);
    check_cuda(cudaGetLastError(), "kernel launch");
    check_cuda(cudaEventRecord(ev_kernel_stop), "cudaEventRecord(kernel_stop)");
    check_cuda(cudaEventSynchronize(ev_kernel_stop), "cudaEventSynchronize(kernel_stop)");
    check_cuda(cudaEventElapsedTime(&kernel_ms, ev_kernel_start, ev_kernel_stop), "cudaEventElapsedTime(kernel)");

    size_t reduce_count = inst.f1.size();
    d_reduce_in = d_partials;
    check_cuda(cudaEventRecord(ev_reduce_start), "cudaEventRecord(reduce_start)");
    while (reduce_count > 1) {
      const int reduce_blocks = static_cast<int>((reduce_count + (2 * threads) - 1) / (2 * threads));
      check_cuda(cudaMalloc(&d_reduce_out, reduce_blocks * sizeof(fp)), "cudaMalloc(reduce_out)");
      reduce_fp_sums<<<reduce_blocks, threads, threads * sizeof(fp)>>>(d_reduce_in, reduce_count, d_reduce_out);
      check_cuda(cudaGetLastError(), "reduce kernel launch");
      if (d_reduce_in != d_partials) {
        check_cuda(cudaFree(d_reduce_in), "cudaFree(reduce_in)");
      }
      d_reduce_in = d_reduce_out;
      d_reduce_out = nullptr;
      reduce_count = reduce_blocks;
    }
    check_cuda(cudaEventRecord(ev_reduce_stop), "cudaEventRecord(reduce_stop)");
    check_cuda(cudaEventSynchronize(ev_reduce_stop), "cudaEventSynchronize(reduce_stop)");
    check_cuda(cudaEventElapsedTime(&reduction_ms, ev_reduce_start, ev_reduce_stop), "cudaEventElapsedTime(reduce)");

    fp claimed_gpu;
    check_cuda(cudaEventRecord(ev_d2h_start), "cudaEventRecord(d2h_start)");
    check_cuda(cudaFree(d_f1), "cudaFree(f1)");
    check_cuda(cudaFree(d_f2), "cudaFree(f2)");
    check_cuda(cudaFree(d_f3), "cudaFree(f3)");
    check_cuda(cudaFree(d_g), "cudaFree(g)");
    check_cuda(cudaMemcpy(&claimed_gpu, d_reduce_in, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(claimed_gpu)");
    check_cuda(cudaEventRecord(ev_d2h_stop), "cudaEventRecord(d2h_stop)");
    check_cuda(cudaEventSynchronize(ev_d2h_stop), "cudaEventSynchronize(d2h_stop)");
    check_cuda(cudaEventElapsedTime(&d2h_ms, ev_d2h_start, ev_d2h_stop), "cudaEventElapsedTime(d2h)");

    check_cuda(cudaFree(d_reduce_in), "cudaFree(reduce_in_final)");
    if (d_partials != d_reduce_in) {
      check_cuda(cudaFree(d_partials), "cudaFree(partials)");
    }

    check_cuda(cudaEventDestroy(ev_h2d_start), "cudaEventDestroy(h2d_start)");
    check_cuda(cudaEventDestroy(ev_h2d_stop), "cudaEventDestroy(h2d_stop)");
    check_cuda(cudaEventDestroy(ev_kernel_start), "cudaEventDestroy(kernel_start)");
    check_cuda(cudaEventDestroy(ev_kernel_stop), "cudaEventDestroy(kernel_stop)");
    check_cuda(cudaEventDestroy(ev_reduce_start), "cudaEventDestroy(reduce_start)");
    check_cuda(cudaEventDestroy(ev_reduce_stop), "cudaEventDestroy(reduce_stop)");
    check_cuda(cudaEventDestroy(ev_d2h_start), "cudaEventDestroy(d2h_start)");
    check_cuda(cudaEventDestroy(ev_d2h_stop), "cudaEventDestroy(d2h_stop)");

    claimed_sum_mont = claimed_gpu;
  }

  const fp claimed_sum = fp_from_mont(claimed_sum_mont);

  const bool match =
    fp_equal(claimed_sum, inst.rust_claimed_sum) &&
    fp_equal(claimed_sum, inst.rust_direct_sum);

  std::cout << "execution_mode=" << execution_mode << '\n';
  std::cout << "h2d_ms=" << h2d_ms << '\n';
  std::cout << "kernel_ms=" << kernel_ms << '\n';
  std::cout << "reduction_ms=" << reduction_ms << '\n';
  std::cout << "d2h_ms=" << d2h_ms << '\n';
  std::cout << "cuda_claimed_sum=" << dec(claimed_sum) << '\n';
  std::cout << "rust_claimed_sum=" << dec(inst.rust_claimed_sum) << '\n';
  std::cout << "rust_direct_sum=" << dec(inst.rust_direct_sum) << '\n';
  std::cout << "claimed_sum_match=" << (match ? "true" : "false") << '\n';

  return match ? 0 : 1;
}
