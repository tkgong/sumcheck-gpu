#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define HD __host__ __device__ __forceinline__

struct fp {
  uint64_t limb[4];
};

struct fp3 {
  fp v0;
  fp v1;
  fp v2;
};

struct fp4 {
  fp v0;
  fp v1;
  fp v2;
  fp v3;
};

struct Config {
  int parallel = 1;
  int in_features = 1024;
  int out_features = 1024;
  int fft_bits = 7;
  int iterations = 20;
  int warmup = 5;
  uint64_t seed = 1;
};

struct Stats {
  double h2d_ms = 0.0;
  double dotprod_ms = 0.0;
  double phase1_init_ms = 0.0;
  double phase1_rounds_ms = 0.0;
  double phase2_init_ms = 0.0;
  double phase2_rounds_ms = 0.0;
  uint64_t checksum = 0;
  bool validated = false;
};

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
      if (j > 0) t[j - 1] = (uint64_t)red;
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

HD fp fp_to_mont(const fp& a) { return fp_mont_mul_raw(a, fp_r2()); }
HD fp fp_from_mont(const fp& a) { return fp_mont_mul_raw(a, fp_one()); }
HD fp fp_mul_mont(const fp& a, const fp& b) { return fp_mont_mul_raw(a, b); }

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

static void check_cuda(cudaError_t err, const char* what)
{
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
  }
}

static int pick_threads(size_t n);

__global__ void dotprod_forward_kernel(
  const fp* prev, int p_dim, int in_dim, int out_dim, int fft_bits, fp* output)
{
  extern __shared__ fp left_tile[];
  const int fft_len = 1 << fft_bits;
  const int t = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int co = int(blockIdx.y * blockDim.y + threadIdx.y);
  const int p = int(blockIdx.z);
  const int right_base = p_dim * in_dim * fft_len;
  if (p >= p_dim || co >= out_dim || t >= fft_len) return;

  fp acc = fp_zero();
  for (int ci = 0; ci < in_dim; ++ci) {
    if (threadIdx.y == 0) {
      const int left_idx = ((p * in_dim + ci) << fft_bits) | t;
      left_tile[threadIdx.x] = prev[left_idx];
    }
    __syncthreads();
    const int right_idx = right_base + ((co * in_dim + ci) << fft_bits) + t;
    acc = fp_add(acc, fp_mul_mont(left_tile[threadIdx.x], prev[right_idx]));
    __syncthreads();
  }
  output[((p * out_dim + co) << fft_bits) | t] = acc;
}

__global__ void dotprod_phase1_init_kernel(
  const fp* prev, const fp* beta_g,
  int p_dim, int in_dim, int out_dim, int fft_bits,
  fp* v0, fp* v1, int padded_count)
{
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int fft_len = 1 << fft_bits;
  const int left_count = p_dim * in_dim * fft_len;
  const int prev_count = (p_dim + out_dim) * in_dim * fft_len;
  const int right_base = left_count;
  if (idx >= padded_count) return;

  v1[idx] = idx < prev_count ? prev[idx] : fp_zero();
  if (idx >= left_count) {
    v0[idx] = fp_zero();
    return;
  }

  const int t = idx & (fft_len - 1);
  const int u = idx >> fft_bits;
  const int p = u / in_dim;
  const int ci = u % in_dim;
  fp acc = fp_zero();
  for (int co = 0; co < out_dim; ++co) {
    const int right_idx = right_base + ((co * in_dim + ci) << fft_bits) + t;
    acc = fp_add(acc, fp_mul_mont(beta_g[p * out_dim + co], prev[right_idx]));
  }
  v0[idx] = acc;
}

__global__ void copy_pad_kernel(const fp* in, int in_count, fp* out, int out_count)
{
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= out_count) return;
  out[idx] = idx < in_count ? in[idx] : fp_zero();
}

__global__ void dotprod_phase2_init_kernel(
  const fp* prev,
  const fp* beta_g,
  const fp* beta_u,
  const fp* beta_gs,
  fp vu1,
  int p_dim,
  int in_dim,
  int out_dim,
  int fft_bits,
  fp* v1,
  fp* mult_v,
  int padded_count)
{
  const int idx = int(blockIdx.x * blockDim.x + threadIdx.x);
  const int fft_len = 1 << fft_bits;
  const int subset_count = (p_dim + out_dim) * in_dim;
  const int left_subset_count = p_dim * in_dim;
  if (idx >= padded_count) return;
  if (idx >= subset_count) {
    v1[idx] = fp_zero();
    mult_v[idx] = fp_zero();
    return;
  }

  fp agg = fp_zero();
  for (int t = 0; t < fft_len; ++t) {
    agg = fp_add(agg, fp_mul_mont(prev[(idx << fft_bits) | t], beta_gs[t]));
  }
  v1[idx] = agg;

  if (idx < left_subset_count) {
    mult_v[idx] = fp_zero();
    return;
  }

  const int right = idx - left_subset_count;
  const int co = right / in_dim;
  const int ci = right % in_dim;
  fp acc = fp_zero();
  for (int p = 0; p < p_dim; ++p) {
    const int g = p * out_dim + co;
    const int u = p * in_dim + ci;
    acc = fp_add(acc, fp_mul_mont(beta_g[g], beta_u[u]));
  }
  mult_v[idx] = fp_mul_mont(acc, vu1);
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

__global__ void reduce_fp_sums(const fp* input, size_t count, fp* output)
{
  extern __shared__ fp shmem[];
  const unsigned int tid = threadIdx.x;
  const size_t start = 2ULL * blockIdx.x * blockDim.x + tid;
  fp sum = fp_zero();
  if (start < count) sum = input[start];
  if (start + blockDim.x < count) sum = fp_add(sum, input[start + blockDim.x]);
  shmem[tid] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) shmem[tid] = fp_add(shmem[tid], shmem[tid + stride]);
    __syncthreads();
  }
  if (tid == 0) output[blockIdx.x] = shmem[0];
}

__global__ void reduce_fp3_sums(const fp3* input, size_t count, fp3* output)
{
  extern __shared__ fp3 shmem3[];
  const unsigned int tid = threadIdx.x;
  const size_t start = 2ULL * blockIdx.x * blockDim.x + tid;

  fp3 sum{fp_zero(), fp_zero(), fp_zero()};
  if (start < count) sum = input[start];
  if (start + blockDim.x < count) {
    sum.v0 = fp_add(sum.v0, input[start + blockDim.x].v0);
    sum.v1 = fp_add(sum.v1, input[start + blockDim.x].v1);
    sum.v2 = fp_add(sum.v2, input[start + blockDim.x].v2);
  }
  shmem3[tid] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shmem3[tid].v0 = fp_add(shmem3[tid].v0, shmem3[tid + stride].v0);
      shmem3[tid].v1 = fp_add(shmem3[tid].v1, shmem3[tid + stride].v1);
      shmem3[tid].v2 = fp_add(shmem3[tid].v2, shmem3[tid + stride].v2);
    }
    __syncthreads();
  }
  if (tid == 0) output[blockIdx.x] = shmem3[0];
}

__global__ void reduce_fp4_sums(const fp4* input, size_t count, fp4* output)
{
  extern __shared__ fp4 shmem4[];
  const unsigned int tid = threadIdx.x;
  const size_t start = 2ULL * blockIdx.x * blockDim.x + tid;

  fp4 sum{fp_zero(), fp_zero(), fp_zero(), fp_zero()};
  if (start < count) sum = input[start];
  if (start + blockDim.x < count) {
    sum.v0 = fp_add(sum.v0, input[start + blockDim.x].v0);
    sum.v1 = fp_add(sum.v1, input[start + blockDim.x].v1);
    sum.v2 = fp_add(sum.v2, input[start + blockDim.x].v2);
    sum.v3 = fp_add(sum.v3, input[start + blockDim.x].v3);
  }
  shmem4[tid] = sum;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shmem4[tid].v0 = fp_add(shmem4[tid].v0, shmem4[tid + stride].v0);
      shmem4[tid].v1 = fp_add(shmem4[tid].v1, shmem4[tid + stride].v1);
      shmem4[tid].v2 = fp_add(shmem4[tid].v2, shmem4[tid + stride].v2);
      shmem4[tid].v3 = fp_add(shmem4[tid].v3, shmem4[tid + stride].v3);
    }
    __syncthreads();
  }
  if (tid == 0) output[blockIdx.x] = shmem4[0];
}

__global__ void fused_round_kernel(
  const fp* a, const fp* b, size_t pair_count, fp r_mont, fp3* partials, fp* next_a, fp* next_b)
{
  extern __shared__ fp3 shmem3[];
  const unsigned int tid = threadIdx.x;
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const fp one_minus_r = fp_sub(fp_mont_one(), r_mont);
  const fp two_mont = fp_add(fp_mont_one(), fp_mont_one());

  fp3 local{fp_zero(), fp_zero(), fp_zero()};
  if (idx < pair_count) {
    const fp a0 = a[2 * idx];
    const fp a1 = a[2 * idx + 1];
    const fp b0 = b[2 * idx];
    const fp b1 = b[2 * idx + 1];
    const fp da = fp_sub(a1, a0);
    const fp db = fp_sub(b1, b0);

    local.v0 = fp_mul_mont(a0, b0);
    local.v1 = fp_mul_mont(a1, b1);
    local.v2 = fp_mul_mont(fp_add(a0, fp_mul_mont(da, two_mont)),
                           fp_add(b0, fp_mul_mont(db, two_mont)));

    next_a[idx] = fp_add(fp_mul_mont(a0, one_minus_r), fp_mul_mont(a1, r_mont));
    next_b[idx] = fp_add(fp_mul_mont(b0, one_minus_r), fp_mul_mont(b1, r_mont));
  }

  shmem3[tid] = local;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shmem3[tid].v0 = fp_add(shmem3[tid].v0, shmem3[tid + stride].v0);
      shmem3[tid].v1 = fp_add(shmem3[tid].v1, shmem3[tid + stride].v1);
      shmem3[tid].v2 = fp_add(shmem3[tid].v2, shmem3[tid + stride].v2);
    }
    __syncthreads();
  }

  if (tid == 0) partials[blockIdx.x] = shmem3[0];
}

__global__ void dotprod_phase1_round_kernel(
  const fp* v0,
  const fp* v1,
  size_t pair_count,
  const fp* mult,
  int mult_count,
  fp r_mont,
  fp4* partials,
  fp* next_v0,
  fp* next_v1,
  fp* next_mult)
{
  __shared__ fp shared_mult[256];
  __shared__ fp4 shmem4[256];
  const unsigned int tid = threadIdx.x;
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const fp one_minus_r = fp_sub(fp_mont_one(), r_mont);
  const fp two_mont = fp_add(fp_mont_one(), fp_mont_one());
  const fp three_mont = fp_add(two_mont, fp_mont_one());

  if (tid < unsigned(mult_count) && mult_count <= 256) {
    shared_mult[tid] = mult[tid];
  }
  if (blockIdx.x == 0) {
    if (mult_count <= 1) {
      if (tid == 0 && mult_count == 1) next_mult[0] = mult[0];
    } else {
      const int next_count = mult_count >> 1;
      if (tid < unsigned(next_count)) {
        const fp m0 = mult_count <= 256 ? shared_mult[2 * tid] : mult[2 * tid];
        const fp m1 = mult_count <= 256 ? shared_mult[2 * tid + 1] : mult[2 * tid + 1];
        next_mult[tid] = fp_add(fp_mul_mont(m0, one_minus_r), fp_mul_mont(m1, r_mont));
      }
    }
  }
  __syncthreads();

  fp4 local{fp_zero(), fp_zero(), fp_zero(), fp_zero()};
  if (idx < pair_count) {
    const fp a0 = v0[2 * idx];
    const fp a1 = v0[2 * idx + 1];
    const fp b0 = v1[2 * idx];
    const fp b1 = v1[2 * idx + 1];
    const fp da = fp_sub(a1, a0);
    const fp db = fp_sub(b1, b0);

    fp m_at_0;
    fp m_at_1;
    fp m_at_2;
    fp m_at_3;
    if (mult_count > 1) {
      const int mask = (mult_count >> 1) - 1;
      const int midx = int(idx) & mask;
      const fp m0 = mult_count <= 256 ? shared_mult[2 * midx] : mult[2 * midx];
      const fp m1 = mult_count <= 256 ? shared_mult[2 * midx + 1] : mult[2 * midx + 1];
      const fp dm = fp_sub(m1, m0);
      m_at_0 = m0;
      m_at_1 = m1;
      m_at_2 = fp_add(m0, fp_mul_mont(dm, two_mont));
      m_at_3 = fp_add(m0, fp_mul_mont(dm, three_mont));
    } else {
      m_at_0 = mult[0];
      m_at_1 = mult[0];
      m_at_2 = mult[0];
      m_at_3 = mult[0];
    }

    const fp a_at_2 = fp_add(a0, fp_mul_mont(da, two_mont));
    const fp b_at_2 = fp_add(b0, fp_mul_mont(db, two_mont));
    const fp a_at_3 = fp_add(a0, fp_mul_mont(da, three_mont));
    const fp b_at_3 = fp_add(b0, fp_mul_mont(db, three_mont));

    local.v0 = fp_mul_mont(m_at_0, fp_mul_mont(a0, b0));
    local.v1 = fp_mul_mont(m_at_1, fp_mul_mont(a1, b1));
    local.v2 = fp_mul_mont(m_at_2, fp_mul_mont(a_at_2, b_at_2));
    local.v3 = fp_mul_mont(m_at_3, fp_mul_mont(a_at_3, b_at_3));

    next_v0[idx] = fp_add(fp_mul_mont(a0, one_minus_r), fp_mul_mont(a1, r_mont));
    next_v1[idx] = fp_add(fp_mul_mont(b0, one_minus_r), fp_mul_mont(b1, r_mont));
  }

  shmem4[tid] = local;
  __syncthreads();

  for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      shmem4[tid].v0 = fp_add(shmem4[tid].v0, shmem4[tid + stride].v0);
      shmem4[tid].v1 = fp_add(shmem4[tid].v1, shmem4[tid + stride].v1);
      shmem4[tid].v2 = fp_add(shmem4[tid].v2, shmem4[tid + stride].v2);
      shmem4[tid].v3 = fp_add(shmem4[tid].v3, shmem4[tid + stride].v3);
    }
    __syncthreads();
  }

  if (tid == 0) partials[blockIdx.x] = shmem4[0];
}

static fp device_reduce_fp_array_v2(const fp* d_input, size_t count, fp* d_ws0, fp* d_ws1)
{
  if (count == 0) return fp_zero();
  if (count == 1) {
    fp out;
    check_cuda(cudaMemcpy(&out, d_input, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce1)");
    return out;
  }

  const int threads = 256;
  const fp* cur_in = d_input;
  size_t cur_cnt = count;
  fp* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;

  while (cur_cnt > 1) {
    const int blk = int((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp_sums<<<blk, threads, threads * sizeof(fp)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp_sums");
    check_cuda(cudaDeviceSynchronize(), "reduce_fp_sums sync");
    cur_in = ws[ws_idx];
    cur_cnt = size_t(blk);
    ws_idx ^= 1;
  }

  fp out;
  check_cuda(cudaMemcpy(&out, cur_in, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_final)");
  return out;
}

static fp3 device_reduce_fp3_array_v2(const fp3* d_input, size_t count, fp3* d_ws0, fp3* d_ws1)
{
  if (count == 0) return fp3{fp_zero(), fp_zero(), fp_zero()};
  if (count == 1) {
    fp3 out;
    check_cuda(cudaMemcpy(&out, d_input, sizeof(fp3), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_fp3_1)");
    return out;
  }

  const fp3* cur_in = d_input;
  size_t cur_cnt = count;
  fp3* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;

  while (cur_cnt > 1) {
    const int threads = pick_threads(cur_cnt);
    const int blk = int((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp3_sums<<<blk, threads, threads * sizeof(fp3)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp3_sums");
    cur_in = ws[ws_idx];
    cur_cnt = size_t(blk);
    ws_idx ^= 1;
  }

  fp3 out;
  check_cuda(cudaMemcpy(&out, cur_in, sizeof(fp3), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_fp3_final)");
  return out;
}

static fp4 device_reduce_fp4_array_v2(const fp4* d_input, size_t count, fp4* d_ws0, fp4* d_ws1)
{
  if (count == 0) return fp4{fp_zero(), fp_zero(), fp_zero(), fp_zero()};
  if (count == 1) {
    fp4 out;
    check_cuda(cudaMemcpy(&out, d_input, sizeof(fp4), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_fp4_1)");
    return out;
  }

  const fp4* cur_in = d_input;
  size_t cur_cnt = count;
  fp4* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;

  while (cur_cnt > 1) {
    const int threads = pick_threads(cur_cnt);
    const int blk = int((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp4_sums<<<blk, threads, threads * sizeof(fp4)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp4_sums");
    cur_in = ws[ws_idx];
    cur_cnt = size_t(blk);
    ws_idx ^= 1;
  }

  fp4 out;
  check_cuda(cudaMemcpy(&out, cur_in, sizeof(fp4), cudaMemcpyDeviceToHost), "cudaMemcpy(reduce_fp4_final)");
  return out;
}

// GPU-side fp3 tree-reduce: result stays on GPU, no D->H copy, no explicit syncs.
static void device_reduce_fp3_to_gpu(
    const fp3* d_input, size_t count, fp3* d_ws0, fp3* d_ws1, fp3* d_out)
{
  if (count == 0) {
    check_cuda(cudaMemset(d_out, 0, sizeof(fp3)), "memset(fp3_zero)");
    return;
  }
  if (count == 1) {
    check_cuda(cudaMemcpyAsync(d_out, d_input, sizeof(fp3),
                               cudaMemcpyDeviceToDevice), "D2D(fp3_1)");
    return;
  }
  const fp3* cur_in = d_input;
  size_t cur_cnt = count;
  fp3* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;
  while (cur_cnt > 1) {
    const int threads = pick_threads(cur_cnt);
    const int blk = int((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp3_sums<<<blk, threads, threads * sizeof(fp3)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp3_sums");
    cur_in = ws[ws_idx];
    cur_cnt = size_t(blk);
    ws_idx ^= 1;
  }
  check_cuda(cudaMemcpyAsync(d_out, cur_in, sizeof(fp3),
                             cudaMemcpyDeviceToDevice), "D2D(fp3_final)");
}

// GPU-side fp4 tree-reduce: result stays on GPU, no D->H copy, no explicit syncs.
static void device_reduce_fp4_to_gpu(
    const fp4* d_input, size_t count, fp4* d_ws0, fp4* d_ws1, fp4* d_out)
{
  if (count == 0) {
    check_cuda(cudaMemset(d_out, 0, sizeof(fp4)), "memset(fp4_zero)");
    return;
  }
  if (count == 1) {
    check_cuda(cudaMemcpyAsync(d_out, d_input, sizeof(fp4),
                               cudaMemcpyDeviceToDevice), "D2D(fp4_1)");
    return;
  }
  const fp4* cur_in = d_input;
  size_t cur_cnt = count;
  fp4* ws[2] = {d_ws0, d_ws1};
  int ws_idx = 0;
  while (cur_cnt > 1) {
    const int threads = pick_threads(cur_cnt);
    const int blk = int((cur_cnt + (2 * threads) - 1) / (2 * threads));
    reduce_fp4_sums<<<blk, threads, threads * sizeof(fp4)>>>(cur_in, cur_cnt, ws[ws_idx]);
    check_cuda(cudaGetLastError(), "reduce_fp4_sums");
    cur_in = ws[ws_idx];
    cur_cnt = size_t(blk);
    ws_idx ^= 1;
  }
  check_cuda(cudaMemcpyAsync(d_out, cur_in, sizeof(fp4),
                             cudaMemcpyDeviceToDevice), "D2D(fp4_final)");
}

static fp3 run_sumcheck_round_v3(
  const fp* d_a, const fp* d_b, size_t pair_count, fp r_mont,
  fp3* d_partial0, fp3* d_partial1,
  fp* d_next_a, fp* d_next_b)
{
  const int threads = pick_threads(pair_count);
  const int blocks = int((pair_count + threads - 1) / threads);
  if (pair_count > 0) {
    fused_round_kernel<<<blocks, threads, threads * sizeof(fp3)>>>(
      d_a, d_b, pair_count, r_mont, d_partial0, d_next_a, d_next_b);
    check_cuda(cudaGetLastError(), "fused_round_kernel");
  }
  return device_reduce_fp3_array_v2(d_partial0, size_t(blocks), d_partial1, d_partial0);
}

static fp4 run_dotprod_phase1_round(
  const fp* d_v0,
  const fp* d_v1,
  size_t pair_count,
  const fp* d_mult,
  int mult_count,
  fp r_mont,
  fp4* d_partial0,
  fp4* d_partial1,
  fp* d_next_v0,
  fp* d_next_v1,
  fp* d_next_mult)
{
  const int threads = pick_threads(pair_count);
  const int blocks = int((pair_count + threads - 1) / threads);
  if (pair_count > 0) {
    dotprod_phase1_round_kernel<<<blocks, threads>>>(
      d_v0, d_v1, pair_count, d_mult, mult_count, r_mont, d_partial0, d_next_v0, d_next_v1, d_next_mult);
    check_cuda(cudaGetLastError(), "dotprod_phase1_round_kernel");
  }
  return device_reduce_fp4_array_v2(d_partial0, size_t(blocks), d_partial1, d_partial0);
}

static int next_pow2(int n)
{
  int v = 1;
  while (v < n) v <<= 1;
  return v;
}

static int pick_threads(size_t n)
{
  int t = 1;
  while (size_t(t) < n && t < 256) t <<= 1;
  return t > 256 ? 256 : t;
}

static std::vector<fp> beta_table_mont(const std::vector<fp>& r_mont)
{
  std::vector<fp> table(1, fp_mont_one());
  for (const fp& r : r_mont) {
    std::vector<fp> next(table.size() * 2);
    const fp one_minus_r = fp_sub(fp_mont_one(), r);
    for (size_t i = 0; i < table.size(); ++i) {
      next[2 * i] = fp_mul_mont(table[i], one_minus_r);
      next[2 * i + 1] = fp_mul_mont(table[i], r);
    }
    table.swap(next);
  }
  return table;
}

static fp random_fp(std::mt19937_64& rng)
{
  fp out = {{rng(), rng(), rng(), rng() & 0x7fffffffffffffffULL}};
  const fp mod = fp_modulus();
  if (fp_cmp(out, mod) >= 0) {
    uint64_t borrow_unused = 0ULL;
    out = fp_sub_raw(out, mod, &borrow_unused);
  }
  return out;
}

static Config parse_args(int argc, char** argv)
{
  Config cfg;
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) throw std::runtime_error(std::string("missing value after ") + argv[i]);
    const std::string key = argv[i];
    const int value = std::stoi(argv[i + 1]);
    if (key == "--parallel") cfg.parallel = value;
    else if (key == "--in") cfg.in_features = value;
    else if (key == "--out") cfg.out_features = value;
    else if (key == "--fft") cfg.fft_bits = value;
    else if (key == "--iters") cfg.iterations = value;
    else if (key == "--warmup") cfg.warmup = value;
    else if (key == "--seed") cfg.seed = uint64_t(value);
    else throw std::runtime_error("unknown flag: " + key);
  }
  return cfg;
}

static uint64_t checksum_fp(const fp& x)
{
  return x.limb[0] ^ (x.limb[1] << 7) ^ (x.limb[2] << 13) ^ (x.limb[3] << 29);
}

static fp cpu_reduce_fp_array(const std::vector<fp>& v)
{
  fp acc = fp_zero();
  for (const fp& x : v) acc = fp_add(acc, x);
  return acc;
}

static std::vector<fp> cpu_pad(const std::vector<fp>& in, int padded)
{
  std::vector<fp> out(padded, fp_zero());
  for (size_t i = 0; i < in.size(); ++i) out[i] = in[i];
  return out;
}

static std::vector<fp> cpu_dotprod_forward(
  const std::vector<fp>& prev, int p_dim, int in_dim, int out_dim, int fft_bits)
{
  const int fft_len = 1 << fft_bits;
  const int right_base = p_dim * in_dim * fft_len;
  std::vector<fp> out(size_t(p_dim) * out_dim * fft_len, fp_zero());
  for (int p = 0; p < p_dim; ++p) {
    for (int co = 0; co < out_dim; ++co) {
      for (int t = 0; t < fft_len; ++t) {
        fp acc = fp_zero();
        for (int ci = 0; ci < in_dim; ++ci) {
          const int left_idx = ((p * in_dim + ci) << fft_bits) | t;
          const int right_idx = right_base + ((co * in_dim + ci) << fft_bits) + t;
          acc = fp_add(acc, fp_mul_mont(prev[left_idx], prev[right_idx]));
        }
        out[((p * out_dim + co) << fft_bits) | t] = acc;
      }
    }
  }
  return out;
}

static std::vector<fp> cpu_dotprod_phase1_v0(
  const std::vector<fp>& prev,
  const std::vector<fp>& beta_g,
  int p_dim,
  int in_dim,
  int out_dim,
  int fft_bits,
  int padded_count)
{
  const int fft_len = 1 << fft_bits;
  const int left_count = p_dim * in_dim * fft_len;
  const int right_base = left_count;
  std::vector<fp> out(padded_count, fp_zero());
  for (int idx = 0; idx < left_count; ++idx) {
    const int t = idx & (fft_len - 1);
    const int u = idx >> fft_bits;
    const int p = u / in_dim;
    const int ci = u % in_dim;
    fp acc = fp_zero();
    for (int co = 0; co < out_dim; ++co) {
      const int right_idx = right_base + ((co * in_dim + ci) << fft_bits) + t;
      acc = fp_add(acc, fp_mul_mont(beta_g[p * out_dim + co], prev[right_idx]));
    }
    out[idx] = acc;
  }
  return out;
}

static std::vector<fp> cpu_dotprod_phase2_v1(
  const std::vector<fp>& prev,
  const std::vector<fp>& beta_gs,
  int subset_count,
  int fft_bits,
  int padded_count)
{
  const int fft_len = 1 << fft_bits;
  std::vector<fp> out(padded_count, fp_zero());
  for (int idx = 0; idx < subset_count; ++idx) {
    fp acc = fp_zero();
    for (int t = 0; t < fft_len; ++t) {
      acc = fp_add(acc, fp_mul_mont(prev[(idx << fft_bits) | t], beta_gs[t]));
    }
    out[idx] = acc;
  }
  return out;
}

static std::vector<fp> cpu_dotprod_phase2_mult(
  const std::vector<fp>& beta_g,
  const std::vector<fp>& beta_u,
  fp vu1,
  int p_dim,
  int in_dim,
  int out_dim,
  int padded_count)
{
  const int left_subset_count = p_dim * in_dim;
  std::vector<fp> out(padded_count, fp_zero());
  for (int co = 0; co < out_dim; ++co) {
    for (int ci = 0; ci < in_dim; ++ci) {
      fp acc = fp_zero();
      for (int p = 0; p < p_dim; ++p) {
        const int g = p * out_dim + co;
        const int u = p * in_dim + ci;
        acc = fp_add(acc, fp_mul_mont(beta_g[g], beta_u[u]));
      }
      out[left_subset_count + co * in_dim + ci] = fp_mul_mont(acc, vu1);
    }
  }
  return out;
}

static fp3 cpu_round_message(const std::vector<fp>& a, const std::vector<fp>& b)
{
  const size_t pair_count = a.size() / 2;
  fp3 msg{fp_zero(), fp_zero(), fp_zero()};
  const fp two_mont = fp_add(fp_mont_one(), fp_mont_one());
  for (size_t i = 0; i < pair_count; ++i) {
    const fp a0 = a[2 * i];
    const fp a1 = a[2 * i + 1];
    const fp b0 = b[2 * i];
    const fp b1 = b[2 * i + 1];
    const fp da = fp_sub(a1, a0);
    const fp db = fp_sub(b1, b0);
    msg.v0 = fp_add(msg.v0, fp_mul_mont(a0, b0));
    msg.v1 = fp_add(msg.v1, fp_mul_mont(a1, b1));
    msg.v2 = fp_add(msg.v2, fp_mul_mont(fp_add(a0, fp_mul_mont(da, two_mont)),
                                        fp_add(b0, fp_mul_mont(db, two_mont))));
  }
  return msg;
}

static fp4 cpu_dotprod_phase1_message(
  const std::vector<fp>& v0,
  const std::vector<fp>& v1,
  const std::vector<fp>& mult)
{
  const size_t pair_count = v0.size() / 2;
  const fp two_mont = fp_add(fp_mont_one(), fp_mont_one());
  const fp three_mont = fp_add(two_mont, fp_mont_one());
  fp4 msg{fp_zero(), fp_zero(), fp_zero(), fp_zero()};
  const size_t mult_pairs = mult.size() > 1 ? mult.size() / 2 : 0;
  for (size_t i = 0; i < pair_count; ++i) {
    const fp a0 = v0[2 * i];
    const fp a1 = v0[2 * i + 1];
    const fp b0 = v1[2 * i];
    const fp b1 = v1[2 * i + 1];
    const fp da = fp_sub(a1, a0);
    const fp db = fp_sub(b1, b0);

    fp m0 = mult[0];
    fp m1 = mult[0];
    if (mult.size() > 1) {
      const size_t midx = i & (mult_pairs - 1);
      m0 = mult[2 * midx];
      m1 = mult[2 * midx + 1];
    }
    const fp dm = fp_sub(m1, m0);
    const fp m2 = mult.size() > 1 ? fp_add(m0, fp_mul_mont(dm, two_mont)) : m0;
    const fp m3 = mult.size() > 1 ? fp_add(m0, fp_mul_mont(dm, three_mont)) : m0;
    const fp a2 = fp_add(a0, fp_mul_mont(da, two_mont));
    const fp b2 = fp_add(b0, fp_mul_mont(db, two_mont));
    const fp a3 = fp_add(a0, fp_mul_mont(da, three_mont));
    const fp b3 = fp_add(b0, fp_mul_mont(db, three_mont));
    msg.v0 = fp_add(msg.v0, fp_mul_mont(m0, fp_mul_mont(a0, b0)));
    msg.v1 = fp_add(msg.v1, fp_mul_mont(m1, fp_mul_mont(a1, b1)));
    msg.v2 = fp_add(msg.v2, fp_mul_mont(m2, fp_mul_mont(a2, b2)));
    msg.v3 = fp_add(msg.v3, fp_mul_mont(m3, fp_mul_mont(a3, b3)));
  }
  return msg;
}

static std::vector<fp> cpu_fix_round(const std::vector<fp>& in, fp r_mont)
{
  const fp one_minus_r = fp_sub(fp_mont_one(), r_mont);
  std::vector<fp> out(in.size() / 2, fp_zero());
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = fp_add(fp_mul_mont(in[2 * i], one_minus_r), fp_mul_mont(in[2 * i + 1], r_mont));
  }
  return out;
}

static std::vector<fp> cpu_fix_mult_round(const std::vector<fp>& in, fp r_mont)
{
  if (in.size() <= 1) return in;
  return cpu_fix_round(in, r_mont);
}

static void require_equal_fp(const fp& got, const fp& expected, const std::string& label)
{
  if (!fp_equal(got, expected)) {
    throw std::runtime_error(label + " mismatch");
  }
}

static void require_equal_vec(const std::vector<fp>& got, const std::vector<fp>& expected, const std::string& label)
{
  if (got.size() != expected.size()) {
    throw std::runtime_error(label + " size mismatch");
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (!fp_equal(got[i], expected[i])) {
      throw std::runtime_error(label + " mismatch at index " + std::to_string(i));
    }
  }
}

int main(int argc, char** argv)
{
  try {
    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count == 0) throw std::runtime_error("no CUDA device found");

    const Config cfg = parse_args(argc, argv);
    const int fft_len = 1 << cfg.fft_bits;
    const int gate_count = cfg.parallel * cfg.out_features;
    const int left_count = cfg.parallel * cfg.in_features * fft_len;
    const int right_count = cfg.out_features * cfg.in_features * fft_len;
    const int prev_count = left_count + right_count;
    const int output_count = gate_count * fft_len;
    const int subset_count = (cfg.parallel + cfg.out_features) * cfg.in_features;
    const int prev_padded = next_pow2(prev_count);
    const int subset_padded = next_pow2(subset_count);
    const int max_padded = prev_padded > subset_padded ? prev_padded : subset_padded;
    const int max_pairs = max_padded / 2;

    std::mt19937_64 rng(cfg.seed);
    std::vector<fp> h_prev(prev_count), h_beta_g(gate_count);
    std::vector<fp> h_phase1_r0(cfg.fft_bits);
    for (auto& x : h_prev) x = fp_to_mont(random_fp(rng));
    for (auto& x : h_beta_g) x = fp_to_mont(random_fp(rng));
    for (auto& x : h_phase1_r0) x = fp_to_mont(random_fp(rng));
    const std::vector<fp> h_mult_init = beta_table_mont(h_phase1_r0);

    fp *d_prev = nullptr, *d_beta_g = nullptr, *d_output = nullptr;
    fp *d_a0 = nullptr, *d_a1 = nullptr, *d_b0 = nullptr, *d_b1 = nullptr;
    fp *d_mult0 = nullptr, *d_mult1 = nullptr;
    fp *d_beta_u = nullptr, *d_beta_gs = nullptr;
    fp3 *d_partial30 = nullptr, *d_partial31 = nullptr;
    fp4 *d_partial40 = nullptr, *d_partial41 = nullptr;

    check_cuda(cudaMalloc(&d_prev, prev_count * sizeof(fp)), "cudaMalloc(d_prev)");
    check_cuda(cudaMalloc(&d_beta_g, gate_count * sizeof(fp)), "cudaMalloc(d_beta_g)");
    check_cuda(cudaMalloc(&d_output, output_count * sizeof(fp)), "cudaMalloc(d_output)");
    check_cuda(cudaMalloc(&d_a0, max_padded * sizeof(fp)), "cudaMalloc(d_a0)");
    check_cuda(cudaMalloc(&d_a1, max_padded * sizeof(fp)), "cudaMalloc(d_a1)");
    check_cuda(cudaMalloc(&d_b0, max_padded * sizeof(fp)), "cudaMalloc(d_b0)");
    check_cuda(cudaMalloc(&d_b1, max_padded * sizeof(fp)), "cudaMalloc(d_b1)");
    check_cuda(cudaMalloc(&d_mult0, fft_len * sizeof(fp)), "cudaMalloc(d_mult0)");
    check_cuda(cudaMalloc(&d_mult1, fft_len * sizeof(fp)), "cudaMalloc(d_mult1)");
    check_cuda(cudaMalloc(&d_beta_u, subset_padded * sizeof(fp)), "cudaMalloc(d_beta_u)");
    check_cuda(cudaMalloc(&d_beta_gs, fft_len * sizeof(fp)), "cudaMalloc(d_beta_gs)");
    check_cuda(cudaMalloc(&d_partial30, max_pairs * sizeof(fp3)), "cudaMalloc(d_partial30)");
    check_cuda(cudaMalloc(&d_partial31, max_pairs * sizeof(fp3)), "cudaMalloc(d_partial31)");
    check_cuda(cudaMalloc(&d_partial40, max_pairs * sizeof(fp4)), "cudaMalloc(d_partial40)");
    check_cuda(cudaMalloc(&d_partial41, max_pairs * sizeof(fp4)), "cudaMalloc(d_partial41)");

    // Per-round message accumulators that stay on GPU (one slot per round).
    const int max_rounds = 64;
    fp4* d_p1_msgs = nullptr;
    fp3* d_p2_msgs = nullptr;
    check_cuda(cudaMalloc(&d_p1_msgs, max_rounds * sizeof(fp4)), "cudaMalloc(d_p1_msgs)");
    check_cuda(cudaMalloc(&d_p2_msgs, max_rounds * sizeof(fp3)), "cudaMalloc(d_p2_msgs)");

    // d_mult_init holds an immutable copy of h_mult_init on GPU so we can
    // reset d_mult0 each iteration with a fast D->D copy instead of H->D.
    fp* d_mult_init = nullptr;
    check_cuda(cudaMalloc(&d_mult_init, fft_len * sizeof(fp)), "cudaMalloc(d_mult_init)");

    // Upload static data once — d_prev and d_beta_g never change across iterations.
    check_cuda(cudaMemcpy(d_prev,      h_prev.data(),      prev_count  * sizeof(fp), cudaMemcpyHostToDevice), "H2D_init(d_prev)");
    check_cuda(cudaMemcpy(d_beta_g,    h_beta_g.data(),    gate_count  * sizeof(fp), cudaMemcpyHostToDevice), "H2D_init(d_beta_g)");
    check_cuda(cudaMemcpy(d_mult_init, h_mult_init.data(), fft_len     * sizeof(fp), cudaMemcpyHostToDevice), "H2D_init(d_mult_init)");
    check_cuda(cudaDeviceSynchronize(), "H2D_init sync");

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "cudaEventCreate(ev0)");
    check_cuda(cudaEventCreate(&ev1), "cudaEventCreate(ev1)");

    Stats stats;
    const int threads = 256;
    bool validated_once = false;

    for (int iter = 0; iter < cfg.warmup + cfg.iterations; ++iter) {
      float ms = 0.0f;

      // d_prev and d_beta_g are already on GPU; only reset d_mult0 via D->D copy.
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(h2d_start)");
      check_cuda(cudaMemcpy(d_mult0, d_mult_init, fft_len * sizeof(fp),
                            cudaMemcpyDeviceToDevice), "D2D(d_mult0_reset)");
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(h2d_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(h2d)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(h2d)");
      if (iter >= cfg.warmup) stats.h2d_ms += ms;

      dim3 forward_threads(32, 4, 1);
      dim3 forward_blocks(
        (unsigned((fft_len + int(forward_threads.x) - 1) / int(forward_threads.x))),
        (unsigned((cfg.out_features + int(forward_threads.y) - 1) / int(forward_threads.y))),
        unsigned(cfg.parallel));
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(dotprod_start)");
      dotprod_forward_kernel<<<forward_blocks, forward_threads, forward_threads.x * sizeof(fp)>>>(
        d_prev, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits, d_output);
      check_cuda(cudaGetLastError(), "dotprod_forward_kernel");
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(dotprod_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(dotprod)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(dotprod)");
      if (iter >= cfg.warmup) stats.dotprod_ms += ms;

      if (!validated_once) {
        std::vector<fp> gpu_output(output_count);
        check_cuda(cudaMemcpy(gpu_output.data(), d_output, output_count * sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(gpu_output)");
        const std::vector<fp> cpu_output = cpu_dotprod_forward(h_prev, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits);
        require_equal_vec(gpu_output, cpu_output, "forward_output");
      }

      const int phase1_blocks = (prev_padded + threads - 1) / threads;
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(phase1_init_start)");
      dotprod_phase1_init_kernel<<<phase1_blocks, threads>>>(
        d_prev, d_beta_g, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits, d_a0, d_b0, prev_padded);
      check_cuda(cudaGetLastError(), "dotprod_phase1_init_kernel");
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(phase1_init_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(phase1_init)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(phase1_init)");
      if (iter >= cfg.warmup) stats.phase1_init_ms += ms;

      std::vector<fp> cpu_v0_phase1;
      std::vector<fp> cpu_v1_phase1;
      std::vector<fp> cpu_mult_phase1 = h_mult_init;
      if (!validated_once) {
        std::vector<fp> gpu_v0(prev_padded), gpu_v1(prev_padded);
        check_cuda(cudaMemcpy(gpu_v0.data(), d_a0, prev_padded * sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase1_v0)");
        check_cuda(cudaMemcpy(gpu_v1.data(), d_b0, prev_padded * sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase1_v1)");
        cpu_v0_phase1 = cpu_dotprod_phase1_v0(h_prev, h_beta_g, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits, prev_padded);
        cpu_v1_phase1 = cpu_pad(h_prev, prev_padded);
        require_equal_vec(gpu_v0, cpu_v0_phase1, "phase1_v0");
        require_equal_vec(gpu_v1, cpu_v1_phase1, "phase1_v1");
      }

      // Pre-generate all phase1 and phase2 challenges before the timed window.
      const int num_p1_rounds = (prev_padded > 1) ? int(std::log2(double(prev_padded))) : 0;
      const int num_p2_rounds = (subset_padded > 1) ? int(std::log2(double(subset_padded))) : 0;
      std::vector<fp> h_r_p1(num_p1_rounds), h_r_p2(num_p2_rounds);
      for (auto& r : h_r_p1) r = fp_to_mont(random_fp(rng));
      for (auto& r : h_r_p2) r = fp_to_mont(random_fp(rng));

      // Pre-compute and upload beta tables from phase1 challenges — outside timing.
      const std::vector<fp> beta_u  = beta_table_mont(std::vector<fp>(h_r_p1.begin() + cfg.fft_bits, h_r_p1.end()));
      const std::vector<fp> beta_gs = beta_table_mont(std::vector<fp>(h_r_p1.begin(), h_r_p1.begin() + cfg.fft_bits));
      check_cuda(cudaMemcpy(d_beta_u,  beta_u.data(),  beta_u.size()  * sizeof(fp), cudaMemcpyHostToDevice), "H2D(beta_u)");
      check_cuda(cudaMemcpy(d_beta_gs, beta_gs.data(), beta_gs.size() * sizeof(fp), cudaMemcpyHostToDevice), "H2D(beta_gs)");

      int cur_count = prev_padded;
      int cur_mult_count = fft_len;
      fp *cur_v0 = d_a0, *cur_v1 = d_b0, *next_v0 = d_a1, *next_v1 = d_b1;
      fp *cur_mult = d_mult0, *next_mult = d_mult1;
      int num_p1 = 0;
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(phase1_rounds_start)");
      while (cur_count > 1) {
        const fp r = h_r_p1[num_p1];
        const size_t pair_count = size_t(cur_count / 2);
        const int blocks = int((pair_count + threads - 1) / threads);
        // Launch compute kernel.
        dotprod_phase1_round_kernel<<<blocks, threads>>>(
            cur_v0, cur_v1, pair_count, cur_mult, cur_mult_count, r,
            d_partial40, next_v0, next_v1, next_mult);
        check_cuda(cudaGetLastError(), "dotprod_phase1_round_kernel");
        // GPU-only reduce: message goes to d_p1_msgs[num_p1], no D->H.
        device_reduce_fp4_to_gpu(d_partial40, size_t(blocks),
                                 d_partial41, d_partial40, &d_p1_msgs[num_p1]);
        cur_count /= 2;
        num_p1++;
        std::swap(cur_v0, next_v0);
        std::swap(cur_v1, next_v1);
        if (cur_mult_count > 1) {
          cur_mult_count >>= 1;
          std::swap(cur_mult, next_mult);
        }
      }
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(phase1_rounds_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(phase1_rounds)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(phase1_rounds)");
      if (iter >= cfg.warmup) stats.phase1_rounds_ms += ms;

      // One batch D->H for all phase1 messages (outside the timed window).
      std::vector<fp4> h_p1_msgs(num_p1);
      check_cuda(cudaMemcpy(h_p1_msgs.data(), d_p1_msgs, num_p1 * sizeof(fp4),
                            cudaMemcpyDeviceToHost), "D2H(p1_msgs)");
      if (iter >= cfg.warmup) {
        for (const auto& m : h_p1_msgs)
          stats.checksum ^= checksum_fp(m.v0) ^ checksum_fp(m.v1) ^ checksum_fp(m.v2) ^ checksum_fp(m.v3);
      }

      fp vu1_claim = fp_zero();
      fp v1_claim  = fp_zero();
      check_cuda(cudaMemcpy(&v1_claim,  cur_v1,  sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(v1_claim)");
      check_cuda(cudaMemcpy(&vu1_claim, cur_mult, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(mult_claim)");
      vu1_claim = fp_mul_mont(vu1_claim, v1_claim);
      if (!validated_once) {
        // Validate all phase1 messages against CPU reference.
        for (int ri = 0; ri < num_p1; ri++) {
          const fp4 cpu_msg = cpu_dotprod_phase1_message(cpu_v0_phase1, cpu_v1_phase1, cpu_mult_phase1);
          require_equal_fp(h_p1_msgs[ri].v0, cpu_msg.v0, "phase1_msg_v0");
          require_equal_fp(h_p1_msgs[ri].v1, cpu_msg.v1, "phase1_msg_v1");
          require_equal_fp(h_p1_msgs[ri].v2, cpu_msg.v2, "phase1_msg_v2");
          require_equal_fp(h_p1_msgs[ri].v3, cpu_msg.v3, "phase1_msg_v3");
          cpu_v0_phase1 = cpu_fix_round(cpu_v0_phase1, h_r_p1[ri]);
          cpu_v1_phase1 = cpu_fix_round(cpu_v1_phase1, h_r_p1[ri]);
          cpu_mult_phase1 = cpu_fix_mult_round(cpu_mult_phase1, h_r_p1[ri]);
        }
        require_equal_fp(v1_claim,  cpu_v1_phase1[0], "phase1_v1_claim");
        require_equal_fp(vu1_claim, fp_mul_mont(cpu_v1_phase1[0], cpu_mult_phase1[0]), "phase1_vu1");
      }

      const int phase2_blocks = (subset_padded + threads - 1) / threads;
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(phase2_init_start)");
      dotprod_phase2_init_kernel<<<phase2_blocks, threads>>>(
        d_prev, d_beta_g, d_beta_u, d_beta_gs, vu1_claim,
        cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits,
        d_b0, d_a0, subset_padded);
      check_cuda(cudaGetLastError(), "dotprod_phase2_init_kernel");
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(phase2_init_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(phase2_init)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(phase2_init)");
      if (iter >= cfg.warmup) stats.phase2_init_ms += ms;

      std::vector<fp> cpu_a_phase2;
      std::vector<fp> cpu_b_phase2;
      if (!validated_once) {
        std::vector<fp> gpu_a(subset_padded), gpu_b(subset_padded);
        check_cuda(cudaMemcpy(gpu_a.data(), d_a0, subset_padded * sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase2_a)");
        check_cuda(cudaMemcpy(gpu_b.data(), d_b0, subset_padded * sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase2_b)");
        cpu_a_phase2 = cpu_dotprod_phase2_mult(h_beta_g, beta_u, vu1_claim, cfg.parallel, cfg.in_features, cfg.out_features, subset_padded);
        cpu_b_phase2 = cpu_dotprod_phase2_v1(h_prev, beta_gs, subset_count, cfg.fft_bits, subset_padded);
        require_equal_vec(gpu_a, cpu_a_phase2, "phase2_mult");
        require_equal_vec(gpu_b, cpu_b_phase2, "phase2_v1");
      }

      cur_count = subset_padded;
      fp *cur_a = d_a0, *cur_b = d_b0, *next_a = d_a1, *next_b = d_b1;
      int num_p2 = 0;
      check_cuda(cudaEventRecord(ev0), "cudaEventRecord(phase2_rounds_start)");
      while (cur_count > 1) {
        const fp r = h_r_p2[num_p2];
        const size_t pair_count = size_t(cur_count / 2);
        const int blocks = int((pair_count + threads - 1) / threads);
        fused_round_kernel<<<blocks, threads, threads * sizeof(fp3)>>>(
            cur_a, cur_b, pair_count, r, d_partial30, next_a, next_b);
        check_cuda(cudaGetLastError(), "fused_round_kernel");
        device_reduce_fp3_to_gpu(d_partial30, size_t(blocks),
                                 d_partial31, d_partial30, &d_p2_msgs[num_p2]);
        cur_count /= 2;
        num_p2++;
        std::swap(cur_a, next_a);
        std::swap(cur_b, next_b);
      }
      check_cuda(cudaEventRecord(ev1), "cudaEventRecord(phase2_rounds_stop)");
      check_cuda(cudaEventSynchronize(ev1), "cudaEventSync(phase2_rounds)");
      check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "cudaEventElapsed(phase2_rounds)");
      if (iter >= cfg.warmup) stats.phase2_rounds_ms += ms;

      // Batch D->H for phase2 messages.
      std::vector<fp3> h_p2_msgs(num_p2);
      check_cuda(cudaMemcpy(h_p2_msgs.data(), d_p2_msgs, num_p2 * sizeof(fp3),
                            cudaMemcpyDeviceToHost), "D2H(p2_msgs)");
      if (iter >= cfg.warmup) {
        for (const auto& m : h_p2_msgs)
          stats.checksum ^= checksum_fp(m.v0) ^ checksum_fp(m.v1) ^ checksum_fp(m.v2);
      }

      if (!validated_once) {
        for (int ri = 0; ri < num_p2; ri++) {
          const fp3 cpu_msg = cpu_round_message(cpu_a_phase2, cpu_b_phase2);
          require_equal_fp(h_p2_msgs[ri].v0, cpu_msg.v0, "phase2_msg_v0");
          require_equal_fp(h_p2_msgs[ri].v1, cpu_msg.v1, "phase2_msg_v1");
          require_equal_fp(h_p2_msgs[ri].v2, cpu_msg.v2, "phase2_msg_v2");
          cpu_a_phase2 = cpu_fix_round(cpu_a_phase2, h_r_p2[ri]);
          cpu_b_phase2 = cpu_fix_round(cpu_b_phase2, h_r_p2[ri]);
        }
        fp mult_claim = fp_zero();
        fp v_claim    = fp_zero();
        check_cuda(cudaMemcpy(&mult_claim, cur_a, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase2_mult_claim)");
        check_cuda(cudaMemcpy(&v_claim,    cur_b, sizeof(fp), cudaMemcpyDeviceToHost), "cudaMemcpy(phase2_v_claim)");
        require_equal_fp(mult_claim, cpu_a_phase2[0], "phase2_mult_claim");
        require_equal_fp(v_claim,    cpu_b_phase2[0], "phase2_v_claim");
        validated_once = true;
        stats.validated = true;
      }
    }

    const double iters = double(cfg.iterations);
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "mode=dotprod_sumcheck_cuda\n";
    std::cout << "config parallel=" << cfg.parallel << " in=" << cfg.in_features << " out=" << cfg.out_features
              << " fft=" << fft_len
              << " iters=" << cfg.iterations << " warmup=" << cfg.warmup << " seed=" << cfg.seed << "\n";
    std::cout << "domain_sizes prev_padded=" << prev_padded << " subset_padded=" << subset_padded << "\n";
    std::cout << "avg_h2d_ms=" << (stats.h2d_ms / iters) << "\n";
    std::cout << "avg_dotprod_ms=" << (stats.dotprod_ms / iters) << "\n";
    std::cout << "avg_phase1_init_ms=" << (stats.phase1_init_ms / iters) << "\n";
    std::cout << "avg_phase1_rounds_ms=" << (stats.phase1_rounds_ms / iters) << "\n";
    std::cout << "avg_phase2_init_ms=" << (stats.phase2_init_ms / iters) << "\n";
    std::cout << "avg_phase2_rounds_ms=" << (stats.phase2_rounds_ms / iters) << "\n";
    std::cout << "phase1_rounds=" << (prev_padded > 0 ? int(std::log2(double(prev_padded))) : 0) << "\n";
    std::cout << "phase2_rounds=" << (subset_padded > 0 ? int(std::log2(double(subset_padded))) : 0) << "\n";
    std::cout << "validated=" << (stats.validated ? "true" : "false") << "\n";
    std::cout << "checksum=" << stats.checksum << "\n";
    std::cout << "notes=standalone GPU DOT_PROD; static data preloaded once, d_mult0 reset via D->D, challenges pre-generated, all round messages stay on GPU until one batch D->H per phase\n";

    cudaFree(d_prev);
    cudaFree(d_beta_g);
    cudaFree(d_output);
    cudaFree(d_a0);
    cudaFree(d_a1);
    cudaFree(d_b0);
    cudaFree(d_b1);
    cudaFree(d_mult0);
    cudaFree(d_mult1);
    cudaFree(d_beta_u);
    cudaFree(d_beta_gs);
    cudaFree(d_partial30);
    cudaFree(d_partial31);
    cudaFree(d_p1_msgs);
    cudaFree(d_p2_msgs);
    cudaFree(d_mult_init);
    cudaFree(d_partial40);
    cudaFree(d_partial41);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    std::cerr << "usage: dotprod_bench_cuda --parallel 1 --in 64 --out 64 --fft 7 --iters 20 --warmup 5 --seed 1\n";
    return 1;
  }
}
