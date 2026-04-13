// mle_sumcheck.cu
// GPU ML sumcheck prover for BLS12-381 Fr
// Protocol: 2 products x 3 multiplicands, degree = 3
// Reference: sumcheck-rs/src/ml_sumcheck/protocol/prover.rs

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>
#include <array>
#include <cstring>

#define HD __host__ __device__ __forceinline__

// ============================================================
// Compile-time constants
// ============================================================
#define NUM_PRODUCTS 2
#define MULT         3
#define MAX_DEG_P1   4   // MULT + 1 = degree + 1

// ============================================================
// Field element: BLS12-381 Fr (canonical 4x64 limbs)
// ============================================================
struct fp {
  uint64_t limb[4];
};

// ============================================================
// Field arithmetic (verbatim from sumcheck.cu lines 56-265)
// ============================================================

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

static void append_u64_le(std::vector<uint8_t>& out, uint64_t x)
{
  for (int i = 0; i < 8; i++) out.push_back((uint8_t)(x >> (8 * i)));
}

static uint64_t load_u64_le(const uint8_t* in)
{
  uint64_t x = 0;
  for (int i = 0; i < 8; i++) x |= (uint64_t)in[i] << (8 * i);
  return x;
}

static void append_fp_uncompressed(std::vector<uint8_t>& out, const fp& x)
{
  append_u64_le(out, x.limb[0]);
  append_u64_le(out, x.limb[1]);
  append_u64_le(out, x.limb[2]);
  append_u64_le(out, x.limb[3]);
}

static uint64_t rotr64(uint64_t x, unsigned n)
{
  return (x >> n) | (x << (64 - n));
}

class Blake2b512 {
 public:
  Blake2b512()
  {
    reset();
  }

  void reset()
  {
    static const uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };
    for (int i = 0; i < 8; i++) h_[i] = IV[i];
    h_[0] ^= 0x01010040ULL;
    t_[0] = 0;
    t_[1] = 0;
    f_[0] = 0;
    f_[1] = 0;
    buflen_ = 0;
    std::memset(buf_, 0, sizeof(buf_));
  }

  void update(const uint8_t* in, size_t inlen)
  {
    if (inlen == 0) return;

    size_t left = buflen_;
    size_t fill = 128 - left;

    if (left && inlen > fill) {
      std::memcpy(buf_ + left, in, fill);
      buflen_ += fill;
      increment_counter(128);
      compress(buf_, false);
      buflen_ = 0;
      in += fill;
      inlen -= fill;
      left = 0;
    }

    while (inlen > 128) {
      increment_counter(128);
      compress(in, false);
      in += 128;
      inlen -= 128;
    }

    std::memcpy(buf_ + left, in, inlen);
    buflen_ = left + inlen;
  }

  void finalize(uint8_t out[64]) const
  {
    Blake2b512 st = *this;
    st.increment_counter((uint64_t)st.buflen_);
    st.f_[0] = ~0ULL;
    std::memset(st.buf_ + st.buflen_, 0, 128 - st.buflen_);
    st.compress(st.buf_, true);
    for (int i = 0; i < 8; i++) {
      for (int j = 0; j < 8; j++) out[i * 8 + j] = (uint8_t)(st.h_[i] >> (8 * j));
    }
  }

 private:
  void increment_counter(uint64_t inc)
  {
    t_[0] += inc;
    if (t_[0] < inc) t_[1]++;
  }

  static uint64_t load64_local(const uint8_t* src)
  {
    return load_u64_le(src);
  }

  void compress(const uint8_t block[128], bool)
  {
    static const uint8_t SIGMA[12][16] = {
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
        {14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3 },
        {11, 8,12, 0, 5, 2,15,13,10,14, 3, 6, 7, 1, 9, 4 },
        { 7, 9, 3, 1,13,12,11,14, 2, 6, 5,10, 4, 0,15, 8 },
        { 9, 0, 5, 7, 2, 4,10,15,14, 1,11,12, 6, 8, 3,13 },
        { 2,12, 6,10, 0,11, 8, 3, 4,13, 7, 5,15,14, 1, 9 },
        {12, 5, 1,15,14,13, 4,10, 0, 7, 6, 3, 9, 2, 8,11 },
        {13,11, 7,14,12, 1, 3, 9, 5, 0,15, 4, 8, 6, 2,10 },
        { 6,15,14, 9,11, 3, 0, 8,12, 2,13, 7, 1, 4,10, 5 },
        {10, 2, 8, 4, 7, 6, 1, 5,15,11, 9,14, 3,12,13, 0 },
        { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15 },
        {14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3 },
    };
    static const uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL,
        0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
        0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
    };

    uint64_t m[16];
    uint64_t v[16];
    for (int i = 0; i < 16; i++) m[i] = load64_local(block + i * 8);
    for (int i = 0; i < 8; i++) v[i] = h_[i];
    for (int i = 0; i < 8; i++) v[i + 8] = IV[i];
    v[12] ^= t_[0];
    v[13] ^= t_[1];
    v[14] ^= f_[0];
    v[15] ^= f_[1];

#define G(a, b, c, d, x, y)              \
    do {                                 \
      a = a + b + (x);                   \
      d = rotr64(d ^ a, 32);             \
      c = c + d;                         \
      b = rotr64(b ^ c, 24);             \
      a = a + b + (y);                   \
      d = rotr64(d ^ a, 16);             \
      c = c + d;                         \
      b = rotr64(b ^ c, 63);             \
    } while (0)

#define ROUND(r) \
    do { \
      G(v[0], v[4], v[8],  v[12], m[SIGMA[r][0]],  m[SIGMA[r][1]]); \
      G(v[1], v[5], v[9],  v[13], m[SIGMA[r][2]],  m[SIGMA[r][3]]); \
      G(v[2], v[6], v[10], v[14], m[SIGMA[r][4]],  m[SIGMA[r][5]]); \
      G(v[3], v[7], v[11], v[15], m[SIGMA[r][6]],  m[SIGMA[r][7]]); \
      G(v[0], v[5], v[10], v[15], m[SIGMA[r][8]],  m[SIGMA[r][9]]); \
      G(v[1], v[6], v[11], v[12], m[SIGMA[r][10]], m[SIGMA[r][11]]); \
      G(v[2], v[7], v[8],  v[13], m[SIGMA[r][12]], m[SIGMA[r][13]]); \
      G(v[3], v[4], v[9],  v[14], m[SIGMA[r][14]], m[SIGMA[r][15]]); \
    } while (0)

    for (int r = 0; r < 12; r++) ROUND(r);

#undef ROUND
#undef G

    for (int i = 0; i < 8; i++) h_[i] ^= v[i] ^ v[i + 8];
  }

  uint64_t h_[8];
  uint64_t t_[2];
  uint64_t f_[2];
  uint8_t buf_[128];
  size_t buflen_;
};

class Blake2b512Rng {
 public:
  Blake2b512Rng()
      : current_digest_()
  {}

  Blake2b512Rng(const Blake2b512Rng&) = delete;
  Blake2b512Rng& operator=(const Blake2b512Rng&) = delete;

  void feed_bytes(const uint8_t* data, size_t len)
  {
    current_digest_.update(data, len);
  }

  void feed_polynomial_info(uint64_t max_multiplicands, uint64_t num_variables)
  {
    std::vector<uint8_t> buf;
    buf.reserve(16);
    append_u64_le(buf, max_multiplicands);
    append_u64_le(buf, num_variables);
    feed_bytes(buf.data(), buf.size());
  }

  void feed_prover_msg(const std::array<fp, MAX_DEG_P1>& msg, uint64_t len)
  {
    std::vector<uint8_t> buf;
    buf.reserve(8 + len * 32);
    append_u64_le(buf, len);
    for (uint64_t i = 0; i < len; i++) append_fp_uncompressed(buf, msg[(size_t)i]);
    feed_bytes(buf.data(), buf.size());
  }

  void fill_bytes(uint8_t* dest, size_t len)
  {
    size_t ptr = 0;
    while (ptr < len) {
      uint8_t output[64];
      Blake2b512 digest = current_digest_;
      digest.finalize(output);
      size_t take = std::min(len - ptr, (size_t)64);
      std::memcpy(dest + ptr, output, take);
      ptr += take;
      feed_bytes(output, sizeof(output));
    }
  }

  fp sample_fp()
  {
    const fp mod = fp_modulus();
    uint8_t buf[32];
    while (true) {
      fill_bytes(buf, sizeof(buf));
      fp candidate = limbs_to_fp(
          load_u64_le(buf + 0),
          load_u64_le(buf + 8),
          load_u64_le(buf + 16),
          load_u64_le(buf + 24));
      if (fp_cmp(candidate, mod) < 0) return candidate;
    }
  }

 private:
  Blake2b512 current_digest_;
};

// ============================================================
// GPU Kernels
// ============================================================

// fix_variables_kernel:
// Each thread handles one (mle, b) pair.
// thread idx = mle * half_size + b
// out[mle*out_stride + b] = lo + r*(hi - lo)
//   where lo = in[mle*in_stride + 2b], hi = in[mle*in_stride + 2b+1]
// Separate in/out buffers avoid write-read races between threads.
__global__ void fix_variables_kernel(const fp* in_tables, fp* out_tables,
                                      int num_mle,
                                      int in_stride, int out_stride,
                                      int half_size, fp r)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = num_mle * half_size;
  if (idx >= total) return;

  int mle = idx / half_size;
  int b   = idx % half_size;

  const fp* src = in_tables  + (long long)mle * in_stride;
  fp*       dst = out_tables + (long long)mle * out_stride;
  fp lo = src[2 * b];
  fp hi = src[2 * b + 1];
  fp diff = fp_sub(hi, lo);
  fp step = fp_mul_mont(r, diff);
  dst[b] = fp_add(lo, step);
}

// sum_genkernel:
// One thread per b in 0..half_size
// For each product p: product[t=0..degree] = coeff_p
//   For each mle m in product p:
//     start = table[prod_mle[p*max_mult+m] * table_stride + 2b]
//     step  = table[...][2b+1] - start
//     for t in 0..degree+1: product[t] *= start; start += step
//   contrib[t] += product[t]
// Shared-mem tree reduction, writes block_sums[blockIdx.x * (degree+1) + t]
__global__ void sum_gen_kernel(const fp* tables, int table_stride, int half_size,
                                const int* prod_mle, const fp* coeffs,
                                int num_products, int max_mult, int degree,
                                fp* block_sums)
{
  extern __shared__ fp shmem[];
  // shmem layout: (degree+1) * blockDim.x fp elements
  // index: shmem[t * blockDim.x + tid]

  int tid = threadIdx.x;
  int b   = blockIdx.x * blockDim.x + tid;

  // Each thread accumulates into contrib[MAX_DEG_P1]
  fp contrib[MAX_DEG_P1];
  fp product[MAX_DEG_P1];

  for (int t = 0; t < MAX_DEG_P1; t++) contrib[t] = fp_zero();

  if (b < half_size) {
    for (int p = 0; p < num_products; p++) {
      // initialize product to coeff_p
      for (int t = 0; t < MAX_DEG_P1; t++) product[t] = coeffs[p];

      for (int m = 0; m < max_mult; m++) {
        int mle_idx = prod_mle[p * max_mult + m];
        const fp* base = tables + (long long)mle_idx * table_stride;
        fp start = base[2 * b];
        fp step  = fp_sub(base[2 * b + 1], start);

        for (int t = 0; t < MAX_DEG_P1; t++) {
          product[t] = fp_mul_mont(product[t], start);
          start = fp_add(start, step);
        }
      }

      for (int t = 0; t < MAX_DEG_P1; t++) {
        contrib[t] = fp_add(contrib[t], product[t]);
      }
    }
  }

  // Store in shared memory
  for (int t = 0; t < MAX_DEG_P1; t++) {
    shmem[t * blockDim.x + tid] = contrib[t];
  }
  __syncthreads();

  // Tree reduction within block
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int t = 0; t < MAX_DEG_P1; t++) {
        shmem[t * blockDim.x + tid] = fp_add(shmem[t * blockDim.x + tid],
                                              shmem[t * blockDim.x + tid + stride]);
      }
    }
    __syncthreads();
  }

  // Thread 0 writes block result
  if (tid == 0) {
    for (int t = 0; t < MAX_DEG_P1; t++) {
      block_sums[blockIdx.x * MAX_DEG_P1 + t] = shmem[t * blockDim.x];
    }
  }
}

// ============================================================
// Random field element generation
// ============================================================
fp random_fp(std::mt19937_64& rng)
{
  fp mod = fp_modulus();
  while (true) {
    fp candidate;
    candidate.limb[0] = rng();
    candidate.limb[1] = rng();
    candidate.limb[2] = rng();
    candidate.limb[3] = rng();
    // Rejection sampling: accept if candidate < modulus
    if (fp_cmp(candidate, mod) < 0) {
      return candidate;
    }
  }
}

// ============================================================
// CPU Reference (mirror of Rust prover.rs)
// ============================================================

// cpu_fix_variables: new[b] = table[2b] + r*(table[2b+1]-table[2b]), resize to half
void cpu_fix_variables(std::vector<fp>& tbl, const fp& r)
{
  int half = (int)tbl.size() / 2;
  for (int b = 0; b < half; b++) {
    fp lo = tbl[2 * b];
    fp hi = tbl[2 * b + 1];
    fp diff = fp_sub(hi, lo);
    fp step = fp_mul(r, diff);
    tbl[b] = fp_add(lo, step);
  }
  tbl.resize(half);
}

// cpu_sum_gen: returns evaluations[0..degree] inclusive (size = degree+1)
// for b in 0..size/2: for each product: product[t=0..d] = coeff; per-mle step trick; sum
std::vector<fp> cpu_sum_gen(const std::vector<std::vector<fp>>& tables,
                             const int prod_mle[NUM_PRODUCTS][MULT],
                             const fp coeffs[NUM_PRODUCTS],
                             int degree)
{
  int half_size = (int)tables[0].size() / 2;
  std::vector<fp> products_sum(degree + 1, fp_zero());
  std::vector<fp> product(degree + 1);

  for (int b = 0; b < half_size; b++) {
    for (int p = 0; p < NUM_PRODUCTS; p++) {
      // initialize product to coeff
      for (int t = 0; t <= degree; t++) product[t] = coeffs[p];

      for (int m = 0; m < MULT; m++) {
        int mle_idx = prod_mle[p][m];
        fp start = tables[mle_idx][2 * b];
        fp step  = fp_sub(tables[mle_idx][2 * b + 1], start);

        for (int t = 0; t <= degree; t++) {
          product[t] = fp_mul(product[t], start);
          start = fp_add(start, step);
        }
      }

      for (int t = 0; t <= degree; t++) {
        products_sum[t] = fp_add(products_sum[t], product[t]);
      }
    }
  }

  return products_sum;
}

static std::array<fp, MAX_DEG_P1> vec_to_msg(const std::vector<fp>& evals, int degree)
{
  std::array<fp, MAX_DEG_P1> msg;
  for (int t = 0; t < MAX_DEG_P1; t++) msg[t] = fp_zero();
  for (int t = 0; t <= degree; t++) msg[t] = evals[(size_t)t];
  return msg;
}

std::vector<std::array<fp, MAX_DEG_P1>> cpu_prove(
    std::vector<std::vector<fp>> cpu_tables,
    const int prod_mle[NUM_PRODUCTS][MULT],
    const fp coeffs[NUM_PRODUCTS],
    const fp challenges[],
    int nv,
    int degree)
{
  std::vector<std::array<fp, MAX_DEG_P1>> cpu_proof((size_t)nv);
  for (int round = 0; round < nv; round++) {
    if (round > 0) {
      fp r = challenges[round - 1];
      for (int i = 0; i < (int)cpu_tables.size(); i++) cpu_fix_variables(cpu_tables[(size_t)i], r);
    }
    cpu_proof[(size_t)round] = vec_to_msg(cpu_sum_gen(cpu_tables, prod_mle, coeffs, degree), degree);
  }
  return cpu_proof;
}

std::vector<std::array<fp, MAX_DEG_P1>> cpu_prove_fs(
    std::vector<std::vector<fp>> cpu_tables,
    const int prod_mle[NUM_PRODUCTS][MULT],
    const fp coeffs[NUM_PRODUCTS],
    int nv,
    int degree,
    float* t_transcript_ms)
{
  auto ts0 = std::chrono::high_resolution_clock::now();
  Blake2b512Rng fs_rng;
  fs_rng.feed_polynomial_info(MULT, nv);

  std::vector<std::array<fp, MAX_DEG_P1>> cpu_proof((size_t)nv);
  for (int round = 0; round < nv; round++) {
    if (round > 0) {
      fp r = fs_rng.sample_fp();
      for (int i = 0; i < (int)cpu_tables.size(); i++) cpu_fix_variables(cpu_tables[(size_t)i], r);
    }
    cpu_proof[(size_t)round] = vec_to_msg(cpu_sum_gen(cpu_tables, prod_mle, coeffs, degree), degree);
    fs_rng.feed_prover_msg(cpu_proof[(size_t)round], (uint64_t)(degree + 1));
  }

  // Rust's prove path samples once more after the final prover message.
  (void)fs_rng.sample_fp();

  auto ts1 = std::chrono::high_resolution_clock::now();
  *t_transcript_ms =
      (float)std::chrono::duration_cast<std::chrono::microseconds>(ts1 - ts0).count() / 1000.0f;
  return cpu_proof;
}

// ============================================================
// GPU Context: persistent device memory across prove calls
// ============================================================

struct GpuContext {
  fp*       d_original;    // immutable Montgomery-form tables (source of truth)
  fp*       d_buf[2];      // ping-pong working buffers
  int*      d_prod_mle;
  fp*       d_coeffs;      // in Montgomery form
  fp*       d_block_sums;
  int       nv;
  int       num_mle;
  long long total_fp;      // num_mle * (1 << nv)
  int       max_grid;
};

// gpu_alloc: convert tables+coeffs to Montgomery form and upload once.
GpuContext* gpu_alloc(
    const std::vector<fp>& h_tables,
    const int prod_mle_flat[NUM_PRODUCTS * MULT],
    const fp coeffs[NUM_PRODUCTS],
    int nv,
    float* t_h2d_ms)
{
  const int num_mle    = 6;
  const int table_size = 1 << nv;
  const long long total_fp = (long long)num_mle * table_size;

  // Convert to Montgomery form on CPU before upload
  std::vector<fp> h_mont(total_fp);
  for (long long i = 0; i < total_fp; i++)
    h_mont[i] = fp_to_mont(h_tables[i]);

  fp coeffs_mont[NUM_PRODUCTS];
  for (int p = 0; p < NUM_PRODUCTS; p++)
    coeffs_mont[p] = fp_to_mont(coeffs[p]);

  int max_half = table_size / 2;
  int max_grid = (max_half + 127) / 128;

  GpuContext* ctx = new GpuContext();
  ctx->nv       = nv;
  ctx->num_mle  = num_mle;
  ctx->total_fp = total_fp;
  ctx->max_grid = max_grid;

  cudaMalloc(&ctx->d_original,   total_fp * sizeof(fp));
  cudaMalloc(&ctx->d_buf[0],     total_fp * sizeof(fp));
  cudaMalloc(&ctx->d_buf[1],     total_fp * sizeof(fp));
  cudaMalloc(&ctx->d_prod_mle,   NUM_PRODUCTS * MULT * sizeof(int));
  cudaMalloc(&ctx->d_coeffs,     NUM_PRODUCTS * sizeof(fp));
  cudaMalloc(&ctx->d_block_sums, (long long)max_grid * MAX_DEG_P1 * sizeof(fp));

  cudaMemcpy(ctx->d_prod_mle, prod_mle_flat, NUM_PRODUCTS * MULT * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(ctx->d_coeffs,   coeffs_mont,   NUM_PRODUCTS * sizeof(fp),         cudaMemcpyHostToDevice);

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  cudaEventRecord(ev0);
  cudaMemcpy(ctx->d_original, h_mont.data(), total_fp * sizeof(fp), cudaMemcpyHostToDevice);
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  cudaEventElapsedTime(t_h2d_ms, ev0, ev1);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  return ctx;
}

void gpu_free(GpuContext* ctx)
{
  cudaFree(ctx->d_original);
  cudaFree(ctx->d_buf[0]);
  cudaFree(ctx->d_buf[1]);
  cudaFree(ctx->d_prod_mle);
  cudaFree(ctx->d_coeffs);
  cudaFree(ctx->d_block_sums);
  delete ctx;
}

// gpu_prove: run one full prove using already-resident device tables.
// Restores d_buf[0] from d_original via fast D2D copy, then proceeds with
// Montgomery-form arithmetic. Results are converted back before returning.
std::vector<std::array<fp, MAX_DEG_P1>> gpu_prove(
    GpuContext* ctx,
    const fp challenges[],
    float* t_fix_ms,
    float* t_sum_ms,
    float* t_d2h_ms)
{
  const int nv      = ctx->nv;
  const int num_mle = ctx->num_mle;
  const int degree  = MULT;

  float fix_total = 0.f, sum_total = 0.f, d2h_total = 0.f;

  // Restore working buffer from immutable original (D2D, far faster than H2D)
  {
    cudaEvent_t fa, fb;
    cudaEventCreate(&fa);
    cudaEventCreate(&fb);
    cudaEventRecord(fa);
    cudaMemcpy(ctx->d_buf[0], ctx->d_original,
               ctx->total_fp * sizeof(fp), cudaMemcpyDeviceToDevice);
    cudaEventRecord(fb);
    cudaEventSynchronize(fb);
    float dt = 0.f;
    cudaEventElapsedTime(&dt, fa, fb);
    fix_total += dt;
    cudaEventDestroy(fa);
    cudaEventDestroy(fb);
  }

  std::vector<std::array<fp, MAX_DEG_P1>> proof(nv);

  int ping       = 0;
  int cur_stride = 1 << nv;
  int cur_size   = 1 << nv;

  for (int round = 0; round < nv; round++) {
    int half_size = cur_size / 2;

    if (round > 0) {
      // Convert challenge to Montgomery form before passing to kernel
      fp r_mont = fp_to_mont(challenges[round - 1]);
      int total_threads = num_mle * half_size;
      int block = 256;
      int grid  = (total_threads + block - 1) / block;

      cudaEvent_t fa, fb;
      cudaEventCreate(&fa);
      cudaEventCreate(&fb);
      cudaEventRecord(fa);
      fix_variables_kernel<<<grid, block>>>(
          ctx->d_buf[ping], ctx->d_buf[1 - ping],
          num_mle, cur_stride, half_size, half_size, r_mont);
      cudaEventRecord(fb);
      cudaEventSynchronize(fb);
      float dt = 0.f;
      cudaEventElapsedTime(&dt, fa, fb);
      fix_total += dt;
      cudaEventDestroy(fa);
      cudaEventDestroy(fb);

      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess)
        std::cerr << "fix_variables_kernel error round " << round << ": "
                  << cudaGetErrorString(err) << "\n";
      cudaDeviceSynchronize();

      ping       = 1 - ping;
      cur_stride = half_size;
      cur_size   = half_size;
    }

    {
      int sg_half = cur_size / 2;
      int block = 128;
      int grid  = (sg_half + block - 1) / block;
      size_t shmem_bytes = (size_t)MAX_DEG_P1 * block * sizeof(fp);

      cudaEvent_t sa, sb;
      cudaEventCreate(&sa);
      cudaEventCreate(&sb);
      cudaEventRecord(sa);
      sum_gen_kernel<<<grid, block, shmem_bytes>>>(
          ctx->d_buf[ping], cur_stride, sg_half,
          ctx->d_prod_mle, ctx->d_coeffs,
          NUM_PRODUCTS, MULT, degree, ctx->d_block_sums);
      cudaEventRecord(sb);
      cudaEventSynchronize(sb);
      float dt = 0.f;
      cudaEventElapsedTime(&dt, sa, sb);
      sum_total += dt;
      cudaEventDestroy(sa);
      cudaEventDestroy(sb);

      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess)
        std::cerr << "sum_gen_kernel error round " << round << ": "
                  << cudaGetErrorString(err) << "\n";
      cudaDeviceSynchronize();

      // D2H block sums (still in Montgomery form)
      std::vector<fp> h_block_sums((long long)grid * MAX_DEG_P1);
      cudaEvent_t da, db;
      cudaEventCreate(&da);
      cudaEventCreate(&db);
      cudaEventRecord(da);
      cudaMemcpy(h_block_sums.data(), ctx->d_block_sums,
                 (long long)grid * MAX_DEG_P1 * sizeof(fp), cudaMemcpyDeviceToHost);
      cudaEventRecord(db);
      cudaEventSynchronize(db);
      float ddt = 0.f;
      cudaEventElapsedTime(&ddt, da, db);
      d2h_total += ddt;
      cudaEventDestroy(da);
      cudaEventDestroy(db);

      // CPU reduce block sums (still in Montgomery form)
      std::array<fp, MAX_DEG_P1> msg;
      for (int t = 0; t < MAX_DEG_P1; t++) msg[t] = fp_zero();
      for (int blk = 0; blk < grid; blk++)
        for (int t = 0; t < MAX_DEG_P1; t++)
          msg[t] = fp_add(msg[t], h_block_sums[(long long)blk * MAX_DEG_P1 + t]);
      // Convert from Montgomery form before storing in proof
      for (int t = 0; t < MAX_DEG_P1; t++)
        msg[t] = fp_from_mont(msg[t]);
      proof[round] = msg;
    }
  }

  *t_fix_ms = fix_total;
  *t_sum_ms = sum_total;
  *t_d2h_ms = d2h_total;

  return proof;
}

std::vector<std::array<fp, MAX_DEG_P1>> gpu_prove_fs(
    GpuContext* ctx,
    float* t_transcript_ms,
    float* t_fix_ms,
    float* t_sum_ms,
    float* t_d2h_ms)
{
  const int nv      = ctx->nv;
  const int num_mle = ctx->num_mle;
  const int degree  = MULT;

  float fix_total = 0.f, sum_total = 0.f, d2h_total = 0.f;
  auto ts0 = std::chrono::high_resolution_clock::now();
  Blake2b512Rng fs_rng;
  fs_rng.feed_polynomial_info(MULT, nv);

  {
    cudaEvent_t fa, fb;
    cudaEventCreate(&fa);
    cudaEventCreate(&fb);
    cudaEventRecord(fa);
    cudaMemcpy(ctx->d_buf[0], ctx->d_original,
               ctx->total_fp * sizeof(fp), cudaMemcpyDeviceToDevice);
    cudaEventRecord(fb);
    cudaEventSynchronize(fb);
    float dt = 0.f;
    cudaEventElapsedTime(&dt, fa, fb);
    fix_total += dt;
    cudaEventDestroy(fa);
    cudaEventDestroy(fb);
  }

  std::vector<std::array<fp, MAX_DEG_P1>> proof((size_t)nv);

  int ping       = 0;
  int cur_stride = 1 << nv;
  int cur_size   = 1 << nv;

  for (int round = 0; round < nv; round++) {
    int half_size = cur_size / 2;

    if (round > 0) {
      fp r_mont = fp_to_mont(fs_rng.sample_fp());
      int total_threads = num_mle * half_size;
      int block = 256;
      int grid  = (total_threads + block - 1) / block;

      cudaEvent_t fa, fb;
      cudaEventCreate(&fa);
      cudaEventCreate(&fb);
      cudaEventRecord(fa);
      fix_variables_kernel<<<grid, block>>>(
          ctx->d_buf[ping], ctx->d_buf[1 - ping],
          num_mle, cur_stride, half_size, half_size, r_mont);
      cudaEventRecord(fb);
      cudaEventSynchronize(fb);
      float dt = 0.f;
      cudaEventElapsedTime(&dt, fa, fb);
      fix_total += dt;
      cudaEventDestroy(fa);
      cudaEventDestroy(fb);

      cudaError_t err = cudaGetLastError();
      if (err != cudaSuccess)
        std::cerr << "fix_variables_kernel error round " << round << ": "
                  << cudaGetErrorString(err) << "\n";
      cudaDeviceSynchronize();

      ping       = 1 - ping;
      cur_stride = half_size;
      cur_size   = half_size;
    }

    int sg_half = cur_size / 2;
    int block = 128;
    int grid  = (sg_half + block - 1) / block;
    size_t shmem_bytes = (size_t)MAX_DEG_P1 * block * sizeof(fp);

    cudaEvent_t sa, sb;
    cudaEventCreate(&sa);
    cudaEventCreate(&sb);
    cudaEventRecord(sa);
    sum_gen_kernel<<<grid, block, shmem_bytes>>>(
        ctx->d_buf[ping], cur_stride, sg_half,
        ctx->d_prod_mle, ctx->d_coeffs,
        NUM_PRODUCTS, MULT, degree, ctx->d_block_sums);
    cudaEventRecord(sb);
    cudaEventSynchronize(sb);
    float dt = 0.f;
    cudaEventElapsedTime(&dt, sa, sb);
    sum_total += dt;
    cudaEventDestroy(sa);
    cudaEventDestroy(sb);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
      std::cerr << "sum_gen_kernel error round " << round << ": "
                << cudaGetErrorString(err) << "\n";
    cudaDeviceSynchronize();

    std::vector<fp> h_block_sums((long long)grid * MAX_DEG_P1);
    cudaEvent_t da, db;
    cudaEventCreate(&da);
    cudaEventCreate(&db);
    cudaEventRecord(da);
    cudaMemcpy(h_block_sums.data(), ctx->d_block_sums,
               (long long)grid * MAX_DEG_P1 * sizeof(fp), cudaMemcpyDeviceToHost);
    cudaEventRecord(db);
    cudaEventSynchronize(db);
    float ddt = 0.f;
    cudaEventElapsedTime(&ddt, da, db);
    d2h_total += ddt;
    cudaEventDestroy(da);
    cudaEventDestroy(db);

    std::array<fp, MAX_DEG_P1> msg;
    for (int t = 0; t < MAX_DEG_P1; t++) msg[t] = fp_zero();
    for (int blk = 0; blk < grid; blk++) {
      for (int t = 0; t < MAX_DEG_P1; t++) {
        msg[(size_t)t] = fp_add(msg[(size_t)t], h_block_sums[(long long)blk * MAX_DEG_P1 + t]);
      }
    }
    for (int t = 0; t < MAX_DEG_P1; t++) msg[(size_t)t] = fp_from_mont(msg[(size_t)t]);
    proof[(size_t)round] = msg;
    fs_rng.feed_prover_msg(msg, (uint64_t)(degree + 1));
  }

  (void)fs_rng.sample_fp();
  auto ts1 = std::chrono::high_resolution_clock::now();

  *t_transcript_ms =
      (float)std::chrono::duration_cast<std::chrono::microseconds>(ts1 - ts0).count() / 1000.0f;
  *t_fix_ms = fix_total;
  *t_sum_ms = sum_total;
  *t_d2h_ms = d2h_total;

  return proof;
}

// ============================================================
// Helper: print fp as hex
// ============================================================
static void print_fp(const fp& v)
{
  printf("%016llx_%016llx_%016llx_%016llx",
         (unsigned long long)v.limb[3],
         (unsigned long long)v.limb[2],
         (unsigned long long)v.limb[1],
         (unsigned long long)v.limb[0]);
}

// ============================================================
// Correctness check (nv=10)
// ============================================================
static void correctness_check(int nv)
{
  printf("\n=== Correctness Check (nv=%d) ===\n", nv);

  const int num_mle = 6;
  const int degree  = MULT;

  // prod_mle: product 0 -> MLEs [0,1,2], product 1 -> MLEs [3,4,5]
  const int prod_mle[NUM_PRODUCTS][MULT] = {{0,1,2},{3,4,5}};
  int prod_mle_flat[NUM_PRODUCTS * MULT];
  for (int p = 0; p < NUM_PRODUCTS; p++)
    for (int m = 0; m < MULT; m++)
      prod_mle_flat[p * MULT + m] = prod_mle[p][m];

  std::mt19937_64 rng(42);

  // Generate random tables
  int table_size = 1 << nv;
  std::vector<fp> h_tables((long long)num_mle * table_size);
  for (auto& v : h_tables) v = random_fp(rng);

  // Generate random coefficients
  fp coeffs[NUM_PRODUCTS];
  for (int p = 0; p < NUM_PRODUCTS; p++) coeffs[p] = random_fp(rng);

  // Generate nv challenges
  std::vector<fp> challenges(nv);
  for (int i = 0; i < nv; i++) challenges[i] = random_fp(rng);

  // ---- CPU reference ----
  // Make a copy of tables as vector-of-vectors
  std::vector<std::vector<fp>> cpu_tables(num_mle);
  for (int i = 0; i < num_mle; i++) {
    cpu_tables[i].assign(h_tables.begin() + (long long)i * table_size,
                         h_tables.begin() + (long long)(i + 1) * table_size);
  }

  std::vector<std::array<fp, MAX_DEG_P1>> cpu_proof(nv);
  for (int round = 0; round < nv; round++) {
    if (round > 0) {
      fp r = challenges[round - 1];
      for (int i = 0; i < num_mle; i++) cpu_fix_variables(cpu_tables[i], r);
    }
    std::vector<fp> msg = cpu_sum_gen(cpu_tables, prod_mle, coeffs, degree);
    for (int t = 0; t < MAX_DEG_P1; t++) cpu_proof[round][t] = msg[t];
  }

  // ---- GPU ----
  float t_h2d, t_fix, t_sum, t_d2h;
  GpuContext* ctx = gpu_alloc(h_tables, prod_mle_flat, coeffs, nv, &t_h2d);
  auto gpu_proof  = gpu_prove(ctx, challenges.data(), &t_fix, &t_sum, &t_d2h);
  gpu_free(ctx);

  // Compare
  int errors = 0;
  for (int round = 0; round < nv; round++) {
    bool all_match = true;
    for (int t = 0; t < MAX_DEG_P1; t++) {
      if (!fp_equal(cpu_proof[round][t], gpu_proof[round][t])) {
        all_match = false;
        errors++;
      }
    }
    printf("Round %2d: %s\n", round + 1, all_match ? "MATCH" : "FAIL");
    printf("  CPU: P(0)="); print_fp(cpu_proof[round][0]);
    printf(" P(1)="); print_fp(cpu_proof[round][1]);
    printf("\n       P(2)="); print_fp(cpu_proof[round][2]);
    printf(" P(3)="); print_fp(cpu_proof[round][3]);
    printf("\n");
    printf("  GPU: P(0)="); print_fp(gpu_proof[round][0]);
    printf(" P(1)="); print_fp(gpu_proof[round][1]);
    printf("\n       P(2)="); print_fp(gpu_proof[round][2]);
    printf(" P(3)="); print_fp(gpu_proof[round][3]);
    printf("\n");
  }

  if (errors == 0) {
    printf("ALL CORRECT\n");
  } else {
    printf("ERRORS: %d mismatches\n", errors);
  }
}

// ============================================================
// Rust test-vector verification
// ============================================================
// Reads a file produced by `cargo run --bin dump_testvec` and checks that
// the GPU prover output matches the Rust reference prover output exactly.
//
// File format (one BLS12-381 Fr per line, 4 little-endian hex u64 limbs):
//   Line 1         : nv (decimal)
//   Next 6*2^nv    : MLE table data (mle0 first)
//   Next 2         : product coefficients
//   Next nv        : verifier challenges
//   Next nv*(deg+1): expected prover messages, round-major then eval-major
static void verify_testvec(const char* filename)
{
  FILE* fh = fopen(filename, "r");
  if (!fh) {
    printf("verify_testvec: cannot open '%s'\n", filename);
    return;
  }

  int nv = 0;
  if (fscanf(fh, "%d", &nv) != 1 || nv <= 0) {
    printf("verify_testvec: failed to read nv\n");
    fclose(fh);
    return;
  }

  const int num_mle   = 6;
  const int table_size = 1 << nv;
  const int degree    = MULT;   // 3

  auto read_fp = [&](fp& out) -> bool {
    unsigned long long l0, l1, l2, l3;
    int r = fscanf(fh, "%llx %llx %llx %llx", &l0, &l1, &l2, &l3);
    if (r != 4) return false;
    out.limb[0] = (uint64_t)l0;
    out.limb[1] = (uint64_t)l1;
    out.limb[2] = (uint64_t)l2;
    out.limb[3] = (uint64_t)l3;
    return true;
  };

  // Read tables
  std::vector<fp> h_tables((long long)num_mle * table_size);
  for (int i = 0; i < num_mle * table_size; i++) {
    if (!read_fp(h_tables[i])) {
      printf("verify_testvec: short read at table element %d\n", i);
      fclose(fh); return;
    }
  }

  // Read coefficients
  fp coeffs[NUM_PRODUCTS];
  for (int p = 0; p < NUM_PRODUCTS; p++) {
    if (!read_fp(coeffs[p])) {
      printf("verify_testvec: short read at coeff %d\n", p);
      fclose(fh); return;
    }
  }

  // Read challenges
  std::vector<fp> challenges(nv);
  for (int i = 0; i < nv; i++) {
    if (!read_fp(challenges[i])) {
      printf("verify_testvec: short read at challenge %d\n", i);
      fclose(fh); return;
    }
  }

  // Read expected prover messages: nv rounds × (degree+1) evals
  std::vector<std::array<fp, MAX_DEG_P1>> expected(nv);
  for (int r = 0; r < nv; r++) {
    for (int t = 0; t <= degree; t++) {
      if (!read_fp(expected[r][t])) {
        printf("verify_testvec: short read at round %d eval %d\n", r, t);
        fclose(fh); return;
      }
    }
  }
  fclose(fh);

  // prod_mle matches Rust binary: product 0 -> [0,1,2], product 1 -> [3,4,5]
  const int prod_mle_flat[NUM_PRODUCTS * MULT] = {0, 1, 2, 3, 4, 5};

  float t1, t2, t3, t4;
  GpuContext* ctx = gpu_alloc(h_tables, prod_mle_flat, coeffs, nv, &t1);
  auto gpu_proof  = gpu_prove(ctx, challenges.data(), &t2, &t3, &t4);
  gpu_free(ctx);

  printf("\n=== Rust Test Vector Verification (nv=%d) ===\n", nv);
  int errors = 0;
  for (int round = 0; round < nv; round++) {
    bool ok = true;
    for (int t = 0; t <= degree; t++) {
      if (!fp_equal(gpu_proof[round][t], expected[round][t])) {
        ok = false;
        errors++;
        printf("  Round %d eval[%d] MISMATCH:\n", round + 1, t);
        printf("    expected: "); print_fp(expected[round][t]); printf("\n");
        printf("    got:      "); print_fp(gpu_proof[round][t]); printf("\n");
      }
    }
    printf("Round %2d: %s\n", round + 1, ok ? "MATCH" : "FAIL");
  }
  printf(errors == 0 ? "ALL MATCH — GPU output agrees with Rust prover\n"
                     : "ERRORS: %d mismatches against Rust prover\n", errors);
}

// ============================================================
// Benchmark
// ============================================================
static void benchmark(int nv, int warmup = 3, int runs = 10)
{
  const int num_mle = 6;
  const int degree  = MULT;

  const int prod_mle[NUM_PRODUCTS][MULT] = {{0,1,2},{3,4,5}};
  int prod_mle_flat[NUM_PRODUCTS * MULT];
  for (int p = 0; p < NUM_PRODUCTS; p++)
    for (int m = 0; m < MULT; m++)
      prod_mle_flat[p * MULT + m] = prod_mle[p][m];

  std::mt19937_64 rng(123);

  int table_size = 1 << nv;
  std::vector<fp> h_tables((long long)num_mle * table_size);
  for (auto& v : h_tables) v = random_fp(rng);

  fp coeffs[NUM_PRODUCTS];
  for (int p = 0; p < NUM_PRODUCTS; p++) coeffs[p] = random_fp(rng);

  // Upload once (outside timed loops)
  float t_upload;
  GpuContext* ctx = gpu_alloc(h_tables, prod_mle_flat, coeffs, nv, &t_upload);

  // Warmup
  for (int w = 0; w < warmup; w++) {
    float t_fs, t_fix, t_sum, t_d2h;
    gpu_prove_fs(ctx, &t_fs, &t_fix, &t_sum, &t_d2h);
  }

  // Timed runs
  float sum_fs = 0, sum_fix = 0, sum_sum = 0, sum_d2h = 0;
  for (int r = 0; r < runs; r++) {
    float t_fs, t_fix, t_sum, t_d2h;
    gpu_prove_fs(ctx, &t_fs, &t_fix, &t_sum, &t_d2h);
    sum_fs += t_fs;
    sum_fix += t_fix;
    sum_sum += t_sum;
    sum_d2h += t_d2h;
  }

  gpu_free(ctx);

  float avg_fs = sum_fs / runs;
  float avg_fix = sum_fix / runs;
  float avg_sum = sum_sum / runs;
  float avg_d2h = sum_d2h / runs;
  float gpu_total = avg_fs;

  // CPU timing
  std::vector<std::vector<fp>> cpu_tables(num_mle);
  for (int i = 0; i < num_mle; i++) {
    cpu_tables[i].assign(h_tables.begin() + (long long)i * table_size,
                         h_tables.begin() + (long long)(i + 1) * table_size);
  }

  float cpu_ms = 0.f;
  for (int r = 0; r < runs; r++) {
    float t_cpu;
    (void)cpu_prove_fs(cpu_tables, prod_mle, coeffs, nv, degree, &t_cpu);
    cpu_ms += t_cpu;
  }
  cpu_ms /= runs;

  float speedup = cpu_ms / gpu_total;
  float fix_pct = gpu_total > 0 ? avg_fix / gpu_total * 100.f : 0.f;
  float sum_pct = gpu_total > 0 ? avg_sum / gpu_total * 100.f : 0.f;
  float d2h_pct = gpu_total > 0 ? avg_d2h / gpu_total * 100.f : 0.f;

  printf("nv=%2d: upload=%6.3fms  transcript=%6.3fms  fix_vars=%6.3fms(%4.1f%%)  "
         "sum_gen=%6.3fms(%4.1f%%)  D2H=%6.3fms(%4.1f%%)  GPU_total=%6.3fms  "
         "CPU_end2end=%6.3fms  speedup=%.1fx\n",
         nv, t_upload, avg_fs, avg_fix, fix_pct, avg_sum, sum_pct,
         avg_d2h, d2h_pct, gpu_total, cpu_ms, speedup);
}

// ============================================================
// Profile target: single clean gpu_prove at a given nv.
// Intended to be wrapped by ncu / nsys without noise from warmup
// or the correctness check.
// ============================================================
static void profile_once(int nv)
{
  const int num_mle = 6;
  const int prod_mle_flat[NUM_PRODUCTS * MULT] = {0,1,2,3,4,5};

  std::mt19937_64 rng(999);
  int table_size = 1 << nv;
  std::vector<fp> h_tables((long long)num_mle * table_size);
  for (auto& v : h_tables) v = random_fp(rng);

  fp coeffs[NUM_PRODUCTS];
  for (int p = 0; p < NUM_PRODUCTS; p++) coeffs[p] = random_fp(rng);

  float t_upload;
  GpuContext* ctx = gpu_alloc(h_tables, prod_mle_flat, coeffs, nv, &t_upload);
  float t_fs, t_fix, t_sum, t_d2h;
  gpu_prove_fs(ctx, &t_fs, &t_fix, &t_sum, &t_d2h);
  gpu_free(ctx);
  printf("profile_once nv=%d done (upload=%.3f total=%.3f fix=%.3f sum=%.3f D2H=%.3f ms)\n",
         nv, t_upload, t_fs, t_fix, t_sum, t_d2h);
}

// ============================================================
// Main
// ============================================================
int main(int argc, char** argv)
{
  // If a test-vector file is provided, run the Rust-reference comparison ONLY.
  if (argc >= 2 && argv[1][0] != '-') {
    verify_testvec(argv[1]);
    return 0;
  }

  // --profile [nv]  : single kernel launch for ncu/nsys (default nv=18)
  if (argc >= 2 && std::string(argv[1]) == "--profile") {
    int nv = (argc >= 3) ? std::atoi(argv[2]) : 18;
    profile_once(nv);
    return 0;
  }

  correctness_check(10);

  printf("\n=== Benchmarks ===\n");
  for (int nv : {10, 14, 18, 20}) {
    benchmark(nv, 3, 10);
  }

  return 0;
}
