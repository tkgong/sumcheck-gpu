#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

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
  int in_features = 64;
  int out_features = 64;
  int fft_bits = 7;
  int iterations = 20;
  int warmup = 5;
  uint64_t seed = 1;
};

struct Stats {
  double dotprod_ms = 0.0;
  double phase1_init_ms = 0.0;
  double phase1_rounds_ms = 0.0;
  double phase2_init_ms = 0.0;
  double phase2_rounds_ms = 0.0;
  uint64_t checksum = 0;
};

static fp fp_zero()
{
  return {{0ULL, 0ULL, 0ULL, 0ULL}};
}

static fp fp_one()
{
  return {{1ULL, 0ULL, 0ULL, 0ULL}};
}

static fp fp_mont_one()
{
  return {{
    0x00000001fffffffeULL,
    0x5884b7fa00034802ULL,
    0x998c4fefecbc4ff5ULL,
    0x1824b159acc5056fULL,
  }};
}

static fp fp_modulus()
{
  return {{
    0xffffffff00000001ULL,
    0x53bda402fffe5bfeULL,
    0x3339d80809a1d805ULL,
    0x73eda753299d7d48ULL,
  }};
}

static fp fp_r2()
{
  return {{
    0xc999e990f3f29c6dULL,
    0x2b6cedcb87925c23ULL,
    0x05d314967254398fULL,
    0x0748d9d99f59ff11ULL,
  }};
}

static int fp_cmp(const fp& a, const fp& b)
{
  for (int i = 3; i >= 0; --i) {
    if (a.limb[i] < b.limb[i]) return -1;
    if (a.limb[i] > b.limb[i]) return 1;
  }
  return 0;
}

static bool fp_equal(const fp& a, const fp& b)
{
  return fp_cmp(a, b) == 0;
}

static uint64_t add_carry_u64(uint64_t a, uint64_t b, uint64_t carry_in, uint64_t* out)
{
  const uint64_t sum = a + b;
  const uint64_t carry0 = (sum < a) ? 1ULL : 0ULL;
  const uint64_t sum2 = sum + carry_in;
  const uint64_t carry1 = (sum2 < sum) ? 1ULL : 0ULL;
  *out = sum2;
  return carry0 | carry1;
}

static uint64_t sub_borrow_u64(uint64_t a, uint64_t b, uint64_t borrow_in, uint64_t* out)
{
  const uint64_t tmp = a - b;
  const uint64_t borrow0 = (a < b) ? 1ULL : 0ULL;
  const uint64_t res = tmp - borrow_in;
  const uint64_t borrow1 = (tmp < borrow_in) ? 1ULL : 0ULL;
  *out = res;
  return borrow0 | borrow1;
}

static fp fp_add_raw(const fp& a, const fp& b, uint64_t* carry_out)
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

static fp fp_sub_raw(const fp& a, const fp& b, uint64_t* borrow_out)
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

static fp fp_add(const fp& a, const fp& b)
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

static fp fp_sub(const fp& a, const fp& b)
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

static fp fp_mont_mul_raw(const fp& a, const fp& b)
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

static fp fp_to_mont(const fp& a) { return fp_mont_mul_raw(a, fp_r2()); }
static fp fp_mul_mont(const fp& a, const fp& b) { return fp_mont_mul_raw(a, b); }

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

static int next_pow2(int n)
{
  int v = 1;
  while (v < n) v <<= 1;
  return v;
}

static double elapsed_ms(const std::chrono::high_resolution_clock::time_point& start)
{
  return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
           std::chrono::high_resolution_clock::now() - start)
    .count();
}

int main(int argc, char** argv)
{
  try {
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

    std::mt19937_64 rng(cfg.seed);
    std::vector<fp> h_prev(prev_count), h_beta_g(gate_count);
    std::vector<fp> h_phase1_r0(cfg.fft_bits);
    for (auto& x : h_prev) x = fp_to_mont(random_fp(rng));
    for (auto& x : h_beta_g) x = fp_to_mont(random_fp(rng));
    for (auto& x : h_phase1_r0) x = fp_to_mont(random_fp(rng));
    const std::vector<fp> h_mult_init = beta_table_mont(h_phase1_r0);

    Stats stats;

    for (int iter = 0; iter < cfg.warmup + cfg.iterations; ++iter) {
      const auto dotprod_start = std::chrono::high_resolution_clock::now();
      const std::vector<fp> output =
        cpu_dotprod_forward(h_prev, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits);
      const double dotprod_ms = elapsed_ms(dotprod_start);

      const auto phase1_init_start = std::chrono::high_resolution_clock::now();
      std::vector<fp> v0 =
        cpu_dotprod_phase1_v0(h_prev, h_beta_g, cfg.parallel, cfg.in_features, cfg.out_features, cfg.fft_bits, prev_padded);
      std::vector<fp> v1 = cpu_pad(h_prev, prev_padded);
      std::vector<fp> mult = h_mult_init;
      const double phase1_init_ms = elapsed_ms(phase1_init_start);

      std::vector<fp> r1_mont;
      r1_mont.reserve(prev_padded > 1 ? 32 : 1);
      const auto phase1_rounds_start = std::chrono::high_resolution_clock::now();
      while (v0.size() > 1) {
        const fp r = fp_to_mont(random_fp(rng));
        r1_mont.push_back(r);
        const fp4 msg = cpu_dotprod_phase1_message(v0, v1, mult);
        stats.checksum ^= checksum_fp(msg.v0) ^ checksum_fp(msg.v1) ^ checksum_fp(msg.v2) ^ checksum_fp(msg.v3);
        v0 = cpu_fix_round(v0, r);
        v1 = cpu_fix_round(v1, r);
        mult = cpu_fix_mult_round(mult, r);
      }
      const double phase1_rounds_ms = elapsed_ms(phase1_rounds_start);

      fp v1_claim = v1[0];
      fp vu1_claim = fp_mul_mont(mult[0], v1_claim);
      std::vector<fp> beta_u = beta_table_mont(std::vector<fp>(r1_mont.begin() + cfg.fft_bits, r1_mont.end()));
      std::vector<fp> beta_gs = beta_table_mont(std::vector<fp>(r1_mont.begin(), r1_mont.begin() + cfg.fft_bits));

      const auto phase2_init_start = std::chrono::high_resolution_clock::now();
      std::vector<fp> a =
        cpu_dotprod_phase2_mult(h_beta_g, beta_u, vu1_claim, cfg.parallel, cfg.in_features, cfg.out_features, subset_padded);
      std::vector<fp> b = cpu_dotprod_phase2_v1(h_prev, beta_gs, subset_count, cfg.fft_bits, subset_padded);
      const double phase2_init_ms = elapsed_ms(phase2_init_start);

      const auto phase2_rounds_start = std::chrono::high_resolution_clock::now();
      while (a.size() > 1) {
        const fp r = fp_to_mont(random_fp(rng));
        const fp3 msg = cpu_round_message(a, b);
        stats.checksum ^= checksum_fp(msg.v0) ^ checksum_fp(msg.v1) ^ checksum_fp(msg.v2);
        a = cpu_fix_round(a, r);
        b = cpu_fix_round(b, r);
      }
      const double phase2_rounds_ms = elapsed_ms(phase2_rounds_start);

      stats.checksum ^= checksum_fp(output[0]) ^ checksum_fp(vu1_claim) ^ checksum_fp(a[0]) ^ checksum_fp(b[0]);

      if (iter >= cfg.warmup) {
        stats.dotprod_ms += dotprod_ms;
        stats.phase1_init_ms += phase1_init_ms;
        stats.phase1_rounds_ms += phase1_rounds_ms;
        stats.phase2_init_ms += phase2_init_ms;
        stats.phase2_rounds_ms += phase2_rounds_ms;
      }
    }

    const double iters = double(cfg.iterations);
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "mode=dotprod_sumcheck_cpu\n";
    std::cout << "config parallel=" << cfg.parallel << " in=" << cfg.in_features << " out=" << cfg.out_features
              << " fft=" << fft_len
              << " iters=" << cfg.iterations << " warmup=" << cfg.warmup << " seed=" << cfg.seed << "\n";
    std::cout << "domain_sizes prev_padded=" << prev_padded << " subset_padded=" << subset_padded << "\n";
    std::cout << "avg_dotprod_ms=" << (stats.dotprod_ms / iters) << "\n";
    std::cout << "avg_phase1_init_ms=" << (stats.phase1_init_ms / iters) << "\n";
    std::cout << "avg_phase1_rounds_ms=" << (stats.phase1_rounds_ms / iters) << "\n";
    std::cout << "avg_phase2_init_ms=" << (stats.phase2_init_ms / iters) << "\n";
    std::cout << "avg_phase2_rounds_ms=" << (stats.phase2_rounds_ms / iters) << "\n";
    std::cout << "phase1_rounds=" << (prev_padded > 0 ? int(std::log2(double(prev_padded))) : 0) << "\n";
    std::cout << "phase2_rounds=" << (subset_padded > 0 ? int(std::log2(double(subset_padded))) : 0) << "\n";
    std::cout << "checksum=" << stats.checksum << "\n";
    std::cout << "notes=standalone CPU DOT_PROD arithmetic plus custom phase1 and generic phase2 sumcheck matching the CUDA benchmark workload\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "error: " << ex.what() << "\n";
    std::cerr << "usage: dotprod_bench_exact --parallel 1 --in 64 --out 64 --fft 7 --iters 20 --warmup 5 --seed 1\n";
    return 1;
  }
}
