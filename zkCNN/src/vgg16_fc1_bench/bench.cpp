// Standalone CPU benchmark for VGG16 FC1 GKR-style sumcheck.
// Self-contained: no MCL, no prover library. Uses same 4-limb BLS12-381
// Montgomery field arithmetic as the CUDA benchmarks.
//
// VGG16 FC1: in=4096, out=4096, parallel=1
//   Phase 1: input_padded = 4096  (12 rounds)
//   Phase 2: weight_padded = 16,777,216 (24 rounds)
//
// Usage:
//   ./bench [--in 4096] [--out 4096] [--parallel 1] [--iters 1] [--warmup 0] [--seed 1]

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>

// ---------------------------------------------------------------------------
// BLS12-381 field element (4 x uint64, Montgomery form)
// ---------------------------------------------------------------------------
struct fp {
    uint64_t limb[4];
};

struct fp3 {
    fp v0, v1, v2;
};

inline fp fp_zero() { return {{0,0,0,0}}; }
inline fp fp_one()  { return {{1,0,0,0}}; }

inline fp fp_mont_one() {
    return {{0x00000001fffffffeULL, 0x5884b7fa00034802ULL,
             0x998c4fefecbc4ff5ULL, 0x1824b159acc5056fULL}};
}

inline fp fp_modulus() {
    return {{0xffffffff00000001ULL, 0x53bda402fffe5bfeULL,
             0x3339d80809a1d805ULL, 0x73eda753299d7d48ULL}};
}

inline fp fp_r2() {
    return {{0xc999e990f3f29c6dULL, 0x2b6cedcb87925c23ULL,
             0x05d314967254398fULL, 0x0748d9d99f59ff11ULL}};
}

inline int fp_cmp(const fp& a, const fp& b) {
    for (int i = 3; i >= 0; --i) {
        if (a.limb[i] < b.limb[i]) return -1;
        if (a.limb[i] > b.limb[i]) return  1;
    }
    return 0;
}

inline bool fp_equal(const fp& a, const fp& b) { return fp_cmp(a,b)==0; }

static uint64_t add_carry(uint64_t a, uint64_t b, uint64_t ci, uint64_t* out) {
    uint64_t s = a+b; uint64_t c0 = s<a;
    uint64_t s2 = s+ci; uint64_t c1 = s2<s;
    *out = s2; return c0|c1;
}

static uint64_t sub_borrow(uint64_t a, uint64_t b, uint64_t bi, uint64_t* out) {
    uint64_t t = a-b; uint64_t b0 = a<b;
    uint64_t r = t-bi; uint64_t b1 = t<bi;
    *out = r; return b0|b1;
}

static fp fp_add_raw(const fp& a, const fp& b, uint64_t* co) {
    fp o; uint64_t c=0;
    c = add_carry(a.limb[0],b.limb[0],c,&o.limb[0]);
    c = add_carry(a.limb[1],b.limb[1],c,&o.limb[1]);
    c = add_carry(a.limb[2],b.limb[2],c,&o.limb[2]);
    c = add_carry(a.limb[3],b.limb[3],c,&o.limb[3]);
    *co = c; return o;
}

static fp fp_sub_raw(const fp& a, const fp& b, uint64_t* bo) {
    fp o; uint64_t bw=0;
    bw = sub_borrow(a.limb[0],b.limb[0],bw,&o.limb[0]);
    bw = sub_borrow(a.limb[1],b.limb[1],bw,&o.limb[1]);
    bw = sub_borrow(a.limb[2],b.limb[2],bw,&o.limb[2]);
    bw = sub_borrow(a.limb[3],b.limb[3],bw,&o.limb[3]);
    *bo = bw; return o;
}

static fp fp_add(const fp& a, const fp& b) {
    const fp mod = fp_modulus(); uint64_t c=0;
    fp s = fp_add_raw(a,b,&c);
    if (c || fp_cmp(s,mod)>=0) { uint64_t u=0; s = fp_sub_raw(s,mod,&u); }
    return s;
}

static fp fp_sub(const fp& a, const fp& b) {
    const fp mod = fp_modulus(); uint64_t bw=0;
    fp d = fp_sub_raw(a,b,&bw);
    if (bw) { uint64_t u=0; d = fp_add_raw(d,mod,&u); }
    return d;
}

static fp fp_mont_mul(const fp& a, const fp& b) {
    const fp mod = fp_modulus();
    const uint64_t inv = 0xfffffffeffffffffULL;
    uint64_t t[5]={};
    for (int i=0;i<4;++i) {
        unsigned __int128 carry=0;
        for (int j=0;j<4;++j) {
            unsigned __int128 p=(unsigned __int128)a.limb[j]*b.limb[i]+t[j]+carry;
            t[j]=(uint64_t)p; carry=p>>64;
        }
        t[4]=(uint64_t)carry;
        uint64_t m=t[0]*inv; carry=0;
        for (int j=0;j<4;++j) {
            unsigned __int128 r=(unsigned __int128)m*mod.limb[j]+t[j]+carry;
            if(j>0) t[j-1]=(uint64_t)r;
            carry=r>>64;
        }
        unsigned __int128 top=(unsigned __int128)t[4]+carry;
        t[3]=(uint64_t)top; t[4]=(uint64_t)(top>>64);
    }
    fp out={{t[0],t[1],t[2],t[3]}};
    if (t[4]!=0 || fp_cmp(out,mod)>=0) { uint64_t u=0; out=fp_sub_raw(out,mod,&u); }
    return out;
}

static fp fp_to_mont(const fp& a) { return fp_mont_mul(a, fp_r2()); }

static fp random_fp(std::mt19937_64& rng) {
    fp out = {{rng(), rng(), rng(), rng() & 0x7fffffffffffffffULL}};
    const fp mod = fp_modulus();
    if (fp_cmp(out,mod)>=0) { uint64_t u=0; out=fp_sub_raw(out,mod,&u); }
    return out;
}

// ---------------------------------------------------------------------------
// Beta table: beta_table_mont(r)[i] = prod_{j} (r[j] if bit j of i set, else 1-r[j])
// Result is in Montgomery form.
// ---------------------------------------------------------------------------
static std::vector<fp> beta_table_mont(const std::vector<fp>& r) {
    std::vector<fp> t(1, fp_mont_one());
    for (const fp& rv : r) {
        std::vector<fp> next(t.size()*2);
        const fp omr = fp_sub(fp_mont_one(), rv);
        for (size_t i=0;i<t.size();++i) {
            next[2*i]   = fp_mont_mul(t[i], omr);
            next[2*i+1] = fp_mont_mul(t[i], rv);
        }
        t.swap(next);
    }
    return t;
}

// ---------------------------------------------------------------------------
// FC operations (all in Montgomery form)
// ---------------------------------------------------------------------------
static std::vector<fp> fc_forward(
    const std::vector<fp>& inp,
    const std::vector<fp>& w,
    const std::vector<fp>& bias,
    int p_dim, int in_dim, int out_dim)
{
    std::vector<fp> out(size_t(p_dim)*out_dim, fp_zero());
    for (int p=0;p<p_dim;++p)
        for (int co=0;co<out_dim;++co) {
            fp acc = bias[co];
            for (int ci=0;ci<in_dim;++ci)
                acc = fp_add(acc, fp_mont_mul(inp[p*in_dim+ci], w[co*in_dim+ci]));
            out[p*out_dim+co] = acc;
        }
    return out;
}

static fp bias_claim(
    const std::vector<fp>& beta_g,
    const std::vector<fp>& bias,
    int p_dim, int out_dim)
{
    fp acc = fp_zero();
    for (int p=0;p<p_dim;++p)
        for (int co=0;co<out_dim;++co)
            acc = fp_add(acc, fp_mont_mul(beta_g[p*out_dim+co], bias[co]));
    return acc;
}

// Phase 1 "b" array: mult_u[p*in + ci] = sum_co beta_g[p*out+co] * w[co*in+ci]
static std::vector<fp> phase1_init(
    const std::vector<fp>& w,
    const std::vector<fp>& beta_g,
    int p_dim, int in_dim, int out_dim, int padded)
{
    std::vector<fp> out(padded, fp_zero());
    for (int p=0;p<p_dim;++p)
        for (int ci=0;ci<in_dim;++ci) {
            fp acc = fp_zero();
            for (int co=0;co<out_dim;++co)
                acc = fp_add(acc, fp_mont_mul(beta_g[p*out_dim+co], w[co*in_dim+ci]));
            out[p*in_dim+ci] = acc;
        }
    return out;
}

// Phase 2 "b" array: mult_v[co*in+ci] = input_claim * sum_p beta_g[p*out+co] * beta_u[p*in+ci]
static std::vector<fp> phase2_init(
    const std::vector<fp>& beta_g,
    const std::vector<fp>& beta_u,
    fp input_claim,
    int p_dim, int in_dim, int out_dim, int padded)
{
    std::vector<fp> out(padded, fp_zero());
    for (int co=0;co<out_dim;++co)
        for (int ci=0;ci<in_dim;++ci) {
            fp acc = fp_zero();
            for (int p=0;p<p_dim;++p)
                acc = fp_add(acc, fp_mont_mul(beta_g[p*out_dim+co], beta_u[p*in_dim+ci]));
            out[co*in_dim+ci] = fp_mont_mul(acc, input_claim);
        }
    return out;
}

// Compute degree-2 round message and fold the arrays by r.
static fp3 round_message(const std::vector<fp>& a, const std::vector<fp>& b) {
    const size_t pc = a.size()/2;
    const fp two = fp_add(fp_mont_one(), fp_mont_one());
    fp3 msg{fp_zero(),fp_zero(),fp_zero()};
    for (size_t i=0;i<pc;++i) {
        fp a0=a[2*i], a1=a[2*i+1], b0=b[2*i], b1=b[2*i+1];
        fp da=fp_sub(a1,a0), db=fp_sub(b1,b0);
        msg.v0 = fp_add(msg.v0, fp_mont_mul(a0,b0));
        msg.v1 = fp_add(msg.v1, fp_mont_mul(a1,b1));
        msg.v2 = fp_add(msg.v2,
            fp_mont_mul(fp_add(a0,fp_mont_mul(da,two)),
                        fp_add(b0,fp_mont_mul(db,two))));
    }
    return msg;
}

static std::vector<fp> fix_round(const std::vector<fp>& in, fp r) {
    const fp omr = fp_sub(fp_mont_one(), r);
    std::vector<fp> out(in.size()/2);
    for (size_t i=0;i<out.size();++i)
        out[i] = fp_add(fp_mont_mul(in[2*i],omr), fp_mont_mul(in[2*i+1],r));
    return out;
}

static int next_pow2(int n) { int v=1; while(v<n) v<<=1; return v; }

// Dot product of two equal-length vectors in Montgomery form.
static fp fp_dot(const std::vector<fp>& a, const std::vector<fp>& b) {
    fp acc = fp_zero();
    for (size_t i=0;i<a.size();++i) acc = fp_add(acc, fp_mont_mul(a[i], b[i]));
    return acc;
}

// Multilinear extension evaluation consistent with fix_round's convention.
// fix_round(r[0]) fixes bit-0 (LSB) to r[0], fix_round(r[1]) fixes bit-1, etc.
// beta_table_mont builds with r[0] → MSB, so we reverse r before calling it.
static fp mle_eval(const std::vector<fp>& r, const std::vector<fp>& vals, int padded) {
    std::vector<fp> r_rev(r.rbegin(), r.rend());
    const std::vector<fp> bt = beta_table_mont(r_rev);
    fp acc = fp_zero();
    for (int i=0;i<padded;++i) {
        const fp vi = (i < (int)vals.size()) ? vals[i] : fp_zero();
        acc = fp_add(acc, fp_mont_mul(bt[i], vi));
    }
    return acc;
}

static double now_ms() {
    using clk = std::chrono::high_resolution_clock;
    return std::chrono::duration<double,std::milli>(
        clk::now().time_since_epoch()).count();
}

static uint64_t cs(const fp& x) {
    return x.limb[0] ^ (x.limb[1]<<7) ^ (x.limb[2]<<13) ^ (x.limb[3]<<29);
}

// ---------------------------------------------------------------------------
// Config / main
// ---------------------------------------------------------------------------
struct Config {
    int parallel=1, in_features=4096, out_features=4096;
    int iterations=1, warmup=0;
    uint64_t seed=1;
};

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i=1;i<argc;i+=2) {
        if (i+1>=argc) throw std::runtime_error("missing value");
        std::string k=argv[i]; int v=std::stoi(argv[i+1]);
        if      (k=="--parallel")  cfg.parallel=v;
        else if (k=="--in")        cfg.in_features=v;
        else if (k=="--out")       cfg.out_features=v;
        else if (k=="--iters")     cfg.iterations=v;
        else if (k=="--warmup")    cfg.warmup=v;
        else if (k=="--seed")      cfg.seed=uint64_t(v);
        else throw std::runtime_error("unknown flag: "+k);
    }
    return cfg;
}

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);
        const int p  = cfg.parallel;
        const int in = cfg.in_features;
        const int out= cfg.out_features;

        const int input_padded  = next_pow2(p * in);
        const int weight_padded = next_pow2(out * in);
        const int output_count  = p * out;

        std::cout << std::fixed << std::setprecision(3);
        std::cout << "config parallel=" << p << " in=" << in << " out=" << out
                  << " iters=" << cfg.iterations << " warmup=" << cfg.warmup
                  << " seed=" << cfg.seed << "\n";
        std::cout << "domain input_padded=" << input_padded
                  << " weight_padded=" << weight_padded << "\n";
        std::cout << "phase1_rounds=" << (int)std::log2(input_padded)
                  << " phase2_rounds=" << (int)std::log2(weight_padded) << "\n";

        // Allocate and randomize field elements (Montgomery form).
        std::mt19937_64 rng(cfg.seed);
        std::vector<fp> h_input(size_t(p)*in), h_weights(size_t(out)*in),
                        h_bias(out), h_beta_g(output_count);
        for (auto& x : h_input)   x = fp_to_mont(random_fp(rng));
        for (auto& x : h_weights) x = fp_to_mont(random_fp(rng));
        for (auto& x : h_bias)    x = fp_to_mont(random_fp(rng));
        for (auto& x : h_beta_g)  x = fp_to_mont(random_fp(rng));

        double t_fwd=0, t_bias=0, t_p1_init=0, t_p1_rounds=0,
               t_p2_init=0, t_p2_rounds=0;
        uint64_t checksum = 0;
        bool validated = false;

        for (int iter = 0; iter < cfg.warmup + cfg.iterations; ++iter) {
            const bool measure = (iter >= cfg.warmup);

            // --- Forward (GEMM + bias) ---
            double t0 = now_ms();
            std::vector<fp> output = fc_forward(h_input, h_weights, h_bias, p, in, out);
            double t1 = now_ms();
            if (measure) { t_fwd += t1-t0; if (measure) { for (auto& x : output) checksum ^= cs(x); } }

            // --- Bias claim ---
            t0 = now_ms();
            fp bc = bias_claim(h_beta_g, h_bias, p, out);
            t1 = now_ms();
            if (measure) { t_bias += t1-t0; checksum ^= cs(bc); }

            // Pre-generate all challenges.
            const int num_p1 = (int)std::log2(input_padded);
            const int num_p2 = (int)std::log2(weight_padded);
            std::vector<fp> r_p1(num_p1), r_p2(num_p2);
            for (auto& r : r_p1) r = fp_to_mont(random_fp(rng));
            for (auto& r : r_p2) r = fp_to_mont(random_fp(rng));

            // --- Phase 1 init ---
            t0 = now_ms();
            std::vector<fp> a1 = [&](){
                std::vector<fp> v(input_padded, fp_zero());
                for (int i=0;i<p*in;++i) v[i]=h_input[i];
                return v;
            }();
            std::vector<fp> b1 = phase1_init(h_weights, h_beta_g, p, in, out, input_padded);
            t1 = now_ms();
            if (measure) t_p1_init += t1-t0;

            // --- Phase 1 rounds ---
            t0 = now_ms();
            std::vector<fp3> p1_msgs(num_p1);
            for (int i=0;i<num_p1;++i) {
                p1_msgs[i] = round_message(a1, b1);
                a1 = fix_round(a1, r_p1[i]);
                b1 = fix_round(b1, r_p1[i]);
            }
            t1 = now_ms();
            if (measure) {
                t_p1_rounds += t1-t0;
                for (auto& m : p1_msgs) checksum ^= cs(m.v0)^cs(m.v1)^cs(m.v2);
            }

            const fp input_claim = a1[0]; // final folded input value

            // beta_u from phase1 challenges
            const std::vector<fp> beta_u = beta_table_mont(r_p1);

            // --- Phase 2 init ---
            t0 = now_ms();
            std::vector<fp> a2 = [&](){
                std::vector<fp> v(weight_padded, fp_zero());
                for (int i=0;i<out*in;++i) v[i]=h_weights[i];
                return v;
            }();
            std::vector<fp> b2 = phase2_init(h_beta_g, beta_u, input_claim, p, in, out, weight_padded);
            t1 = now_ms();
            if (measure) t_p2_init += t1-t0;

            // --- Phase 2 rounds ---
            t0 = now_ms();
            std::vector<fp3> p2_msgs(num_p2);
            for (int i=0;i<num_p2;++i) {
                p2_msgs[i] = round_message(a2, b2);
                a2 = fix_round(a2, r_p2[i]);
                b2 = fix_round(b2, r_p2[i]);
            }
            t1 = now_ms();
            if (measure) {
                t_p2_rounds += t1-t0;
                for (auto& m : p2_msgs) checksum ^= cs(m.v0)^cs(m.v1)^cs(m.v2);
                checksum ^= cs(input_claim) ^ cs(a2[0]);
            }

            // --- Correctness validation (first measured iter only) ---
            // Uses direct MLE checks rather than degree-2 polynomial evaluation:
            //   1. p1 final claim == MLE(h_input, r_p1)  [verifies all phase1 folds]
            //   2. p2 final claim == MLE(h_weights, r_p2) [verifies all phase2 folds]
            //   3. First p1 message sum == sum of input*mult_u products [verifies init]
            if (measure && !validated) {
                // Check 1: phase1 final claim (folded input) vs direct MLE of input.
                fp expected_input_claim = mle_eval(r_p1, h_input, input_padded);
                if (!fp_equal(input_claim, expected_input_claim))
                    throw std::runtime_error("phase1 final claim mismatch vs direct MLE");

                // Check 2: phase2 final claim (folded weight) vs direct MLE of weights.
                fp weight_claim = a2[0];
                fp expected_weight_claim = mle_eval(r_p2, h_weights, weight_padded);
                if (!fp_equal(weight_claim, expected_weight_claim))
                    throw std::runtime_error("phase2 final claim mismatch vs direct MLE");

                // Check 3: first phase1 message sum == direct dot(beta_p1_init, input*mult_u).
                // mult_u (the phase1 "b" array before any folding) = phase1_init result.
                // direct_sum = sum_i h_input[i]*mult_u[i] for i in [0, p*in).
                std::vector<fp> mult_u_full = phase1_init(
                    h_weights, h_beta_g, p, in, out, input_padded);
                fp direct_sum = fp_zero();
                for (int i=0;i<p*in;++i)
                    direct_sum = fp_add(direct_sum, fp_mont_mul(h_input[i], mult_u_full[i]));
                fp msg0_sum = fp_add(p1_msgs[0].v0, p1_msgs[0].v1);
                if (!fp_equal(msg0_sum, direct_sum))
                    throw std::runtime_error("phase1 round0 message sum mismatch vs direct sum");

                validated = true;
            }
        }

        const double n = double(cfg.iterations);
        std::cout << "avg_forward_ms="    << t_fwd      /n << "\n";
        std::cout << "avg_bias_claim_ms=" << t_bias     /n << "\n";
        std::cout << "avg_phase1_init_ms="<< t_p1_init  /n << "\n";
        std::cout << "avg_phase1_rounds_ms=" << t_p1_rounds/n << "\n";
        std::cout << "avg_phase2_init_ms="<< t_p2_init  /n << "\n";
        std::cout << "avg_phase2_rounds_ms=" << t_p2_rounds/n << "\n";
        double total = (t_fwd+t_bias+t_p1_init+t_p1_rounds+t_p2_init+t_p2_rounds)/n;
        std::cout << "avg_total_ms="      << total << "\n";
        std::cout << "validated="         << (validated?"true":"false") << "\n";
        std::cout << "checksum="          << checksum << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        std::cerr << "usage: ./bench [--in 4096] [--out 4096] [--parallel 1] [--iters 1] [--warmup 0] [--seed 1]\n";
        return 1;
    }
}
