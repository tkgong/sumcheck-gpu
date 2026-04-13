#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "global_var.hpp"
#include "prover.hpp"
#include "utils.hpp"
#include <mcl/bls12_381.hpp>

vector<std::string> output_tb(16, "");

namespace {

struct Config {
    uint64_t parallel = 1;
    uint64_t in_features = 1024;
    uint64_t out_features = 1024;
    uint64_t iterations = 20;
    uint64_t warmup = 5;
    uint64_t seed = 1;
};

struct Stats {
    double build_fc_sec = 0.0;
    double forward_sec = 0.0;
    double vres_sec = 0.0;
    double sumcheck_init_all_sec = 0.0;
    double sumcheck_init_layer_sec = 0.0;
    double phase1_init_sec = 0.0;
    double phase1_rounds_sec = 0.0;
    double phase1_finalize_sec = 0.0;
    double phase2_init_sec = 0.0;
    double phase2_rounds_sec = 0.0;
    double phase2_finalize_sec = 0.0;
    uint64_t phase1_round_count = 0;
    uint64_t phase2_round_count = 0;
    uint64_t checksum = 0;
};

class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : state(seed) {}

    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

private:
    uint64_t state;
};

Config parseArgs(int argc, char **argv) {
    Config cfg;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 >= argc) throw std::runtime_error(std::string("missing value after ") + argv[i]);
        const std::string key = argv[i];
        const uint64_t value = std::stoull(argv[i + 1]);
        if (key == "--parallel") cfg.parallel = value;
        else if (key == "--in") cfg.in_features = value;
        else if (key == "--out") cfg.out_features = value;
        else if (key == "--iters") cfg.iterations = value;
        else if (key == "--warmup") cfg.warmup = value;
        else if (key == "--seed") cfg.seed = value;
        else throw std::runtime_error("unknown flag: " + key);
    }
    if (!cfg.parallel || !cfg.in_features || !cfg.out_features || !cfg.iterations) {
        throw std::runtime_error("parallel, in, out, and iters must all be > 0");
    }
    return cfg;
}

F randomField(SplitMix64 &rng) {
    F x;
    x.setStr(std::to_string(static_cast<unsigned long long>(rng.next() & 0x7fffffffULL)));
    if (rng.next() & 1ULL) x = -x;
    return x;
}

double secondsSince(const std::chrono::high_resolution_clock::time_point &t0) {
    return std::chrono::duration_cast<std::chrono::duration<double>>(
               std::chrono::high_resolution_clock::now() - t0)
        .count();
}

void fillWitness(prover &p, const Config &cfg, SplitMix64 &rng) {
    const uint64_t input_len = cfg.parallel * cfg.in_features;
    const uint64_t weight_len = cfg.out_features * cfg.in_features;
    const uint64_t bias_len = cfg.out_features;
    const uint64_t total_len = input_len + weight_len + bias_len;
    p.val[0].resize(total_len);
    for (uint64_t i = 0; i < total_len; ++i) p.val[0][i] = randomField(rng);
}

layer buildOriginalFcLayer(const Config &cfg) {
    layer circuit;
    const uint64_t output_size = cfg.parallel * cfg.out_features;
    const uint64_t input_len = cfg.parallel * cfg.in_features;
    const uint64_t weight_base = input_len;
    const uint64_t bias_base = input_len + cfg.out_features * cfg.in_features;

    initLayer(circuit, output_size, layerType::FCONN);
    circuit.need_phase2 = true;

    for (uint64_t p = 0; p < cfg.parallel; ++p) {
        for (uint64_t co = 0; co < cfg.out_features; ++co) {
            uint64_t g = matIdx(p, co, cfg.out_features);
            circuit.uni_gates.emplace_back(g, bias_base + co, 0, 0);
            for (uint64_t ci = 0; ci < cfg.in_features; ++ci) {
                uint64_t u = matIdx(p, ci, cfg.in_features);
                uint64_t v = weight_base + matIdx(co, ci, cfg.in_features);
                circuit.bin_gates.emplace_back(g, u, v, 0, 0);
            }
        }
    }
    return circuit;
}

void calcNormalLayerExact(prover &p, const layer &circuit, uint64_t layer_id) {
    p.val[layer_id].resize(circuit.size);
    for (auto &x : p.val[layer_id]) x.clear();

    for (const auto &gate : circuit.uni_gates) {
        p.val[layer_id].at(gate.g) =
            p.val[layer_id].at(gate.g) + p.val[gate.lu].at(gate.u) * p.C.two_mul[gate.sc];
    }

    for (const auto &gate : circuit.bin_gates) {
        uint8_t bin_lu = gate.getLayerIdU(layer_id);
        uint8_t bin_lv = gate.getLayerIdV(layer_id);
        p.val[layer_id].at(gate.g) = p.val[layer_id].at(gate.g) +
                                     p.val[bin_lu].at(gate.u) * p.val[bin_lv].at(gate.v) *
                                         p.C.two_mul[gate.sc];
    }

    for (uint64_t g = 0; g < circuit.size; ++g) {
        p.val[layer_id].at(g) = p.val[layer_id].at(g) * circuit.scale;
    }
}

std::vector<F> randomVector(size_t n, SplitMix64 &rng) {
    std::vector<F> out(n);
    for (auto &x : out) x = randomField(rng);
    return out;
}

uint64_t checksumFieldVec(const std::vector<F> &vec) {
    uint64_t acc = 0;
    for (const auto &x : vec) {
        acc ^= std::hash<std::string>{}(x.getStr());
        acc = (acc << 7) | (acc >> 57);
    }
    return acc;
}

Stats runBench(const Config &cfg) {
    initPairing(mcl::BLS12_381);

    Stats total;
    layer original_fc;

    const auto build_start = std::chrono::high_resolution_clock::now();
    prover p;
    p.C.init(220, 2);
    p.val.resize(2);

    const uint64_t input_len = cfg.parallel * cfg.in_features;
    const uint64_t weight_len = cfg.out_features * cfg.in_features;
    const uint64_t bias_len = cfg.out_features;
    const uint64_t total_input_size = input_len + weight_len + bias_len;
    initLayer(p.C.circuit[0], total_input_size, layerType::INPUT);

    original_fc = buildOriginalFcLayer(cfg);
    p.C.circuit[1] = original_fc;
    p.C.initSubset();
    total.build_fc_sec = secondsSince(build_start);

    SplitMix64 rng(cfg.seed);
    for (uint64_t iter = 0; iter < cfg.warmup + cfg.iterations; ++iter) {
        p.val.clear();
        p.val.resize(2);
        fillWitness(p, cfg, rng);

        const auto forward_start = std::chrono::high_resolution_clock::now();
        calcNormalLayerExact(p, original_fc, 1);
        const double forward_sec = secondsSince(forward_start);

        p.init();
        p.prove_timer.clear();
        p.sc_latency = {};

        std::vector<F> r_out = randomVector(p.C.circuit[1].bit_length, rng);

        const auto vres_start = std::chrono::high_resolution_clock::now();
        (void)p.Vres(r_out.begin(), p.C.circuit[1].size, p.C.circuit[1].bit_length);
        const double vres_sec = secondsSince(vres_start);

        p.sumcheckInitAll(r_out.begin());
        p.sumcheckInit(F_ONE, F_ZERO);
        p.sumcheckInitPhase1(F_ONE);

        F prev = F_ZERO;
        std::vector<F> r_u = randomVector(p.C.circuit[1].max_bl_u, rng);
        for (int j = 0; j < p.C.circuit[1].max_bl_u; ++j) {
            (void)p.sumcheckUpdate1(prev);
            prev = r_u[j];
        }
        F claim_u0, claim_u1;
        p.sumcheckFinalize1(prev, claim_u0, claim_u1);

        p.sumcheckInitPhase2();
        prev = F_ZERO;
        std::vector<F> r_v = randomVector(p.C.circuit[1].max_bl_v, rng);
        for (int j = 0; j < p.C.circuit[1].max_bl_v; ++j) {
            (void)p.sumcheckUpdate2(prev);
            prev = r_v[j];
        }
        F claim_v0, claim_v1;
        p.sumcheckFinalize2(prev, claim_v0, claim_v1);

        if (iter >= cfg.warmup) {
            total.forward_sec += forward_sec;
            total.vres_sec += vres_sec;
            total.sumcheck_init_all_sec += p.sc_latency.sumcheck_init_all;
            total.sumcheck_init_layer_sec += p.sc_latency.sumcheck_init_layer;
            total.phase1_init_sec += p.sc_latency.phase1_init;
            total.phase1_rounds_sec += p.sc_latency.phase1_rounds;
            total.phase1_finalize_sec += p.sc_latency.phase1_finalize;
            total.phase2_init_sec += p.sc_latency.phase2_init;
            total.phase2_rounds_sec += p.sc_latency.phase2_rounds;
            total.phase2_finalize_sec += p.sc_latency.phase2_finalize;
            total.phase1_round_count += p.sc_latency.phase1_round_count;
            total.phase2_round_count += p.sc_latency.phase2_round_count;
            total.checksum ^= checksumFieldVec(p.val[1]);
            total.checksum ^= std::hash<std::string>{}(claim_u0.getStr());
            total.checksum ^= std::hash<std::string>{}(claim_u1.getStr());
            total.checksum ^= std::hash<std::string>{}(claim_v0.getStr());
            total.checksum ^= std::hash<std::string>{}(claim_v1.getStr());
        }
    }

    return total;
}

double micros(double sec) { return sec * 1e6; }

}  // namespace

int main(int argc, char **argv) {
    try {
        const Config cfg = parseArgs(argc, argv);
        const Stats stats = runBench(cfg);
        const double iters = static_cast<double>(cfg.iterations);

        std::cout << std::fixed << std::setprecision(2);
        std::cout << "config parallel=" << cfg.parallel << " in=" << cfg.in_features
                  << " out=" << cfg.out_features << " iters=" << cfg.iterations
                  << " warmup=" << cfg.warmup << " seed=" << cfg.seed << "\n";
        std::cout << "mean_build_fc_us=" << micros(stats.build_fc_sec) << "\n";
        std::cout << "mean_forward_us=" << micros(stats.forward_sec) / iters << "\n";
        std::cout << "mean_vres_us=" << micros(stats.vres_sec) / iters << "\n";
        std::cout << "mean_sumcheck_init_all_us=" << micros(stats.sumcheck_init_all_sec) / iters << "\n";
        std::cout << "mean_sumcheck_init_layer_us=" << micros(stats.sumcheck_init_layer_sec) / iters << "\n";
        std::cout << "mean_phase1_init_us=" << micros(stats.phase1_init_sec) / iters << "\n";
        std::cout << "mean_phase1_rounds_us=" << micros(stats.phase1_rounds_sec) / iters << "\n";
        std::cout << "mean_phase1_finalize_us=" << micros(stats.phase1_finalize_sec) / iters << "\n";
        std::cout << "mean_phase2_init_us=" << micros(stats.phase2_init_sec) / iters << "\n";
        std::cout << "mean_phase2_rounds_us=" << micros(stats.phase2_rounds_sec) / iters << "\n";
        std::cout << "mean_phase2_finalize_us=" << micros(stats.phase2_finalize_sec) / iters << "\n";
        std::cout << "mean_phase1_round_count=" << (static_cast<double>(stats.phase1_round_count) / iters) << "\n";
        std::cout << "mean_phase2_round_count=" << (static_cast<double>(stats.phase2_round_count) / iters) << "\n";
        std::cout << "checksum=" << stats.checksum << "\n";
        std::cout << "\n";
        std::cout << "This benchmark uses the original C++ field type, circuit structs, subset init, "
                     "and prover sumcheck routines.\n";
        return 0;
    } catch (const std::exception &ex) {
        std::cerr << "error: " << ex.what() << "\n";
        std::cerr << "usage: ./fc_bench_exact --parallel 1 --in 1024 --out 1024 --iters 20 --warmup 5 --seed 1\n";
        return 1;
    }
}
