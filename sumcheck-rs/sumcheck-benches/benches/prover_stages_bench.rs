//! Stage-level benchmark for the ML sumcheck prover.
//!
//! Measures three distinct latency stages inside `prove_round`:
//!   Stage 0 – prover_init       : deep-copy of all MLE tables
//!   Stage 1 – fix_variables     : folding each MLE table by the verifier's random challenge
//!   Stage 2 – sum generation    : the inner fold loop that builds P(0)..P(d)
//!
//! Run with:
//!   cargo bench --bench prover_stages --features parallel   # parallel build
//!   cargo bench --bench prover_stages                        # serial build

#[macro_use]
extern crate criterion;

use ark_ff::{UniformRand, Zero};
use ark_linear_sumcheck::ml_sumcheck::data_structures::ListOfProductsOfPolynomials;
use ark_linear_sumcheck::ml_sumcheck::protocol::IPForMLSumcheck;
use ark_poly::{DenseMultilinearExtension, MultilinearExtension};
use ark_std::{rc::Rc, test_rng, vec::Vec};
use criterion::{black_box, BenchmarkId, Criterion};
use std::time::{Duration, Instant};

type F = ark_test_curves::bls12_381::Fr;

const NV_VALUES: &[usize] = &[10, 14, 18, 20];
const NUM_PRODUCTS: usize = 2;
const MULTIPLICANDS_PER_PRODUCT: usize = 3;

// ──────────────────────────────────────────────────────────────────────────────
// Helper: build a polynomial with two degree-3 products
// ──────────────────────────────────────────────────────────────────────────────
fn build_poly(nv: usize) -> ListOfProductsOfPolynomials<F> {
    let mut rng = test_rng();
    let mut poly = ListOfProductsOfPolynomials::new(nv);
    for _ in 0..NUM_PRODUCTS {
        let factors: Vec<_> = (0..MULTIPLICANDS_PER_PRODUCT)
            .map(|_| Rc::new(DenseMultilinearExtension::<F>::rand(nv, &mut rng)))
            .collect();
        poly.add_product(factors, F::rand(&mut rng));
    }
    poly
}

// ──────────────────────────────────────────────────────────────────────────────
// Helper: run one full prove (no criterion), returning per-stage durations.
//
// Returns (init_ns, fix_vars_ns_per_round, sum_gen_ns_per_round)
// where each "per_round" vec has length == nv.
// ──────────────────────────────────────────────────────────────────────────────
fn timed_prove(poly: &ListOfProductsOfPolynomials<F>) -> (u64, Vec<u64>, Vec<u64>) {
    let nv = poly.num_variables;

    // Stage 0: prover_init
    let t0 = Instant::now();
    let mut state = IPForMLSumcheck::prover_init(poly);
    let init_ns = t0.elapsed().as_nanos() as u64;

    let mut fix_ns = Vec::with_capacity(nv);
    let mut sum_ns = Vec::with_capacity(nv);

    // We need a series of verifier challenges; generate them up-front with a
    // simple deterministic sequence (benchmarking only – not a real proof).
    let mut rng = test_rng();
    let challenges: Vec<F> = (0..nv).map(|_| F::rand(&mut rng)).collect();

    for round in 0..nv {
        // ── Stage 1: fix_variables ────────────────────────────────────────────
        // Only rounds 1..nv apply fix_variables; round 0 has no verifier msg.
        let fix_elapsed = if round > 0 {
            let r = challenges[round - 1];
            let t = Instant::now();
            // Mirror exactly what prove_round does when v_msg is Some.
            for mle in state.flattened_ml_extensions.iter_mut() {
                *mle = mle.fix_variables(&[r]);
            }
            t.elapsed().as_nanos() as u64
        } else {
            0
        };
        fix_ns.push(fix_elapsed);

        // Advance the internal round counter (prove_round increments it).
        state.round = round + 1;

        // ── Stage 2: sum generation ───────────────────────────────────────────
        // We inline the sum-generation logic so we can time it independently.
        let i = state.round;
        let nv_inner = state.num_vars;
        let degree = state.max_multiplicands;

        let t = Instant::now();
        let mut products_sum = vec![F::zero(); degree + 1];
        let mut product = vec![F::zero(); degree + 1];
        for b in 0..(1usize << (nv_inner - i)) {
            for (coefficient, products) in &state.list_of_products {
                product.fill(*coefficient);
                for &jth in products {
                    let table = &state.flattened_ml_extensions[jth];
                    let mut start = table[b << 1];
                    let step = table[(b << 1) + 1] - start;
                    for p in product.iter_mut() {
                        *p *= start;
                        start += step;
                    }
                }
                for t in 0..=degree {
                    products_sum[t] += product[t];
                }
            }
        }
        let sum_elapsed = t.elapsed().as_nanos() as u64;
        black_box(&products_sum);
        sum_ns.push(sum_elapsed);
    }

    (init_ns, fix_ns, sum_ns)
}

// ──────────────────────────────────────────────────────────────────────────────
// Criterion benchmarks
// ──────────────────────────────────────────────────────────────────────────────

/// Stage 0: prover_init only
fn bench_init(c: &mut Criterion) {
    let mut group = c.benchmark_group("Stage0_prover_init");
    group.sample_size(20);
    for &nv in NV_VALUES {
        let poly = build_poly(nv);
        group.bench_with_input(BenchmarkId::new("nv", nv), &nv, |b, _| {
            b.iter(|| IPForMLSumcheck::prover_init(black_box(&poly)));
        });
    }
    group.finish();
}

/// Stage 1: fix_variables across all rounds (total cost over all nv rounds)
fn bench_fix_variables_total(c: &mut Criterion) {
    let mut group = c.benchmark_group("Stage1_fix_variables_total");
    group.sample_size(20);
    for &nv in NV_VALUES {
        let poly = build_poly(nv);
        group.bench_with_input(BenchmarkId::new("nv", nv), &nv, |b, _| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut rng = test_rng();
                    let mut state = IPForMLSumcheck::prover_init(&poly);
                    for round in 1..nv {
                        let r = F::rand(&mut rng);
                        let t = Instant::now();
                        for mle in state.flattened_ml_extensions.iter_mut() {
                            *mle = mle.fix_variables(&[r]);
                        }
                        total += t.elapsed();
                        // advance state round counter to keep table sizes correct
                        state.round = round;
                    }
                }
                total
            });
        });
    }
    group.finish();
}

/// Stage 2: sum generation across all rounds (total cost over all nv rounds)
fn bench_sum_gen_total(c: &mut Criterion) {
    let mut group = c.benchmark_group("Stage2_sum_gen_total");
    group.sample_size(20);
    for &nv in NV_VALUES {
        let poly = build_poly(nv);
        group.bench_with_input(BenchmarkId::new("nv", nv), &nv, |b, _| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let mut rng = test_rng();
                    let mut state = IPForMLSumcheck::prover_init(&poly);
                    for round in 0..nv {
                        // apply fix_variables (not timed here)
                        if round > 0 {
                            let r = F::rand(&mut rng);
                            for mle in state.flattened_ml_extensions.iter_mut() {
                                *mle = mle.fix_variables(&[r]);
                            }
                        }
                        state.round = round + 1;
                        let i = state.round;
                        let nv_inner = state.num_vars;
                        let degree = state.max_multiplicands;

                        let t = Instant::now();
                        let mut products_sum = vec![F::zero(); degree + 1];
                        let mut product = vec![F::zero(); degree + 1];
                        for b in 0..(1usize << (nv_inner - i)) {
                            for (coefficient, products) in &state.list_of_products {
                                product.fill(*coefficient);
                                for &jth in products {
                                    let table = &state.flattened_ml_extensions[jth];
                                    let mut start = table[b << 1];
                                    let step = table[(b << 1) + 1] - start;
                                    for p in product.iter_mut() {
                                        *p *= start;
                                        start += step;
                                    }
                                }
                                for t2 in 0..=degree {
                                    products_sum[t2] += product[t2];
                                }
                            }
                        }
                        total += t.elapsed();
                        black_box(&products_sum);
                    }
                }
                total
            });
        });
    }
    group.finish();
}

/// Full prove end-to-end (matches existing ml_sumcheck_bench for comparison)
fn bench_prove_e2e(c: &mut Criterion) {
    use ark_linear_sumcheck::ml_sumcheck::MLSumcheck;
    let mut group = c.benchmark_group("Stage_E2E_prove");
    group.sample_size(10);
    for &nv in NV_VALUES {
        let poly = build_poly(nv);
        group.bench_with_input(BenchmarkId::new("nv", nv), &nv, |b, _| {
            b.iter(|| MLSumcheck::prove(black_box(&poly)));
        });
    }
    group.finish();
}

/// Print a human-readable stage breakdown table (runs once, not a criterion bench)
fn print_stage_breakdown(c: &mut Criterion) {
    let mut group = c.benchmark_group("StageBreakdown_summary");
    group.sample_size(10);

    // Run timed_prove a few times and average
    for &nv in NV_VALUES {
        let poly = build_poly(nv);
        const REPS: usize = 5;
        let mut init_total: u64 = 0;
        let mut fix_total: u64 = 0;
        let mut sum_total: u64 = 0;

        for _ in 0..REPS {
            let (init_ns, fix_ns, sum_ns) = timed_prove(&poly);
            init_total += init_ns;
            fix_total += fix_ns.iter().sum::<u64>();
            sum_total += sum_ns.iter().sum::<u64>();
        }

        let init_avg = init_total / REPS as u64;
        let fix_avg = fix_total / REPS as u64;
        let sum_avg = sum_total / REPS as u64;
        let total_avg = init_avg + fix_avg + sum_avg;

        println!(
            "\n┌─── Stage Breakdown  nv={} ({} products × {} multiplicands) ─────────────",
            nv, NUM_PRODUCTS, MULTIPLICANDS_PER_PRODUCT
        );
        println!(
            "│  Stage 0  prover_init      {:>10} µs  ({:4.1}%)",
            init_avg / 1_000,
            100.0 * init_avg as f64 / total_avg as f64
        );
        println!(
            "│  Stage 1  fix_variables    {:>10} µs  ({:4.1}%)  [{} rounds × {} MLEs]",
            fix_avg / 1_000,
            100.0 * fix_avg as f64 / total_avg as f64,
            nv,
            NUM_PRODUCTS * MULTIPLICANDS_PER_PRODUCT
        );
        println!(
            "│  Stage 2  sum_generation   {:>10} µs  ({:4.1}%)  [halving table each round]",
            sum_avg / 1_000,
            100.0 * sum_avg as f64 / total_avg as f64
        );
        println!("│  ─────────────────────────────────────────────────────");
        println!("│  Total                     {:>10} µs", total_avg / 1_000);
        println!("└────────────────────────────────────────────────────────");
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_init,
    bench_fix_variables_total,
    bench_sum_gen_total,
    bench_prove_e2e,
    print_stage_breakdown,
);
criterion_main!(benches);
