#[macro_use]
extern crate criterion;

use ark_ff::Field;
use ark_linear_sumcheck::{
    gkr_round_sumcheck::{initialize_phase_one, initialize_phase_two, start_phase1_sumcheck, start_phase2_sumcheck},
    ml_sumcheck::protocol::{IPForMLSumcheck, PolynomialInfo},
    rng::{Blake2b512Rng, FeedableRNG},
};
use ark_poly::{DenseMultilinearExtension, MultilinearExtension, SparseMultilinearExtension};
use ark_std::ops::Range;
use criterion::{black_box, BenchmarkId, Criterion};

const NUM_VARIABLES_RANGE: Range<usize> = 10..22;

fn stage_bench<F: Field>(c: &mut Criterion) {
    let mut rng = Blake2b512Rng::setup();

    // --- Stage 1: initialize_phase_one ---
    {
        let mut group = c.benchmark_group("Stage1_InitPhaseOne");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                b.iter(|| initialize_phase_one(black_box(&f1), black_box(&f3), black_box(&g)));
            });
        }
    }

    // --- Stage 2: Phase 1 sumcheck rounds ---
    {
        let mut group = c.benchmark_group("Stage2_Phase1Rounds");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f2 = DenseMultilinearExtension::rand(nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let (h_g, _f1_g) = initialize_phase_one(&f1, &f3, &g);
                b.iter(|| {
                    let mut ps = start_phase1_sumcheck(black_box(&h_g), black_box(&f2));
                    let mut vm = None;
                    let mut u = Vec::with_capacity(nv);
                    for _ in 0..nv {
                        let pm = IPForMLSumcheck::prove_round(&mut ps, &vm);
                        rng.feed(&pm).unwrap();
                        let v = IPForMLSumcheck::sample_round(&mut rng);
                        vm = Some(v.clone());
                        u.push(v.randomness);
                    }
                    u
                });
            });
        }
    }

    // --- Stage 3: initialize_phase_two ---
    {
        let mut group = c.benchmark_group("Stage3_InitPhaseTwo");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let (_h_g, f1_g) = initialize_phase_one(&f1, &f3, &g);
                let u: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                b.iter(|| initialize_phase_two(black_box(&f1_g), black_box(&u)));
            });
        }
    }

    // --- Stage 4: Phase 2 sumcheck rounds ---
    {
        let mut group = c.benchmark_group("Stage4_Phase2Rounds");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f2 = DenseMultilinearExtension::rand(nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let (_h_g, f1_g) = initialize_phase_one(&f1, &f3, &g);
                let u: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let f1_gu = initialize_phase_two(&f1_g, &u);
                let f2_u = f2.evaluate(&u).unwrap();
                b.iter(|| {
                    let mut ps = start_phase2_sumcheck(black_box(&f1_gu), black_box(&f3), black_box(f2_u));
                    let mut vm = None;
                    let mut v = Vec::with_capacity(nv);
                    for _ in 0..nv {
                        let pm = IPForMLSumcheck::prove_round(&mut ps, &vm);
                        rng.feed(&pm).unwrap();
                        let r = IPForMLSumcheck::sample_round(&mut rng);
                        vm = Some(r.clone());
                        v.push(r.randomness);
                    }
                    v
                });
            });
        }
    }

    // --- Verify Stage 1: Phase 1 verify rounds ---
    {
        let mut group = c.benchmark_group("Verify_Stage1_Phase1Rounds");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f2 = DenseMultilinearExtension::rand(nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                // build phase1 msgs
                let (h_g, _) = initialize_phase_one(&f1, &f3, &g);
                let mut ps = start_phase1_sumcheck(&h_g, &f2);
                let mut pvm = None;
                let mut phase1_msgs = Vec::with_capacity(nv);
                for _ in 0..nv {
                    let pm = IPForMLSumcheck::prove_round(&mut ps, &pvm);
                    rng.feed(&pm).unwrap();
                    let v = IPForMLSumcheck::sample_round(&mut rng);
                    pvm = Some(v.clone());
                    phase1_msgs.push(pm);
                }
                let claimed_sum = F::zero();
                b.iter(|| {
                    let mut vs = IPForMLSumcheck::verifier_init(&PolynomialInfo {
                        max_multiplicands: 2,
                        num_variables: nv,
                    });
                    for pm in &phase1_msgs {
                        rng.feed(pm).unwrap();
                        IPForMLSumcheck::verify_round((*pm).clone(), &mut vs, &mut rng);
                    }
                    let _ = IPForMLSumcheck::check_and_generate_subclaim(vs, black_box(claimed_sum));
                });
            });
        }
    }

    // --- Verify Stage 2: Phase 2 verify rounds ---
    {
        let mut group = c.benchmark_group("Verify_Stage2_Phase2Rounds");
        group.sample_size(10);
        for nv in NUM_VARIABLES_RANGE {
            group.bench_with_input(BenchmarkId::new("GKR", nv), &nv, |b, &nv| {
                let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
                let f2 = DenseMultilinearExtension::rand(nv, &mut rng);
                let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
                let g: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let (_, f1_g) = initialize_phase_one(&f1, &f3, &g);
                let u: Vec<_> = (0..nv).map(|_| F::rand(&mut rng)).collect();
                let f1_gu = initialize_phase_two(&f1_g, &u);
                let f2_u = f2.evaluate(&u).unwrap();
                let mut ps = start_phase2_sumcheck(&f1_gu, &f3, f2_u);
                let mut pvm = None;
                let mut phase2_msgs = Vec::with_capacity(nv);
                for _ in 0..nv {
                    let pm = IPForMLSumcheck::prove_round(&mut ps, &pvm);
                    rng.feed(&pm).unwrap();
                    let v = IPForMLSumcheck::sample_round(&mut rng);
                    pvm = Some(v.clone());
                    phase2_msgs.push(pm);
                }
                let claimed_sum = F::zero();
                b.iter(|| {
                    let mut vs = IPForMLSumcheck::verifier_init(&PolynomialInfo {
                        max_multiplicands: 2,
                        num_variables: nv,
                    });
                    for pm in &phase2_msgs {
                        rng.feed(pm).unwrap();
                        IPForMLSumcheck::verify_round((*pm).clone(), &mut vs, &mut rng);
                    }
                    let _ = IPForMLSumcheck::check_and_generate_subclaim(vs, black_box(claimed_sum));
                });
            });
        }
    }
}

fn bench_bls_381(c: &mut Criterion) {
    stage_bench::<ark_test_curves::bls12_381::Fr>(c);
}

criterion_group!(benches, bench_bls_381);
criterion_main!(benches);
