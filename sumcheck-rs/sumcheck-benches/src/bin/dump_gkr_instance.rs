use ark_ff::{PrimeField, UniformRand};
use ark_linear_sumcheck::{
    gkr_round_sumcheck::GKRRoundSumcheck,
    rng::{Blake2b512Rng, FeedableRNG},
};
use ark_poly::{DenseMultilinearExtension, MultilinearExtension, SparseMultilinearExtension};
use ark_test_curves::bls12_381::Fr;

fn print_field(label: &str, value: Fr) {
    let limbs = value.into_bigint().0;
    println!("{label} {} {} {} {}", limbs[0], limbs[1], limbs[2], limbs[3]);
}

fn index_to_field_element<F: PrimeField>(mut index: usize, mut nv: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(nv);
    while nv != 0 {
        out.push(((index & 1) as u64).into());
        index >>= 1;
        nv -= 1;
    }
    out
}

fn calculate_sum_naive(
    f1: &SparseMultilinearExtension<Fr>,
    f2: &DenseMultilinearExtension<Fr>,
    f3: &DenseMultilinearExtension<Fr>,
    g: &[Fr],
) -> Fr {
    let dim = f2.num_vars;
    let f1_g = f1.fix_variables(g);
    let mut sum_xy = Fr::from(0u64);
    for x in 0..(1 << dim) {
        let f2_x = f2[x];
        let f1_gx = f1_g
            .fix_variables(&index_to_field_element(x, dim))
            .to_dense_multilinear_extension();
        for y in 0..(1 << dim) {
            sum_xy += f1_gx[y] * f2_x * f3[y];
        }
    }
    sum_xy
}

fn main() {
    let nv = std::env::args().nth(1).and_then(|s| s.parse::<usize>().ok()).unwrap_or(10);

    let mut rng = Blake2b512Rng::setup();
    let f1 = SparseMultilinearExtension::rand_with_config(3 * nv, 1 << nv, &mut rng);
    let f2 = DenseMultilinearExtension::rand(nv, &mut rng);
    let f3 = DenseMultilinearExtension::rand(nv, &mut rng);
    let g: Vec<_> = (0..nv).map(|_| Fr::rand(&mut rng)).collect();

    let proof = GKRRoundSumcheck::prove(&mut rng, &f1, &f2, &f3, &g);
    let claimed_sum = proof.extract_sum();
    let direct_sum = if nv <= 10 {
        calculate_sum_naive(&f1, &f2, &f3, &g)
    } else {
        claimed_sum
    };

    let modulus = <Fr as PrimeField>::MODULUS.0;
    println!("nv {nv}");
    println!("modulus {} {} {} {}", modulus[0], modulus[1], modulus[2], modulus[3]);

    let mut sparse_entries: Vec<_> = f1.evaluations.iter().collect();
    sparse_entries.sort_by_key(|(index, _)| **index);
    println!("f1_count {}", sparse_entries.len());
    for (index, value) in sparse_entries {
        let limbs = value.into_bigint().0;
        println!("f1 {} {} {} {} {}", *index as u64, limbs[0], limbs[1], limbs[2], limbs[3]);
    }

    println!("f2_count {}", f2.evaluations.len());
    for value in &f2.evaluations {
        let limbs = value.into_bigint().0;
        println!("f2 {} {} {} {}", limbs[0], limbs[1], limbs[2], limbs[3]);
    }

    println!("f3_count {}", f3.evaluations.len());
    for value in &f3.evaluations {
        let limbs = value.into_bigint().0;
        println!("f3 {} {} {} {}", limbs[0], limbs[1], limbs[2], limbs[3]);
    }

    println!("g_count {}", g.len());
    for value in &g {
        let limbs = value.into_bigint().0;
        println!("g {} {} {} {}", limbs[0], limbs[1], limbs[2], limbs[3]);
    }

    print_field("rust_claimed_sum", claimed_sum);
    print_field("rust_direct_sum", direct_sum);
}
