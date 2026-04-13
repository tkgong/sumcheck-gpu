// dump_testvec.rs
//
// Generates a deterministic test vector for the MLE sumcheck GPU prover and
// prints it to stdout.  Redirect to a file and feed to the CUDA verifier:
//
//   cargo run --bin dump_testvec > ../sumcheck-cuda/mle/rust_testvec.txt
//
// Format (one field element per line, 4 little-endian hex u64 limbs):
//   Line 1          : nv (decimal integer)
//   Next 6*2^nv     : MLE table data (mle0 first, row-major)
//   Next 2          : product coefficients
//   Next nv         : verifier challenges (challenge[i] is applied before round i+1)
//   Next nv*(deg+1) : prover messages, round-major then eval-point-major

use ark_ff::PrimeField;
use ark_poly::DenseMultilinearExtension;
use ark_std::{rc::Rc, UniformRand};
use ark_test_curves::bls12_381::Fr;

use ark_sumcheck::ml_sumcheck::data_structures::ListOfProductsOfPolynomials;
use ark_sumcheck::ml_sumcheck::protocol::verifier::VerifierMsg;
use ark_sumcheck::ml_sumcheck::protocol::IPForMLSumcheck;

fn emit(f: &Fr) {
    let b = f.into_bigint();
    // b.0 is [u64; 4] with b.0[0] as the least-significant limb
    println!("{:016x} {:016x} {:016x} {:016x}", b.0[0], b.0[1], b.0[2], b.0[3]);
}

fn main() {
    let nv: usize = 4;
    let num_mle: usize = 6;
    // product 0 -> MLEs [0,1,2],  product 1 -> MLEs [3,4,5]  (matches CUDA hardcode)
    let prod_mle: [[usize; 3]; 2] = [[0, 1, 2], [3, 4, 5]];

    let mut rng = ark_std::test_rng(); // ChaCha20Rng::from_seed([0u8;32]) — fully deterministic

    // ── 1. Generate MLE tables ──────────────────────────────────────────────
    let raw_tables: Vec<Vec<Fr>> = (0..num_mle)
        .map(|_| (0..(1usize << nv)).map(|_| Fr::rand(&mut rng)).collect())
        .collect();

    // ── 2. Generate product coefficients ───────────────────────────────────
    let coeffs: Vec<Fr> = (0..2).map(|_| Fr::rand(&mut rng)).collect();

    // ── 3. Generate verifier challenges (independent, pre-determined) ───────
    let challenges: Vec<Fr> = (0..nv).map(|_| Fr::rand(&mut rng)).collect();

    // ── 4. Build the polynomial structure expected by the Rust prover ───────
    let mle_rcs: Vec<Rc<DenseMultilinearExtension<Fr>>> = raw_tables
        .iter()
        .map(|t| Rc::new(DenseMultilinearExtension::from_evaluations_vec(nv, t.clone())))
        .collect();

    let mut poly = ListOfProductsOfPolynomials::new(nv);
    for (p, coeff) in coeffs.iter().enumerate() {
        poly.add_product(prod_mle[p].iter().map(|&i| mle_rcs[i].clone()), *coeff);
    }

    // ── 5. Run the Rust prover, injecting our challenges as verifier msgs ───
    let mut prover_state = IPForMLSumcheck::prover_init(&poly);
    let mut prover_msgs: Vec<Vec<Fr>> = Vec::new();

    for round in 0..nv {
        let vm: Option<VerifierMsg<Fr>> = if round == 0 {
            None
        } else {
            Some(VerifierMsg {
                randomness: challenges[round - 1],
            })
        };
        let msg = IPForMLSumcheck::prove_round(&mut prover_state, &vm);
        prover_msgs.push(msg.evaluations);
    }

    // ── 6. Emit the test vector ─────────────────────────────────────────────
    println!("{}", nv);

    // Tables: 6 * 2^nv field elements, mle-major order
    for table in &raw_tables {
        for elem in table {
            emit(elem);
        }
    }

    // Coefficients
    for c in &coeffs {
        emit(c);
    }

    // Challenges
    for ch in &challenges {
        emit(ch);
    }

    // Prover messages: nv rounds × (degree+1) evals  (degree = num_mle/2 = 3)
    for evals in &prover_msgs {
        for e in evals {
            emit(e);
        }
    }
}
