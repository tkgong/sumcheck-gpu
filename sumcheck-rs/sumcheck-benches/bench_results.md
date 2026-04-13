# ML Sumcheck Prover – Stage Latency Benchmark

**Field:** BLS12-381 scalar field (Fr, 255-bit)  
**Polynomial:** 2 products × 3 multiplicands each (degree-3 univariate per round)  
**Tool:** Criterion 0.3, `--profile bench` (opt-level 3, thin-LTO, no debug-assertions)  
**Feature flags:** serial (no `parallel` feature)

---

## Stage Definitions

| Stage | Description | Source |
|-------|-------------|--------|
| **Stage 0 – `prover_init`** | Deep-copies all 6 `DenseMultilinearExtension` tables from `Rc<_>` into owned `Vec<F>`. Work: `6 × 2^nv` field-element copies. | `prover.rs:55-59` |
| **Stage 1 – `fix_variables`** | Each round folds every MLE table in half by evaluating at the verifier challenge `r`. Runs `nv−1` times × 6 MLEs. Total: `6 × (2^nv − 1)` field ops. | `prover.rs:87-89` |
| **Stage 2 – sum generation** | Inner loop: iterates over `2^(nv−i)` hypercube points, accumulates `P(0)…P(d)` using a step-interpolation trick. Total: `≈ 2 × 2^nv × (d+1)` field multiplications. | `prover.rs:110-132` |

---

## Raw Measurements (Criterion mean ± std dev)

### Stage 0 – `prover_init`

| nv | Mean | Std Dev | 95% CI |
|----|------|---------|--------|
| 10 |   7.80 µs |    1.9 ns | [7.803, 7.805] µs |
| 14 | 725.3  µs |  632   ns | [725.1, 725.6] µs |
| 18 |  17.32 ms |  157   µs | [17.26, 17.39] ms |
| 20 |  70.05 ms | 2042   µs | [69.56, 70.97] ms |

### Stage 1 – `fix_variables` (total across all rounds)

| nv | Mean | Std Dev | 95% CI |
|----|------|---------|--------|
| 10 |  191.8  µs |    401 ns | [191.6, 191.9] µs |
| 14 |    3.60 ms |   4.25 µs | [3.597, 3.600] ms |
| 18 |   68.26 ms |    612 µs | [68.09, 68.56] ms |
| 20 |  343.57 ms |    453 µs | [343.4, 343.8] ms |

### Stage 2 – sum generation (total across all rounds)

| nv | Mean | Std Dev | 95% CI |
|----|------|---------|--------|
| 10 |  701.7  µs |   1.70 µs | [700.9, 702.4] µs |
| 14 |   11.80 ms |  10.76 µs | [11.80, 11.81] ms |
| 18 |  188.03 ms |    214 µs | [187.9, 188.1] ms |
| 20 |  770.49 ms |   3.84 ms | [768.8, 772.1] ms |

### End-to-end `MLSumcheck::prove` (includes transcript hashing overhead)

| nv | Mean | Std Dev | 95% CI |
|----|------|---------|--------|
| 10 |   0.995 ms |   1.92 µs | [0.993, 0.996] ms |
| 14 |   16.42 ms |  80.2  µs | [16.37, 16.46] ms |
| 18 |  276.9  ms |   3.40 ms | [275.4, 279.2] ms |
| 20 |  1212.2 ms |   4.24 ms | [1209.7, 1214.7] ms |

---

## Stage Share of Total (init + fix + sum = 100%)

| nv | Stage 0 init | Stage 1 fix_vars | Stage 2 sum_gen | Stages total | E2E overhead |
|----|-------------|-----------------|-----------------|--------------|-------------|
| 10 |  0.9% (7.8 µs)   | 21.3% (192 µs) | 77.9% (702 µs)  |   901 µs  |  +10% (93 µs transcript) |
| 14 |  4.5% (725 µs)   | 22.3% (3.60 ms)| 73.2% (11.80 ms)|  16.13 ms |  +1.8% (0.29 ms) |
| 18 |  6.3% (17.3 ms)  | 24.9% (68.3 ms)| 68.7% (188.0 ms)| 273.6 ms  |  +1.2% (3.3 ms) |
| 20 |  5.9% (70.0 ms)  | 29.0% (343.6 ms)| 65.1% (770.5 ms)| 1184.1 ms |  +2.4% (28.1 ms) |

---

## Scaling Analysis

All three stages are asymptotically `O(2^nv)`.

### Observed scaling ratios (nv=20 vs nv=10, i.e. 1024× larger input)

| Stage | Expected ratio (2^10) | Observed ratio | Note |
|-------|-----------------------|---------------|------|
| Stage 0 init    | 1024× | **8,980×** | Dominated by memory bandwidth; cache miss penalty grows super-linearly at large nv |
| Stage 1 fix_vars | 1024× | **1,790×** | Sum over rounds: `Σ 2^(nv-i)` ≈ `2^nv`, plus nv factor in round count (~2×) |
| Stage 2 sum_gen | 1024× | **1,097×** | Near-ideal linear scaling; tight inner loop, good cache reuse per round |

> **Why Stage 0 scales super-linearly:** at nv=20, copying `6 × 2^20 × 32 B ≈ 201 MB` of field elements exhausts L3 cache, causing DRAM bandwidth saturation. At nv=10 (`≈ 196 KB`) the data fits in L2.

### Per-round average latency (Stage 1 and Stage 2)

| nv | Stage 1 per round | Stage 2 per round (round 1) | Stage 2 halves each round |
|----|------------------|-----------------------------|--------------------------|
| 10 |  21.3 µs | ~384 µs (2^9 iters × products) | halves to <1 µs by round 10 |
| 14 |  257 µs  | ~5.9 ms | halves to <1 µs by round 14 |
| 18 |  3.79 ms | ~94.0 ms | halves to <1 µs by round 18 |
| 20 |  17.1 ms | ~385 ms  | halves to <1 µs by round 20 |

---

## Optimization Opportunities (by impact)

1. **Stage 2 – sum generation (~65–78% of time)**  
   Enable `--features parallel`. The `cfg_into_iter!` macro at `prover.rs:110` switches to `rayon::par_bridge`, parallelizing over `2^(nv-i)` hypercube points. Expected near-linear speedup up to core count for early rounds.

2. **Stage 1 – fix_variables (~21–29% of time)**  
   The `cfg_iter_mut!` macro at `prover.rs:87` already supports parallel folding of the 6 MLEs under `--features parallel`. Secondary gain.

3. **Stage 0 – prover_init (~1–6% of time, but 70 ms at nv=20)**  
   The deep copy at `prover.rs:58` is required for mutability during `fix_variables`. Lazily materializing the copy only when `fix_variables` is first called would defer most of this cost to round 1 (where it overlaps with other work). Impact is small for nv≤18 but meaningful at nv=20.

4. **Transcript hashing (~1–10% overhead in E2E)**  
   At nv=10 the transcript overhead is 10% of total time. For small nv workloads, replacing Blake2b with a cheaper hash (e.g. Poseidon for SNARK contexts, or SHA-256 for native) would matter.
