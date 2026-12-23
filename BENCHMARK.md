# OTiS benchmark

This document reports the reproducible CPU work-sample evaluation for the Rocket preset under the exact zero-order-hold (ZOH) linear transition, followed by the preserved historical RK4 report from November 7, 2026.

## Reproducible CPU work sample (exact ZOH transition)

Measured on Linux x86-64 with an Intel Core Ultra 7 255H (16 logical cores), Python 3.12.3, and JAX 0.12.0.1 on `cpu:0`. Generated on `2026-12-22 20:36:38` from `python -m otis --benchmark` at revision `4be9544 (dirty)` on branch `codex/reproducible-work-sample`. Final exported artifacts live at [`exports/rocket-cpu-benchmark.json`](exports/rocket-cpu-benchmark.json) and [`exports/rocket-cpu-velocity-shift.png`](exports/rocket-cpu-velocity-shift.png).

| Field | Value |
| --- | --- |
| Model | `small`, 584,292 parameters, step 3000 of 3000, trained 18.0 s on `cpu:0` |
| Checkpoint | `best_params.pkl`, 2,337,576 bytes, SHA256 `e86d64692851cb38f514210ad93a3a483c8581f342cea5397b7f38462572d58a` |
| Sidecar | `best_params.json`, 484 bytes, SHA256 `8b0dd84c5e5be07bdf4a909b51641848e43d17e9ef10a9c73b6f1aa452fcf91a` |
| Repeatability | Repeat CPU training with the same command produced a byte-identical `best_params.pkl` |
| Plant | Rocket unit plant, 50 steps × 0.08 s = 4.00 s, `\|u_x\|, \|u_y\| <= 1`, `λ = 0.01`, zero gravity and drag |
| Domains | Start and goal in `[-2.0, 2.0]^2` m, initial velocity in `[-0.5, 0.5]^2` m/s |
| Seeds and streams | Train seed `0`, eval seed `1`, held-out stream base `10000`, paired velocity sweep stream `20000` |
| Held-out test set | 3 disjoint folds × 128 missions (384 total) |
| Paired sweep | 128 paired missions per velocity multiplier (1×, 1.5×, 2×, 3×, 4×) |

### Reproduction commands

Run from the repository root inside the activated Python 3.12 CPU virtual environment. Unset any machine-specific `PYTHONPATH` before running. Set `JAX_PLATFORMS=cpu`, `OPENBLAS_NUM_THREADS=1`, and `MPLBACKEND=Agg`.

```bash
unset PYTHONPATH
export JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1
export MPLBACKEND=Agg

python -m otis --no-viz --size small --steps 3000 --batch-size 128 --seed 0 --log-every 500 --save-dir outputs/rocket-cpu
python -m otis --benchmark --benchmark-folds 3 --benchmark-cases 128 --eval-seed 1 --save-dir outputs/rocket-cpu
python -m otis --export-benchmark --save-dir outputs/rocket-cpu
python -m otis.plot_benchmark outputs/rocket-cpu/outputs/benchmark_results.json outputs/rocket-cpu/outputs/velocity-shift.png
```

### Summary figure

![OTiS Rocket CPU benchmark summary showing held-out objective and miss, per-fold optimality gap, paired velocity sweep optimality gap, and paired velocity sweep terminal miss](exports/rocket-cpu-velocity-shift.png)

*Figure 1. Four-panel summary exported from `exports/rocket-cpu-benchmark.json` for the 3,000-step CPU `small` model (384 held-out missions and 128 paired missions per velocity multiplier). Under velocity shift relative to exact KKT, median optimality gap rises from `6.598%` (`1×`) to `88.194%` at `3×` and `306.287%` at `4×`, while mean miss grows from `0.0385 m` to `0.5398 m` at `3×` (KKT `0.0435 m`) and `1.2081 m` at `4×` (KKT `0.1983 m`).*

### Head-to-head (means over 384 held-out missions)

Every planner is scored by rolling its controls through the same exact ZOH simulator with objective `J = ‖p_N − goal‖² + λ Σ‖u_k‖²` and free terminal velocity. Controls pass a finite check and a bound check rejecting `|u| > 1 + 1e-6`, clipping only numerical tolerance overshoot. Pre-clip max control violation was `0.0` for all four methods on the held-out set and velocity sweep.

| Method | Objective J | Miss (m) | p99 miss (m) | Max miss (m) | Control effort Σu² | Δv (m/s) |
| --- | --- | --- | --- | --- | --- | --- |
| OTiS (neural net) | 0.05175 | 0.0392 | 0.2280 | 0.4227 | 4.805 | 0.984 |
| Convex optimization (CVXPY + Clarabel) | 0.04712 | 0.0149 | 0.0319 | 0.0357 | 4.684 | 0.953 |
| Exact QP optimum (KKT) | 0.04712 | 0.0149 | 0.0319 | 0.0357 | 4.684 | 0.953 |
| Apollo E-guidance (ZEM law) | 0.04741 | 0.0000 | 0.0000 | 0.0000 | 4.741 | 0.950 |

Exact E-guidance terminal miss on the held-out set averaged `3.1e-6` m (p99 `6.7e-6` m, max `7.5e-6` m).

### Absolute miss threshold rates

| Method | < 0.05 m | < 0.10 m | < 0.50 m |
| --- | --- | --- | --- |
| OTiS (neural net) | 79.7% | 93.5% | 100.0% |
| Convex optimization (CVXPY + Clarabel) | 100.0% | 100.0% | 100.0% |
| Exact QP optimum (KKT) | 100.0% | 100.0% | 100.0% |
| Apollo E-guidance (ZEM law) | 100.0% | 100.0% | 100.0% |

### Numerical deltas

`ΔJ %` reports the ratio of means `(mean J_a − mean J_b) / mean J_b`.

| Comparison | ΔJ | ΔJ % (of mean) | Δ miss (m) | Δ control effort | Δ control effort % | Δ Δv % |
| --- | --- | --- | --- | --- | --- | --- |
| Neural − convex optimization (Clarabel) | +4.63e-03 | +9.823% | +2.44e-02 | +1.21e-01 | +2.581% | +3.204% |
| Neural − exact optimum (KKT) | +4.63e-03 | +9.823% | +2.44e-02 | +1.21e-01 | +2.581% | +3.204% |
| Neural − Apollo E-guidance | +4.34e-03 | +9.151% | +3.92e-02 | +6.45e-02 | +1.360% | +3.577% |
| E-guidance − exact optimum | +2.90e-04 | +0.615% | -1.49e-02 | +5.64e-02 | +1.205% | -0.360% |

Per mission, the 3,000-step CPU `small` model scored a lower objective than E-guidance on **0.0%** of held-out missions. Mean per-mission optimality gap `(J_nn − J*) / J*` was **61.3% ± 72.1%** across folds, with bootstrap 95% CI `[16.9%, 146%]`, median **6.31%**, p95 **97.6%**, and p99 **288%**. Fold mean gaps were 16.936%, 144.420%, and 22.418%, with fold medians 5.420%, 6.551%, and 6.375%.

### Timing (warmed, synchronized)

| Measurement | Device | Batch | Metric | Scope and repetitions | Method |
| --- | --- | --- | --- | --- | --- |
| Neural net, single-plan median | `cpu:0` (cpu) | 1 | `0.451 ms` median (mean `0.442 ms`, p95 `0.811 ms`) | 10 warmup, 300 timed | `jax.jit` single-plan `apply_policy` with frozen params baked in as closure constants, warmed and synchronized with `block_until_ready()` |
| Neural net, batch throughput | `cpu:0` (cpu) | 128 | `53,997 plans/s` (`0.01852 ms/plan`, `2.371 ms/batch`) | 3 warmup, 10 timed | `jax.jit` batched `apply_policy` with frozen params baked in as closure constants, warmed and synchronized with `block_until_ready()` |
| Clarabel, single solve (separate) | `cpu` | 1 | `1.155 ms` median (mean `1.175 ms`, p95 `1.439 ms`) | 384 per-mission runs, 1 untimed DPP setup solve per fold | CVXPY DPP-parameterized Clarabel interior-point solve, `warm_start=False`, per mission on CPU |
| E-guidance, batch throughput | `cpu:0` (cpu) | 128 | `418,355 plans/s` (`0.00239 ms/plan`, `0.306 ms/batch`) | 3 warmup, 10 timed | `jax.jit` `vmap` closed-loop E-guidance rollout, warmed and synchronized with `block_until_ready()` |
| Exact KKT, vectorized batch | `cpu` | 128 | `50,212 plans/s` (`0.01992 ms/plan`, `2.549 ms/batch`) | 1 warmup, 5 timed | Vectorized NumPy float64 KKT bisection (100 iterations) |

All timings were measured separately on the hardware recorded in [`exports/rocket-cpu-benchmark.json`](exports/rocket-cpu-benchmark.json). Clarabel runs include one untimed CVXPY DPP setup solve per fold before the 384 per-mission timing runs.

### Cross-validation

| Check | Result |
| --- | --- |
| JAX exact ZOH transition (float32) vs closed form, 200 random plans | max abs error `1.30e-06` |
| JAX exact ZOH transition (float32) vs SciPy DOP853 (`rtol=1e-12`) | max abs error `1.30e-06` |
| Closed form vs DOP853 (both float64) | max abs error `4.00e-15` |
| Autodiff vs finite differences (`λ = 0.01`), 15 entries | max abs error `1.83e-04` |
| KKT closed-form terminal map vs exact ZOH simulator, 128 plans | max abs error `9.6e-07` m (`dt = 0.08` s, `N = 50`, `λ = 0.01`) |
| Clarabel vs exact KKT, 4 deterministic active and interior cases (`λ = 0.01`) | max Δu `1.4e-05`, max ΔJ `0.0e+00`, pre-clip max violation `0.0`, median solve `1.425 ms` |
| OSQP vs exact KKT, 4 deterministic active and interior cases (`λ = 0.01`) | max Δu `4.1e-07`, max ΔJ `0.0e+00`, pre-clip max violation `3.0e-09`, median solve `1.530 ms` |
| Clarabel vs exact KKT, held-out sample (100 missions, `λ = 0.01`) | max Δu `6.6e-08`, max ΔJ `7.5e-09`, pre-clip max violation `0.0`, median solve `1.184 ms` |
| OSQP vs exact KKT, held-out sample (100 missions, `λ = 0.01`) | max Δu `1.4e-09`, max ΔJ `0.0e+00`, pre-clip max violation `0.0`, median solve `1.281 ms` |
| Clarabel vs exact KKT across all held-out missions (384) | max ΔJ `3.0e-08` |
| Optimality gap per fold (mean) | 16.936%, 144.420%, 22.418% |

### Paired velocity sweep

Same fixed positions, goals, and normalized velocity directions (stream `20000`, `n = 128`) scaled across five velocity ranges relative to the training range `±0.5` m/s.

| Scale | v_lim (m/s) | NN gap median % | NN gap p95 % | NN mean miss (m) | Ref (KKT) mean miss (m) | E-guidance gap median % |
| --- | --- | --- | --- | --- | --- | --- |
| 1× | 0.50 | 6.598% | 98.316% | 0.0385 | 0.0144 | 0.615% |
| 1.5× | 0.75 | 8.095% | 67.674% | 0.0717 | 0.0175 | 0.615% |
| 2× | 1.00 | 12.518% | 141.261% | 0.1566 | 0.0213 | 0.615% |
| 3× | 1.50 | 88.194% | 590.861% | 0.5398 | 0.0435 | 0.615% |
| 4× | 2.00 | 306.287% | 968.101% | 1.2081 | 0.1983 | 0.615% |

### Reading the metrics and scope

- **Distinct PRNG streams.** Evaluation missions use `fold_in(eval_seed=1, 10000+i)` for held-out folds and `fold_in(eval_seed=1, 20000)` for the paired velocity sweep, completely separate from training seed `0`.
- **Two relative metrics.** Ratio-of-means `ΔJ %` divides the difference of dataset means by the reference mean objective (`+9.823%` vs exact KKT). Mean per-mission optimality gap averages `(J_nn − J*) / J*` across individual missions (`61.3%` mean vs `6.31%` median). Short or low-cost missions have tiny `J*` denominators, producing huge upper tails in the per-mission mean (for example fold 1 mean `144.4%` with median `6.55%`, and `1×` sweep mean `142.0%` with median `6.60%`). Both metrics and absolute miss distributions are reported together.
- **No guarantee.** The neural policy provides an approximate open-loop command sequence with no optimality or terminal-error guarantee, and error grows sharply under velocity distribution shift.
- **Scope.** These numbers cover one simplified 2D planar double-integrator Rocket plant with linear dynamics, box-bounded thrust, zero drag and gravity, free terminal velocity, and a fixed 50-step horizon. The exact KKT solver applies solely to this linear quadratic problem and serves as the ground-truth reference.

---

## Historical benchmark (2026-11-07, legacy RK4)

Archived from the pre-transition repository commit at [578c79652c25da9f2169d0c4aafe9c2d192b92ef/BENCHMARK.md](https://github.com/ahanJaiswal/OTiS/blob/578c79652c25da9f2169d0c4aafe9c2d192b92ef/BENCHMARK.md). The standalone rendered HTML copy of those historical figures is tracked in [`exports/benchmark.html`](exports/benchmark.html) (updated at the exact-transition commit [292e607a745ce1d77c0e3afa28479b034dc1f45c](https://github.com/ahanJaiswal/OTiS/blob/292e607a745ce1d77c0e3afa28479b034dc1f45c/exports/benchmark.html)). The original 30,000-step 12.7M-parameter `.pkl` checkpoint, its JSON sidecar, its training seed, and the raw `otis/outputs/benchmark_results.json` file are missing from this repository, so these numbers remain historical archive entries with no new reproduction claim. The historical report records training on `cuda:0`, and `README.md` identifies the training GPU as an NVIDIA RTX 5070 Ti. Only the CPU family name `Ryzen` was recorded for the historical CPU timing row.

Generated 2026-11-07 21:34:28 by `python main.py --benchmark`. Raw numbers: `otis/outputs/benchmark_results.json`.

Model: **large**, 12,723,300 parameters, best step 30000 of 30000, trained 174 s on `cuda:0`.
Problem: 50 steps × 0.08 s, |u| ≤ 1.0, λ = 0.01, start/goal in ±2.0, initial velocity in ±0.5.
Test set: 5 disjoint folds × 1000 problems drawn from PRNG streams the trainer never touches. Every method, including the convex solver, runs on every problem; Clarabel matches the exact optimum to 4.5e-08 in objective.

Every method is scored by rolling its thrust plan through the same RK4 simulator with the same objective J = ‖p_T − goal‖² + λ Σ‖u‖².

### Historical head-to-head (means over all test problems)

| Method | Objective J | Miss (m) | p99 miss (m) | Control effort Σu² | Δv (m/s) |
| --- | --- | --- | --- | --- | --- |
| OTiS (neural net) | 0.04658 | 0.0149 | 0.0329 | 4.630 | 0.946 |
| Convex optimization (CVXPY + Clarabel) | 0.04658 | 0.0148 | 0.0325 | 4.631 | 0.946 |
| Exact QP optimum (KKT) | 0.04658 | 0.0148 | 0.0325 | 4.631 | 0.946 |
| Apollo E-guidance (ZEM law) | 0.04686 | 0.0000 | 0.0000 | 4.686 | 0.942 |

### Historical numerical deltas

ΔJ % is a ratio of means: (mean J_a − mean J_b) / mean J_b.

| Comparison | ΔJ | ΔJ % (of mean) | Δ miss (m) | Δ control effort | Δ control effort % | Δ Δv % |
| --- | --- | --- | --- | --- | --- | --- |
| Neural − convex optimization (status quo) | +8.28e-07 | +0.002% | +1.54e-04 | -3.79e-04 | -0.008% | -0.007% |
| Neural − exact optimum (optimality gap) | +8.28e-07 | +0.002% | +1.54e-04 | -3.79e-04 | -0.008% | -0.007% |
| Neural − Apollo E-guidance | -2.86e-04 | -0.610% | +1.49e-02 | -5.62e-02 | -1.199% | +0.354% |
| E-guidance − exact optimum | +2.87e-04 | +0.615% | -1.48e-02 | +5.58e-02 | +1.205% | -0.360% |

Per problem, the network scores a lower objective than E-guidance on **99.4%** of test cases.
Mean per-mission optimality gap of the network (each mission's (J_nn − J*)/J*, then averaged): 0.0184% ± 0.00704% across folds, bootstrap 95% CI [0.0145%, 0.0238%], median 0.00164%, p95 0.0416%, p99 0.323%.

KKT referee vs training: same discretization (dt = 0.08 s, N = 50, checkpoint plant matches); the KKT closed-form terminal map agrees with the training RK4 simulator to 1.4e-06 m on 1000 KKT plans.

### Historical compute time per plan

| Method | ms per problem |
| --- | --- |
| Neural net, single problem, GPU | 1.270 |
| Neural net, single problem, CPU (Ryzen) | 1.125 |
| Neural net, batched | 0.00823 |
| Convex optimization (Clarabel, median) | 0.960 |
| E-guidance, batched closed loop | 0.00313 |
| Exact KKT, vectorized NumPy | 0.01164 |

Network vs convex solver: 0.85× for one plan at a time (best of GPU/CPU), 117× when many plans are batched on the GPU. For this small linear problem a single convex solve is already about a millisecond, so the honest claim is batch throughput and constant cost, not single-plan latency.

### Historical cross-validation

| Check | Result |
| --- | --- |
| RK4 (float32) vs closed form, 200 random plans | max abs error 1.11e-06 |
| RK4 (float32) vs SciPy DOP853 (rtol 1e-12) | max abs error 1.11e-06 |
| Closed form vs DOP853 (both float64) | max abs error 4.00e-15 |
| Autodiff vs finite differences, 15 entries | max abs error 1.76e-04 |
| Clarabel vs exact KKT, 100 problems | max Δu 1.2e-07, max ΔJ 1.5e-08 |
| OSQP vs exact KKT, 100 problems | max Δu 8.5e-11, max ΔJ 0.0e+00 |
| Optimality gap per fold | 0.020%, 0.030%, 0.015%, 0.014%, 0.013% |

### Historical out-of-distribution stress test

Initial velocity drawn from ±1.0 (2× the training range). Network optimality gap 1.99% (in distribution: 0.02%), mean miss 0.0366 vs optimum 0.0216. E-guidance gap on the same set: 0.62%.
