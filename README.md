## My contributions — Ahan Jaiswal

I developed OTiS with Madhav in the [original repository](https://github.com/MadhavAnnachi/OTiS), contributing the following work.

- Originating the hackathon project idea.
- Leading the mathematical and physical reasoning behind the simulator and neural network, including understanding the equations and concepts underpinning the project.
- Implementing the physics reasoning while training the model through our tech stack.
- Contributing substantially to the UI design.

---

# OTiS

**Optimized Trajectory Simulator.** The repository is `OTiS` and the Python package is `otis`.

OTiS won first place at CrownHacks and Most Technical from CAIR, listed on the official [Devpost submission](https://devpost.com/software/otis-j2z4q7).

Live demo is hosted at https://otis-site-mu.vercel.app/ from the separate [MadhavAnnachi/OTiS-site](https://github.com/MadhavAnnachi/OTiS-site) repository (see [The hosted demo](#the-hosted-demo)).

OTiS plans simulated maneuvers for a rocket, a drone (UAV), or a surface boat (USV). Given a starting position, starting velocity, and goal, a neural network maps those six numbers to 50 two-axis thrust commands held evenly across the mission horizon. The differentiable physics simulator computes exact gradients of the objective with respect to every command and updates the network directly from simulator-generated missions.

The objective balances squared terminal position error and control effort (sum of squared thrust commands). Effort acts as a fuel proxy with free terminal velocity for a fly-through maneuver. Because the dynamics are linear with box-bounded commands, a convex solver and an exact KKT solver provide the provable optimum for checking every neural plan.

Define mass, thrust, drag, mission time, workspace size, and fuel weight in the UI, or pick the Rocket, UAV, or USV preset. The classical planners solve immediately on custom plants, and one click trains a network for those parameters.

- **[BENCHMARK.md](BENCHMARK.md)** covers the reproducible CPU work-sample evaluation and the archived November 7 RK4 benchmark.
- **[SOURCES.md](SOURCES.md)** lists references and training data sources.
- **[RESEARCH.md](RESEARCH.md)** provides short talking points for judges.

## Benchmark

The reproducible CPU work sample trains the Rocket `small` network (584,292 parameters) for 3,000 steps with batch size 128 and seed 0 on an Intel Core Ultra 7 255H (Linux x86-64, Python 3.12.3, JAX 0.12.0.1, `cpu:0`, 18.0 s). Across 384 held-out missions (3 folds × 128, eval seed 1), it records mean objective `0.05175` versus `0.04712` for exact KKT (`+9.823%` ratio of means, `6.31%` median and `61.3%` mean per-mission gap), mean miss `0.0392 m` (`79.7%` below `0.05 m`, `93.5%` below `0.10 m`, `100.0%` below `0.50 m`), and `0.0%` wins over E-guidance. Warmed CPU inference measures `0.451 ms` median single-plan (`10` warmup, `300` timed runs) and `53,997 plans/s` batched at 128 (`3` warmup, `10` timed runs), compared with `1.155 ms` median per-mission Clarabel solves across `384` runs (with one untimed CVXPY DPP setup solve per fold). Repeat training produced a byte-identical checkpoint. Full tables, cross-checks, paired velocity sweep, and methodology appear in **[BENCHMARK.md](BENCHMARK.md)**.

![OTiS Rocket CPU benchmark summary figure](exports/rocket-cpu-velocity-shift.png)

*Figure 1. Summary generated from `exports/rocket-cpu-benchmark.json` covering held-out objective and miss, per-fold optimality gap, and paired velocity sweeps (`1×` to `4×`, 128 missions per level). Under velocity shift relative to exact KKT, median optimality gap rises from `6.598%` (`1×`) to `88.194%` at `3×` and `306.287%` at `4×`, while mean miss grows from `0.0385 m` to `0.5398 m` at `3×` (KKT `0.0435 m`) and `1.2081 m` at `4×` (KKT `0.1983 m`).*

Historical November 7, 2026 RK4 tables (30,000 steps, 12.7M parameters, recorded on `cuda:0` with RTX 5070 Ti training noted and CPU family `Ryzen`) are preserved in **[BENCHMARK.md](BENCHMARK.md)**, linked to the immutable commit [578c79652c25da9f2169d0c4aafe9c2d192b92ef/BENCHMARK.md](https://github.com/ahanJaiswal/OTiS/blob/578c79652c25da9f2169d0c4aafe9c2d192b92ef/BENCHMARK.md) and the rendered HTML snapshot in **[exports/benchmark.html](exports/benchmark.html)** (updated at commit [292e607a745ce1d77c0e3afa28479b034dc1f45c](https://github.com/ahanJaiswal/OTiS/blob/292e607a745ce1d77c0e3afa28479b034dc1f45c/exports/benchmark.html)). The original `.pkl` checkpoint, sidecar, seed, and raw JSON (`otis/outputs/benchmark_results.json`) are missing from this repository, so those figures stand as legacy archive records only.

## Setup

Use Python 3.12 with a virtual environment.

### CPU (default)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export JAX_PLATFORMS=cpu
```

On Windows PowerShell, create and activate the environment with the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:JAX_PLATFORMS = "cpu"
```

### Linux / WSL2 NVIDIA GPU (optional)

```bash
python -m pip install -r requirements-cuda12.txt
python -c "import jax; print(jax.devices())"
```

The CUDA 12 overlay in `requirements-cuda12.txt` matches the official [JAX installation documentation](https://docs.jax.dev/en/latest/installation.html). CUDA runtime execution was untested in this session.

## Run

Run all commands from the repository root with the virtual environment activated.

Start the interactive web simulator at http://localhost:8765.

```bash
python -m otis
```

Self-checks (physics, gradients, short train, checkpoint round-trip).

```bash
MPLBACKEND=Agg python -m otis --check --save-dir outputs/self-check
```

Regression tests (plain asserts, no pytest required).

```bash
python -m otis.test_regressions
```

### Reproducible Rocket CPU work sample

Unset any machine-specific `PYTHONPATH` if set, then run training, evaluation, HTML export, and figure plotting into `outputs/rocket-cpu`.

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

Repeat CPU training with this exact command produced a byte-identical `best_params.pkl`. The final copied benchmark artifacts for this work sample live at `exports/rocket-cpu-benchmark.json` and `exports/rocket-cpu-velocity-shift.png`.

## The UI

- **Simulator.** Pick Rocket, UAV, or USV under the logo and adjust parameters in the left panel. Edit start, velocity, and goal by typing or dragging, or double-click to drop a goal. Every edit re-plans immediately with miss, effort, and solve time side by side.
  - **What these numbers mean** reports time step, max acceleration, thrust-to-weight, top speed, reach over the mission time, and stiffness `κ`, with warnings for insufficient thrust, unreachable goals, or slow learning.
  - **Network** shows whether a checkpoint matches the active physics and offers **Train on these parameters** for custom plants.
  - **Reset** restores preset defaults, and **Export** / **Import** save and load missions as JSON. Browser storage remembers edits per vehicle.
  - Press `R` for a random mission and `Space` to fly the mission from the play bar.
- **Training.** Displays the plant from the Simulator tab. Choose a model size (0.6 M to 51 M parameters) and step count, then press Train to watch the plan evolve with a log-scale loss curve, pause/stop controls, and a replay scrubber. The **Training log** records elapsed time, train/validation loss, validation delta, mean miss, effort, gradient norm, and learning rate every 100, 250, 500, or 1,000 steps with CSV export. Rocket preset runs save to `checkpoints/ui_last_run.pkl`, and custom plant runs save to `checkpoints/models/<vehicle>-<id>.pkl`.
- **About** (titled "How it works"). Summarizes OTiS, the network architecture, fly-through and effort definitions, E-guidance limits, and a collapsed **Technical details** section.

The interface uses plain HTML, CSS, and JS in `otis/web/`, served by Python's standard library with a charcoal background (`#333333`), gold accent (`#f0bc5a`), square outlined boxes, Newsreader titles, and Source Sans 3 body text.

## The hosted demo

The live static demo at https://otis-site-mu.vercel.app/ deploys from the separate repository [MadhavAnnachi/OTiS-site](https://github.com/MadhavAnnachi/OTiS-site), which owns the static `demo.js` frontend, exported preset model binaries, and replay JSON. Browser loading and local preview from the `OTiS-site` clone root were both confirmed.

```bash
python -m http.server 8000
```

Helper scripts (`build_site.py`, `record_web_demo.py`, `check_web_demo.py`/`.js`) are absent from this fork, `MadhavAnnachi/OTiS`, and `MadhavAnnachi/OTiS-site`. The `docs/` directory in this repository holds an unpublished static mirror of `otis/web/` plus `demo.png`.

- **Classical planners.** Exact KKT and E-guidance run in the browser via `plant.js`, including for edited parameters.
- **Preset network inference.** Unmodified Rocket, UAV, and USV presets run pre-exported weights in the browser through `demo.js`.
- **Training tab.** Pressing Train replays a previously recorded NVIDIA RTX 5070 Ti run from JSON (loss curves, log rows, evolution, and showcase plan).
- **Edited parameters.** Custom parameters run the classical planners in the browser. Neural inference and live training run through the local Python server (`python -m otis`).

## Physics and parameters

Every plan consists of 50 commands spaced evenly over the mission time (`h = mission time ÷ 50`) in SI units. All three presets are 2D point masses with state `[x, y, vx, vy]`, throttle `[ux, uy]` in `[-1, 1]` per axis, and no attitude, obstacles, or detailed aerodynamics.

    dp/dt = v
    dv/dt = (F_max / m)·u − (c / m)·v − [0, g]

Python (`simulator.py`, `vehicles.py`) and the browser (`plant.js`) step the dynamics using an exact linear zero-order-hold (ZOH) transition with thrust held constant over each step. With `k = c/m`, `a = (F_max/m)·u − [0, g]`, and `e = exp(−k·h)`:

    p_next = p + τ·v + q·a,   v_next = e·v + τ·a,   τ = (1 − e)/k,   q = (h − τ)/k

The code uses `expm1` and a small-drag series for numerical accuracy near zero drag, where `τ = h` and `q = h²/2`. This exact ZOH transition applies to the simplified linear model up to floating-point precision and replaced the earlier RK4 integrator. The historical RK4 admission rule remains as the supported range guard, rejecting settings with `(drag/mass) × h > 32` across the server, browser planners, and training simulator.

| Preset | Key parameters | λ |
| --- | --- | --- |
| Rocket | 1 kg, 1 N, vacuum, 4 s, ±2 m | 0.01 |
| UAV | 1.5 kg, 30 N, drag 0.3 N·s/m, g = 9.81 m/s², 4 s, ±10 m | 0.1 |
| USV | 20 kg, 40 N, drag 15 N·s/m, top-down (no gravity), 25 s, ±25 m | 0.1 |

All presets, limits, and help text live in [`otis/web/vehicles.json`](otis/web/vehicles.json).

The objective is `J = ‖p_50 − goal‖² + λ·Σ‖u_k‖²` with free terminal velocity. E-guidance is a bounded steering law that aims at the goal within the thrust limit, missing when saturation or drag compensation prevents reachability, with free final velocity. Problem stiffness `κ = 1 + ‖b‖²/λ` tracks learning difficulty, where `b` maps commands to endpoint displacement. Earlier UAV measurements at 3,000 steps recorded in `SOURCES.md` and `RESEARCH.md` reported mean gap `495%` at `λ = 0.01` (`κ ≈ 3.9×10⁴`), `4.2%` at `λ = 0.1`, and `0.02%` at `λ = 1`.

## Files

All paths are in `otis/`.

| File | Role |
| --- | --- |
| `config.py` | Shared constants for horizon, default step, model sizes, training, and benchmark settings |
| `simulator.py` | Exact ZOH step for any thrust plant `(F/m, g, c/m)`, `lax.scan` rollout, closed-form terminal map |
| `network.py` | Residual MLP (pre-LayerNorm, GELU), physics-informed features, tanh-bounded thrust |
| `loss.py` | `J = ‖p_T − goal‖² + λ‖U‖²`, batched with `vmap` |
| `train.py` | AdamW, warmup-cosine schedule, gradient clipping, pause/stop hooks, best checkpoint |
| `baselines.py` | Convex guidance (CVXPY + Clarabel/OSQP), exact KKT optimum, Apollo E-guidance |
| `vehicles.py` | Parameters to plant spec, derived readouts, classical planners, and scoring |
| `evaluate.py` | Benchmark, deltas, k-fold generalization, cross-validation, writes `BENCHMARK.md` |
| `export_benchmark.py` | Writes standalone HTML benchmark export |
| `plot_benchmark.py` | Generates summary PNG figure from `benchmark_results.json` |
| `benchmarks.py` | Writes fixed benchmark missions with optimal objectives (`--write-benchmark`) |
| `server.py` + `web/` | Interactive UI keeping one trained network per plant and training custom plants on request |
| `web/plant.js` | In-browser plant, KKT optimum, and E-guidance |
| `web/vehicles.json` | Shared presets, editable parameters, limits, and help text |
| `test_regressions.py` | Plain-assert regression tests for physics, API validation, copy, and mirrors |
| `main.py` | CLI entry point |
| `visualize.py` | Legacy Matplotlib window (`--legacy-window`) and headless report figure |

## Useful flags

These apply to `python -m otis` for the Rocket preset from the command line.

```text
--size {small,medium,large,xl}   network preset (default large, ~13M params)
--steps 6000                     optimizer updates
--batch-size 1024                missions per update
--lr 6e-4                        peak learning rate
--lambda-fuel 0.01               effort (fuel-proxy) weight
--seed 0                         random seed
--velocity-limit 0.5             initial-velocity range (0 = start at rest)
--position-limit 2               half-width of the start/goal square
--save-dir <dir>                 directory for checkpoints and figures
--checkpoint <path>              path for the best-parameter checkpoint
--log-every 50                   logging interval in steps
--benchmark                      run benchmark evaluation
--benchmark-folds 5              number of held-out folds
--benchmark-cases 1000           missions per held-out fold
--eval-seed 1                    evaluation PRNG seed
--export-benchmark               write standalone benchmark HTML
--no-viz | --check | --legacy-window
--port 8765  --host 127.0.0.1  --autotrain
```

## Contributors

- [@ahanJaiswal](https://github.com/ahanJaiswal) originated the hackathon idea, led the mathematical and physical reasoning behind the simulator and neural network, and contributed substantially to UI design.
- [@MadhavAnnachi](https://github.com/MadhavAnnachi) carried out neural network training as part of the team's division of work.

Development included in-person collaboration on shared machines, so commit authorship does not fully reflect individual contributions. These descriptions highlight the division of work across the team.
