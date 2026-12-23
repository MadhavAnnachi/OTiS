"""Benchmark the trained Rocket network against industry baselines, and cross-validate.

    python -m otis --benchmark [--checkpoint PATH] [--save-dir DIR]
        [--benchmark-folds F] [--benchmark-cases N] [--eval-seed S]

Writes ``<save-dir>/outputs/benchmark_results.json``,
``<save-dir>/outputs/BENCHMARK.md``, and ``<save-dir>/outputs/benchmark.html``
(default ``<save-dir>`` is ``otis/`` so tracked ``BENCHMARK.md`` and historical
``exports/benchmark.html`` are untouched).

Methods compared, all scored by the same exact ZOH linear-transition simulator
and the same objective with uniform control-bound enforcement (rejecting
violations beyond numerical tolerance, clipping only tolerance overshoot):

- ``neural``      the trained network (one forward pass per problem)
- ``convex``      CVXPY + Clarabel direct transcription (G-FOLD-style), per problem
- ``optimal``     exact KKT optimum of the same QP (ground truth, provable)
- ``e_guidance``  Apollo-heritage closed-loop ZEM law, clipped to the thrust box

Cross-validation:

1. Integrator: float32 JAX exact ZOH transition vs float64 closed form vs SciPy DOP853.
2. Gradient: autodiff vs central finite differences through the simulator at checkpoint lambda.
3. Solver: Clarabel vs OSQP vs exact KKT on deterministic positive/negative bound-active
   and interior cases (plus a held-out sample), using the actual checkpoint lambda.
4. Generalization: disjoint held-out folds drawn from ``fold_in(eval_seed, 10000+i)``.
5. Paired velocity sweep: fixed positions/goals/normalized velocities from
   ``fold_in(eval_seed, 20000)`` scaled at 1x, 1.5x, 2x, 3x, 4x initial velocity range.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import os
import platform
import subprocess
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

try:
    from . import config
    from .baselines import (
        CONTROL_BOUND_TOL,
        ConvexGuidance,
        e_guidance_batch,
        enforce_control_bounds,
        qp_solve_exact,
        score,
        validate_lambda_fuel,
    )
    from .loss import trajectory_loss
    from .network import apply_policy
    from .simulator import simulate, terminal_map
    from .train import load_checkpoint, sample_problems
except ImportError:
    import config
    from baselines import (
        CONTROL_BOUND_TOL,
        ConvexGuidance,
        e_guidance_batch,
        enforce_control_bounds,
        qp_solve_exact,
        score,
        validate_lambda_fuel,
    )
    from loss import trajectory_loss
    from network import apply_policy
    from simulator import simulate, terminal_map
    from train import load_checkpoint, sample_problems

PACKAGE_ROOT = Path(__file__).resolve().parent
TEST_STREAM_BASE = 10_000  # held-out folds use fold_in(PRNGKey(eval_seed), TEST_STREAM_BASE + i)
SWEEP_STREAM_ID = 20_000   # paired velocity sweep uses fold_in(PRNGKey(eval_seed), SWEEP_STREAM_ID)
VELOCITY_SWEEP_MULTIPLIERS = (1.0, 1.5, 2.0, 3.0, 4.0)
_ROCKET_TOL = 1e-9


def _require_int(value, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    iv = int(value)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    return iv


def _require_finite_number(
    value, name: str, *, positive: bool = False, nonnegative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and fv <= 0.0:
        raise ValueError(f"{name} must be positive, got {fv}")
    if nonnegative and fv < 0.0:
        raise ValueError(f"{name} must be non-negative, got {fv}")
    return fv


def validate_rocket_metadata(meta: dict) -> dict:
    """Validate that checkpoint sidecar metadata describes the unit Rocket problem."""

    if not isinstance(meta, dict):
        raise ValueError("checkpoint metadata must be a JSON object")

    for key in ("vehicle", "vehicle_id"):
        if key in meta and meta[key] is not None and meta[key] != "rocket":
            raise ValueError(f"benchmark supports only Rocket checkpoints, got {key}={meta[key]!r}")

    plant = meta.get("plant")
    if not isinstance(plant, dict):
        raise ValueError("checkpoint metadata must include a 'plant' object matching the unit Rocket plant")

    expected_horizon = config.N_STEPS * config.DT
    gain = _require_finite_number(plant.get("gain"), "plant.gain")
    gravity = _require_finite_number(plant.get("gravity"), "plant.gravity")
    drag = _require_finite_number(plant.get("drag"), "plant.drag")
    horizon = _require_finite_number(plant.get("horizon"), "plant.horizon", positive=True)

    if abs(gain - 1.0) > _ROCKET_TOL:
        raise ValueError(f"non-Rocket plant.gain={gain} (expected 1.0)")
    if abs(gravity - 0.0) > _ROCKET_TOL:
        raise ValueError(f"non-Rocket plant.gravity={gravity} (expected 0.0)")
    if abs(drag - 0.0) > _ROCKET_TOL:
        raise ValueError(f"non-Rocket plant.drag={drag} (expected 0.0)")
    if abs(horizon - expected_horizon) > _ROCKET_TOL:
        raise ValueError(f"non-Rocket plant.horizon={horizon} (expected {expected_horizon})")

    for key in ("n_steps_horizon", "n_steps"):
        if key in meta and meta[key] is not None:
            steps = _require_int(meta[key], key, min_value=1)
            if steps != config.N_STEPS:
                raise ValueError(f"non-Rocket {key}={steps} (expected {config.N_STEPS})")

    if "dt" in meta and meta["dt"] is not None:
        dt = _require_finite_number(meta["dt"], "dt", positive=True)
        if abs(dt - config.DT) > _ROCKET_TOL:
            raise ValueError(f"non-Rocket dt={dt} (expected {config.DT})")

    if "max_thrust" in meta and meta["max_thrust"] is not None:
        max_thrust = _require_finite_number(meta["max_thrust"], "max_thrust", positive=True)
        if abs(max_thrust - config.MAX_THRUST) > _ROCKET_TOL:
            raise ValueError(f"non-Rocket max_thrust={max_thrust} (expected {config.MAX_THRUST})")

    if "lambda_fuel" not in meta:
        raise ValueError("checkpoint metadata is missing required 'lambda_fuel'")
    lambda_fuel = validate_lambda_fuel(meta["lambda_fuel"])

    position_limit = _require_finite_number(
        meta.get("position_limit", config.POSITION_LIMIT), "position_limit", positive=True
    )
    velocity_limit = _require_finite_number(
        meta.get("velocity_limit", config.VELOCITY_LIMIT), "velocity_limit", nonnegative=True
    )

    if "seed" not in meta or meta["seed"] is None:
        raise ValueError("checkpoint metadata is missing required 'seed'")
    train_seed = _require_int(meta["seed"], "seed")
    train_seed_source = "sidecar"

    return {
        "lambda_fuel": lambda_fuel,
        "position_limit": position_limit,
        "velocity_limit": velocity_limit,
        "train_seed": train_seed,
        "train_seed_source": train_seed_source,
    }


def _file_info(path: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": int(len(data)),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _git_info(repo_root: Path) -> dict:
    def run(*args):
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
        except OSError:
            return None
        return proc.stdout.strip() if proc.returncode == 0 else None

    revision = run("rev-parse", "HEAD")
    short_rev = run("rev-parse", "--short", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain")
    return {
        "revision": revision,
        "short_revision": short_rev,
        "branch": branch,
        "dirty": None if status is None else bool(status),
    }


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine() or "unknown"


def _environment_info(device) -> dict:
    devices = jax.devices()
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "jax": jax.__version__,
        "default_backend": jax.default_backend(),
        "device": str(device),
        "device_platform": device.platform,
        "device_kind": getattr(device, "device_kind", None),
        "devices": [
            {
                "str": str(d),
                "platform": d.platform,
                "device_kind": getattr(d, "device_kind", None),
            }
            for d in devices
        ],
        "has_gpu": any(d.platform == "gpu" for d in devices),
    }


def _fold(seed, i, n, position_limit, velocity_limit):
    key = jax.random.fold_in(jax.random.PRNGKey(seed), TEST_STREAM_BASE + i)
    x0, g = sample_problems(key, n, position_limit, velocity_limit)
    return np.asarray(x0, dtype=np.float32), np.asarray(g, dtype=np.float32)


def _sweep_base(eval_seed, n, position_limit):
    """Fixed positions, goals, and unit-range normalized velocities on a dedicated stream."""

    key = jax.random.fold_in(jax.random.PRNGKey(eval_seed), SWEEP_STREAM_ID)
    x0_unit, g = sample_problems(key, n, position_limit, 1.0)
    x0_unit = np.asarray(x0_unit, dtype=np.float32)
    return x0_unit[:, :2].copy(), x0_unit[:, 2:].copy(), np.asarray(g, dtype=np.float32)


def _summ(arr):
    arr = np.asarray(arr, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(arr.max()),
    }


def _bootstrap_ci(values, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _relative_gap(loss, opt_loss):
    loss = np.asarray(loss, dtype=np.float64)
    opt_loss = np.asarray(opt_loss, dtype=np.float64)
    if np.any(~np.isfinite(opt_loss)) or np.any(opt_loss <= 0.0):
        raise ValueError("reference optimal objective must be strictly positive and finite for relative gap")
    return (loss - opt_loss) / opt_loss


# --------------------------------------------------------------------------
# Cross-validation of the physics, gradients and solvers
# --------------------------------------------------------------------------

def crossval_integrator(n=200, seed=0):
    from scipy.integrate import solve_ivp

    rng = np.random.default_rng(seed)
    b, c, horizon = terminal_map()
    err_closed, err_scipy, err_closed_vs_scipy = [], [], []
    for _ in range(n):
        u = rng.uniform(-1, 1, size=(config.N_STEPS, 2))
        x0 = np.r_[rng.uniform(-2, 2, 2), rng.uniform(-0.5, 0.5, 2)]
        final, _ = simulate(jnp.asarray(u, jnp.float32), jnp.asarray(x0, jnp.float32))
        final = np.asarray(final, dtype=np.float64)
        closed = np.r_[x0[:2] + x0[2:] * horizon + b @ u, x0[2:] + c @ u]
        # DOP853 integrating the continuous ODE, one zero-order-hold step at a time
        s = x0.copy()
        for k in range(config.N_STEPS):
            sol = solve_ivp(
                lambda t, y, uk=u[k]: [y[2], y[3], uk[0] / config.MASS, uk[1] / config.MASS],
                (0.0, config.DT), s, method="DOP853", rtol=1e-12, atol=1e-12,
            )
            s = sol.y[:, -1]
        err_closed.append(np.abs(final - closed).max())
        err_scipy.append(np.abs(final - s).max())
        err_closed_vs_scipy.append(np.abs(closed - s).max())
    return {
        "cases": n,
        "max_abs_jax_vs_closed_form": float(max(err_closed)),
        "max_abs_jax_vs_scipy_dop853": float(max(err_scipy)),
        "max_abs_closed_form_vs_dop853": float(max(err_closed_vs_scipy)),
        "note": "JAX exact ZOH linear transition runs in float32 (production precision); closed form and DOP853 in float64.",
    }


def crossval_gradient(n=5, seed=1, lambda_fuel=config.LAMBDA_FUEL):
    lambda_fuel = validate_lambda_fuel(lambda_fuel)
    rng = np.random.default_rng(seed)
    worst = 0.0
    checks = 0
    for _ in range(n):
        u = jnp.asarray(rng.uniform(-0.5, 0.5, (config.N_STEPS, 2)), jnp.float32)
        x0 = jnp.asarray(np.r_[rng.uniform(-2, 2, 2), rng.uniform(-0.5, 0.5, 2)], jnp.float32)
        g = jnp.asarray(rng.uniform(-2, 2, 2), jnp.float32)
        f = lambda c: trajectory_loss(c, x0, g, lambda_fuel=lambda_fuel)
        grad = np.asarray(jax.grad(f)(u))
        eps = 1e-2
        for idx in [(0, 0), (config.N_STEPS // 2, 1), (config.N_STEPS - 1, 0)]:
            bump = jnp.zeros_like(u).at[idx].set(eps)
            fd = (float(f(u + bump)) - float(f(u - bump))) / (2 * eps)
            worst = max(worst, abs(fd - grad[idx]))
            checks += 1
    return {
        "checks": checks,
        "lambda_fuel": lambda_fuel,
        "max_abs_autodiff_vs_finite_difference": float(worst),
    }


def deterministic_solver_cases(
    lambda_fuel: float = config.LAMBDA_FUEL,
    max_thrust: float = config.MAX_THRUST,
    n_steps: int = config.N_STEPS,
    dt: float = config.DT,
):
    """Deterministic positive/negative bound-active, mixed, and interior QP cases.

    Constructed directly from KKT stationarity ``u_k = clip(b_k s / lambda, +-u_max)``
    and ``r = s + b . u`` so every regime is guaranteed active for any valid ``lambda_fuel``.
    """

    lambda_fuel = validate_lambda_fuel(lambda_fuel)
    b, _c, horizon = terminal_map(n_steps, dt)
    mid = max(1, n_steps // 2)

    def residual_for_s(s_val: float) -> float:
        u_axis = np.clip(b * s_val / lambda_fuel, -max_thrust, max_thrust)
        return float(s_val + b @ u_axis)

    # Place the threshold strictly between b[mid - 1] and b[mid] so every step
    # satisfies strict complementarity (steps < mid active, steps >= mid interior).
    b_thresh = 0.5 * (b[mid - 1] + b[mid])
    s_partial_pos = lambda_fuel * max_thrust / b_thresh
    s_full_pos = 2.0 * lambda_fuel * max_thrust / b[-1]
    r_partial_pos = residual_for_s(s_partial_pos)
    r_full_pos = residual_for_s(s_full_pos)
    r_int_x = residual_for_s(0.5 * lambda_fuel * max_thrust / b[0])
    r_int_y = residual_for_s(-0.35 * lambda_fuel * max_thrust / b[0])

    specs = [
        ("positive_bound_active", [0.2, -0.1, 0.15, -0.1], [r_partial_pos, r_full_pos]),
        ("negative_bound_active", [-0.2, 0.1, -0.15, 0.1], [-r_partial_pos, -r_full_pos]),
        ("mixed_bound_active", [0.0, 0.0, 0.25, -0.25], [r_partial_pos, -r_partial_pos]),
        ("interior", [0.1, -0.2, 0.05, -0.05], [r_int_x, r_int_y]),
    ]

    names = []
    x0_rows = []
    g_rows = []
    for name, x0_vals, r_vals in specs:
        x0_arr = np.asarray(x0_vals, dtype=np.float64)
        g_arr = x0_arr[:2] + x0_arr[2:] * horizon + np.asarray(r_vals, dtype=np.float64)
        names.append(name)
        x0_rows.append(x0_arr)
        g_rows.append(g_arr)
    return names, np.stack(x0_rows), np.stack(g_rows)


def _solve_and_compare(x0, g, lambda_fuel, max_thrust=config.MAX_THRUST):
    exact = qp_solve_exact(x0, g, lambda_fuel=lambda_fuel, max_thrust=max_thrust)
    exact_clipped, exact_viol = enforce_control_bounds(exact, max_thrust=max_thrust, tol=CONTROL_BOUND_TOL)
    se = score(exact_clipped, x0, g, lambda_fuel=lambda_fuel, max_thrust=max_thrust)
    solvers_out = {}
    for name in ("CLARABEL", "OSQP"):
        solver = ConvexGuidance(lambda_fuel=lambda_fuel, max_thrust=max_thrust, solver=name)
        us, ts = [], []
        for i in range(len(x0)):
            u, t = solver.solve(x0[i], g[i])
            us.append(u)
            ts.append(t)
        us_raw = np.asarray(us, dtype=np.float64)
        us_clipped, max_viol = enforce_control_bounds(us_raw, max_thrust=max_thrust, tol=CONTROL_BOUND_TOL)
        ss = score(us_clipped, x0, g, lambda_fuel=lambda_fuel, max_thrust=max_thrust)
        solvers_out[name.lower()] = {
            "max_abs_control_diff_vs_exact": float(np.abs(us_clipped - exact_clipped).max()),
            "max_abs_loss_diff_vs_exact": float(np.abs(ss["loss"] - se["loss"]).max()),
            "max_control_violation_pre_clip": float(max_viol),
            "median_solve_ms": float(1e3 * np.median(ts)),
        }
    return exact_clipped, exact_viol, solvers_out


def crossval_solvers(
    x0=None,
    g=None,
    n=100,
    lambda_fuel=config.LAMBDA_FUEL,
    max_thrust=config.MAX_THRUST,
):
    lambda_fuel = validate_lambda_fuel(lambda_fuel)
    names, x0_det, g_det = deterministic_solver_cases(lambda_fuel=lambda_fuel, max_thrust=max_thrust)
    exact_det, _det_viol, det_solvers = _solve_and_compare(x0_det, g_det, lambda_fuel, max_thrust)

    active_tol = 1e-6 * max_thrust
    regimes = []
    for i, name in enumerate(names):
        u_case = exact_det[i]
        n_pos = int(np.sum(u_case >= max_thrust - active_tol))
        n_neg = int(np.sum(u_case <= -max_thrust + active_tol))
        max_abs = float(np.max(np.abs(u_case)))
        if name == "positive_bound_active" and not (n_pos > 0 and n_neg == 0):
            raise RuntimeError(f"positive_bound_active case misconfigured: n_pos={n_pos}, n_neg={n_neg}")
        if name == "negative_bound_active" and not (n_neg > 0 and n_pos == 0):
            raise RuntimeError(f"negative_bound_active case misconfigured: n_pos={n_pos}, n_neg={n_neg}")
        if name == "mixed_bound_active" and not (n_pos > 0 and n_neg > 0):
            raise RuntimeError(f"mixed_bound_active case misconfigured: n_pos={n_pos}, n_neg={n_neg}")
        if name == "interior" and (n_pos != 0 or n_neg != 0 or max_abs >= max_thrust - 1e-3 * max_thrust):
            raise RuntimeError(
                f"interior case hit bound: n_pos={n_pos}, n_neg={n_neg}, max_abs={max_abs}"
            )
        regimes.append({
            "name": name,
            "positive_active_entries": n_pos,
            "negative_active_entries": n_neg,
            "max_abs_control": max_abs,
        })

    out = {
        "lambda_fuel": lambda_fuel,
        "deterministic": {
            "cases": len(names),
            "regimes": regimes,
            **det_solvers,
        },
        "cases": len(names),
        "clarabel": dict(det_solvers["clarabel"]),
        "osqp": dict(det_solvers["osqp"]),
    }

    if x0 is not None and g is not None and len(x0) > 0 and n > 0:
        m = min(int(n), len(x0), len(g))
        _exact_h, _hv, heldout_solvers = _solve_and_compare(x0[:m], g[:m], lambda_fuel, max_thrust)
        out["heldout_sample"] = {"cases": m, **heldout_solvers}
        out["cases"] = len(names) + m
        for solver_name in ("clarabel", "osqp"):
            out[solver_name] = {
                "max_abs_control_diff_vs_exact": max(
                    det_solvers[solver_name]["max_abs_control_diff_vs_exact"],
                    heldout_solvers[solver_name]["max_abs_control_diff_vs_exact"],
                ),
                "max_abs_loss_diff_vs_exact": max(
                    det_solvers[solver_name]["max_abs_loss_diff_vs_exact"],
                    heldout_solvers[solver_name]["max_abs_loss_diff_vs_exact"],
                ),
                "max_control_violation_pre_clip": max(
                    det_solvers[solver_name]["max_control_violation_pre_clip"],
                    heldout_solvers[solver_name]["max_control_violation_pre_clip"],
                ),
                "median_solve_ms": heldout_solvers[solver_name]["median_solve_ms"],
            }
    return out


# --------------------------------------------------------------------------
# Head-to-head benchmark
# --------------------------------------------------------------------------

def kkt_consistency(meta, x0, g, lambda_fuel):
    """Confirm the KKT referee solves the same discretized Rocket problem as training."""

    validated = validate_rocket_metadata(meta)
    lambda_fuel = validate_lambda_fuel(lambda_fuel)
    same_plant = abs(validated["lambda_fuel"] - lambda_fuel) < 1e-12
    u = qp_solve_exact(x0, g, lambda_fuel=lambda_fuel)
    b, _c, horizon = terminal_map(config.N_STEPS, config.DT)
    p_pred = (
        np.asarray(x0, np.float64)[:, :2]
        + np.asarray(x0, np.float64)[:, 2:] * horizon
        + np.einsum("k,bka->ba", b, u)
    )
    finals, _ = jax.vmap(lambda c, x: simulate(c, x))(
        jnp.asarray(u, jnp.float32), jnp.asarray(x0, jnp.float32)
    )
    err = float(np.abs(np.asarray(finals)[:, :2] - p_pred).max())
    return {
        "kkt_dt": config.DT,
        "kkt_n_steps": config.N_STEPS,
        "training_dt": float(meta.get("dt", config.DT)),
        "training_n_steps": int(meta.get("n_steps_horizon", config.N_STEPS)),
        "lambda_fuel": lambda_fuel,
        "checkpoint_plant_matches": bool(same_plant),
        "max_abs_terminal_pos_kkt_map_vs_simulator": err,
        "cases": int(len(x0)),
        "consistent": bool(same_plant and err < 1e-4),
    }


def _method_stats(s, tolerances):
    d = {k: _summ(s[k]) for k in ("loss", "miss", "fuel", "delta_v")}
    d["success"] = {f"{t:g}": float((s["miss"] < t).mean()) for t in tolerances}
    return d


def _run_planners(model, params, x0, g, lambda_fuel, *, include_convex: bool):
    """Run planners on ``(x0, g)`` and score all with one exact rollout and objective."""

    apply_batch = jax.jit(lambda p, a, b: apply_policy(model, p, a, b))

    u_nn = apply_batch(params, x0, g)
    u_nn.block_until_ready()
    s_nn = score(np.asarray(u_nn), x0, g, lambda_fuel=lambda_fuel)

    u_opt = qp_solve_exact(x0, g, lambda_fuel=lambda_fuel)
    s_opt = score(u_opt, x0, g, lambda_fuel=lambda_fuel)

    u_eg = e_guidance_batch(jnp.asarray(x0), jnp.asarray(g))
    u_eg.block_until_ready()
    s_eg = score(np.asarray(u_eg), x0, g, lambda_fuel=lambda_fuel)

    scores = {"neural": s_nn, "optimal": s_opt, "e_guidance": s_eg}
    clarabel_times = []
    if include_convex:
        solver = ConvexGuidance(lambda_fuel=lambda_fuel, solver="CLARABEL")
        if len(x0):
            # One untimed DPP setup solve per fold using an existing mission.
            solver.solve(x0[0], g[0])
        u_cv = []
        for i in range(len(x0)):
            u, t = solver.solve(x0[i], g[i])
            u_cv.append(u)
            clarabel_times.append(t)
        scores["convex"] = score(np.asarray(u_cv), x0, g, lambda_fuel=lambda_fuel)

    return scores, clarabel_times


def run_fold(model, params, x0, g, lambda_fuel, convex_subset=None):
    if convex_subset is not None and convex_subset != len(x0):
        raise ValueError(
            f"All 4 planners must run on all held-out missions; got convex_subset={convex_subset} for n={len(x0)}"
        )
    scores, clarabel_times = _run_planners(model, params, x0, g, lambda_fuel, include_convex=True)
    return {
        "scores": scores,
        "clarabel_solve_seconds": clarabel_times,
        "convex_n": len(x0),
    }


def measure_jax_single_plan(model, params, x0, g, warmup_runs=10, timed_runs=300, device=None):
    """Warmed, synchronized single-plan median latency with frozen weights baked into JIT."""

    device = device or jax.devices()[0]
    p_dev = jax.device_put(params, device)
    f = jax.jit(lambda a, b: apply_policy(model, p_dev, a, b))
    xs = jax.device_put(jnp.asarray(x0), device)
    gs = jax.device_put(jnp.asarray(g), device)
    for i in range(warmup_runs):
        f(xs[i % len(xs)], gs[i % len(gs)]).block_until_ready()
    ts = []
    for i in range(timed_runs):
        a, b = xs[i % len(xs)], gs[i % len(gs)]
        t0 = time.perf_counter()
        f(a, b).block_until_ready()
        ts.append(1e3 * (time.perf_counter() - t0))
    arr = np.asarray(ts, dtype=np.float64)
    return {
        "device": str(device),
        "device_platform": device.platform,
        "device_kind": getattr(device, "device_kind", None),
        "method": "jax.jit single-plan apply_policy with frozen params baked in as closure constants; warmed and synchronized via block_until_ready()",
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "median_ms": float(np.median(arr)),
        "mean_ms": float(arr.mean()),
        "p95_ms": float(np.percentile(arr, 95)),
        "synchronized": True,
    }


def measure_jax_batch(model, params, x0, g, warmup_runs=3, timed_runs=10, device=None):
    """Warmed, synchronized batched forward-pass throughput with frozen weights baked into JIT."""

    device = device or jax.devices()[0]
    batch_size = int(len(x0))
    p_dev = jax.device_put(params, device)
    xs = jax.device_put(jnp.asarray(x0), device)
    gs = jax.device_put(jnp.asarray(g), device)
    f = jax.jit(lambda a, b: apply_policy(model, p_dev, a, b))
    for _ in range(warmup_runs):
        f(xs, gs).block_until_ready()
    ts = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        f(xs, gs).block_until_ready()
        ts.append(1e3 * (time.perf_counter() - t0))
    median_batch_ms = float(np.median(ts))
    return {
        "device": str(device),
        "device_platform": device.platform,
        "device_kind": getattr(device, "device_kind", None),
        "batch_size": batch_size,
        "method": "jax.jit batched apply_policy with frozen params baked in as closure constants; warmed and synchronized via block_until_ready()",
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "median_batch_ms": median_batch_ms,
        "ms_per_plan": float(median_batch_ms / batch_size),
        "plans_per_sec": float(batch_size / max(median_batch_ms / 1e3, 1e-12)),
        "synchronized": True,
    }


def measure_e_guidance_batch(x0, g, warmup_runs=3, timed_runs=10, device=None):
    device = device or jax.devices()[0]
    batch_size = int(len(x0))
    xs = jax.device_put(jnp.asarray(x0), device)
    gs = jax.device_put(jnp.asarray(g), device)
    for _ in range(warmup_runs):
        e_guidance_batch(xs, gs).block_until_ready()
    ts = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        e_guidance_batch(xs, gs).block_until_ready()
        ts.append(1e3 * (time.perf_counter() - t0))
    median_batch_ms = float(np.median(ts))
    return {
        "device": str(device),
        "device_platform": device.platform,
        "device_kind": getattr(device, "device_kind", None),
        "batch_size": batch_size,
        "method": "jax.jit vmap closed-loop E-guidance rollout; warmed and synchronized via block_until_ready()",
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "median_batch_ms": median_batch_ms,
        "ms_per_plan": float(median_batch_ms / batch_size),
        "plans_per_sec": float(batch_size / max(median_batch_ms / 1e3, 1e-12)),
        "synchronized": True,
    }


def measure_kkt_batch(x0, g, lambda_fuel, warmup_runs=1, timed_runs=5):
    batch_size = int(len(x0))
    for _ in range(warmup_runs):
        qp_solve_exact(x0, g, lambda_fuel=lambda_fuel)
    ts = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        qp_solve_exact(x0, g, lambda_fuel=lambda_fuel)
        ts.append(1e3 * (time.perf_counter() - t0))
    median_batch_ms = float(np.median(ts))
    return {
        "device": "cpu",
        "batch_size": batch_size,
        "method": "vectorized NumPy float64 KKT bisection (100 iterations)",
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "median_batch_ms": median_batch_ms,
        "ms_per_plan": float(median_batch_ms / batch_size),
        "plans_per_sec": float(batch_size / max(median_batch_ms / 1e3, 1e-12)),
    }


def run_paired_velocity_sweep(
    model,
    params,
    eval_seed,
    n,
    position_limit,
    base_velocity_limit,
    lambda_fuel,
    multipliers=VELOCITY_SWEEP_MULTIPLIERS,
):
    """Evaluate fixed positions/goals/normalized velocities scaled across velocity multipliers."""

    pos, vel_norm, g = _sweep_base(eval_seed, n, position_limit)
    rows = []
    for mult in multipliers:
        mult_f = float(mult)
        vlim_m = mult_f * base_velocity_limit
        x0_m = np.concatenate([pos, vel_norm * vlim_m], axis=-1).astype(np.float32)
        sc, _ = _run_planners(model, params, x0_m, g, lambda_fuel, include_convex=False)
        nn_gap = 100.0 * _relative_gap(sc["neural"]["loss"], sc["optimal"]["loss"])
        eg_gap = 100.0 * _relative_gap(sc["e_guidance"]["loss"], sc["optimal"]["loss"])
        rows.append({
            "multiplier": mult_f,
            "velocity_limit": float(vlim_m),
            "n": int(n),
            "neural_gap_pct_mean": float(nn_gap.mean()),
            "neural_gap_pct_median": float(np.median(nn_gap)),
            "neural_gap_pct_p95": float(np.percentile(nn_gap, 95)),
            "neural_gap_pct_p99": float(np.percentile(nn_gap, 99)),
            "neural_mean_miss": float(sc["neural"]["miss"].mean()),
            "neural_median_miss": float(np.median(sc["neural"]["miss"])),
            "neural_p95_miss": float(np.percentile(sc["neural"]["miss"], 95)),
            "reference_mean_miss": float(sc["optimal"]["miss"].mean()),
            "reference_median_miss": float(np.median(sc["optimal"]["miss"])),
            "reference_p95_miss": float(np.percentile(sc["optimal"]["miss"], 95)),
            "neural_mean_loss": float(sc["neural"]["loss"].mean()),
            "reference_mean_loss": float(sc["optimal"]["loss"].mean()),
            "e_guidance_gap_pct_mean": float(eg_gap.mean()),
            "e_guidance_gap_pct_median": float(np.median(eg_gap)),
            "e_guidance_gap_pct_p95": float(np.percentile(eg_gap, 95)),
            "e_guidance_mean_miss": float(sc["e_guidance"]["miss"].mean()),
            "max_control_violation_pre_clip": {
                k: float(sc[k]["max_control_violation_pre_clip"]) for k in ("neural", "optimal", "e_guidance")
            },
        })
    return {
        "stream_id": SWEEP_STREAM_ID,
        "paired": True,
        "n": int(n),
        "base_velocity_limit": float(base_velocity_limit),
        "multipliers": [float(m) for m in multipliers],
        "reference_method": "optimal",
        "rows": rows,
    }


def run_benchmark(
    checkpoint,
    out_json=None,
    out_md=None,
    out_html=None,
    n=config.BENCHMARK_CASES,
    folds=config.BENCHMARK_FOLDS,
    convex_subset=None,
    eval_seed=config.EVAL_SEED,
    save_dir=None,
):
    checkpoint = Path(checkpoint)
    sidecar = checkpoint.with_suffix(".json")
    n = _require_int(n, "benchmark_cases", min_value=1)
    folds = _require_int(folds, "benchmark_folds", min_value=1)
    max_folds = SWEEP_STREAM_ID - TEST_STREAM_BASE
    if folds > max_folds:
        raise ValueError(
            f"benchmark_folds ({folds}) must be <= {max_folds} to avoid colliding with sweep stream ID {SWEEP_STREAM_ID}"
        )
    eval_seed = _require_int(eval_seed, "eval_seed")
    if convex_subset is not None and convex_subset != n:
        raise ValueError(
            f"All 4 planners must run on all held-out missions; convex_subset must be None or {n}, got {convex_subset}"
        )

    if not checkpoint.exists():
        raise FileNotFoundError(f"No checkpoint at {checkpoint}. Train first: python -m otis --no-viz")
    if not sidecar.exists():
        raise FileNotFoundError(f"No checkpoint metadata sidecar at {sidecar}. Train first: python -m otis --no-viz")

    model, params, meta = load_checkpoint(checkpoint)
    validated = validate_rocket_metadata(meta)
    lam = validated["lambda_fuel"]
    plim = validated["position_limit"]
    vlim = validated["velocity_limit"]
    train_seed = validated["train_seed"]
    if (eval_seed & 0xFFFFFFFF) == (train_seed & 0xFFFFFFFF):
        raise ValueError(
            f"eval_seed ({eval_seed}) must not match or alias training seed ({train_seed}) under uint32; "
            "pass a different --eval-seed"
        )

    tols = config.SUCCESS_TOLERANCES
    default_device = jax.devices()[0]
    print(
        f"Benchmark: {folds} folds x {n} missions, checkpoint {checkpoint}, "
        f"device {default_device}, train seed {train_seed}, eval seed {eval_seed}, lambda {lam:g}",
        flush=True,
    )

    print("Cross-validating integrator, gradients…", flush=True)
    cv = {
        "integrator": crossval_integrator(),
        "gradient": crossval_gradient(lambda_fuel=lam),
    }

    all_methods = ("neural", "convex", "optimal", "e_guidance")
    pooled = {k: {m: [] for m in ("loss", "miss", "fuel", "delta_v")} for k in all_methods}
    max_violations = {k: 0.0 for k in all_methods}
    fold_results = []
    gaps = []
    clarabel_all_s = []
    convex_vs_opt = []
    fold0 = None

    for i in range(folds):
        x0, g = _fold(eval_seed, i, n, plim, vlim)
        if i == 0:
            fold0 = (x0, g)
            print("Cross-validating convex solvers (deterministic active/interior + held-out sample)…", flush=True)
            cv["solvers"] = crossval_solvers(x0, g, lambda_fuel=lam)
            cv["kkt_consistency"] = kkt_consistency(meta, x0, g, lam)
            print(f"  KKT vs training discretization: {cv['kkt_consistency']}", flush=True)
        r = run_fold(model, params, x0, g, lam, convex_subset=convex_subset)
        sc = r["scores"]
        clarabel_all_s.extend(r["clarabel_solve_seconds"])
        gap = _relative_gap(sc["neural"]["loss"], sc["optimal"]["loss"])
        gaps.append(gap)
        for k in all_methods:
            max_violations[k] = max(max_violations[k], float(sc[k]["max_control_violation_pre_clip"]))
            for m in pooled[k]:
                pooled[k][m].append(sc[k][m])
        convex_vs_opt.append(np.abs(sc["convex"]["loss"] - sc["optimal"]["loss"]))
        fold_results.append({
            "fold": i,
            "neural_mean_loss": float(sc["neural"]["loss"].mean()),
            "convex_mean_loss": float(sc["convex"]["loss"].mean()),
            "optimal_mean_loss": float(sc["optimal"]["loss"].mean()),
            "e_guidance_mean_loss": float(sc["e_guidance"]["loss"].mean()),
            "neural_gap_pct_mean": float(100.0 * gap.mean()),
            "neural_gap_pct_median": float(100.0 * np.median(gap)),
            "neural_gap_pct_p95": float(100.0 * np.percentile(gap, 95)),
            "neural_mean_miss": float(sc["neural"]["miss"].mean()),
        })
        print(f"  fold {i}: gap {100.0 * gap.mean():.3f}%  NN miss {sc['neural']['miss'].mean():.4f}", flush=True)

    S = {k: {m: np.concatenate(v[m]) for m in v} for k, v in pooled.items()}
    gaps = np.concatenate(gaps)
    fold_gap_means = [f["neural_gap_pct_mean"] for f in fold_results]
    methods = {k: _method_stats(S[k], tols) for k in all_methods}
    for k in all_methods:
        methods[k]["max_control_violation_pre_clip"] = float(max_violations[k])

    def deltas(a, b):
        out = {}
        for m in ("loss", "miss", "fuel", "delta_v"):
            ma, mb = S[a][m].mean(), S[b][m].mean()
            out[m] = {"abs": float(ma - mb), "pct": float(100.0 * (ma - mb) / mb) if mb else None}
        return out

    clarabel_ms = 1e3 * np.asarray(clarabel_all_s, dtype=np.float64)
    lat_n = min(64, n)
    lat_x, lat_g = fold0[0][:lat_n], fold0[1][:lat_n]
    timing = {
        "jax_single_plan": measure_jax_single_plan(model, params, lat_x, lat_g, device=default_device),
        "jax_batch": measure_jax_batch(model, params, fold0[0], fold0[1], device=default_device),
        "clarabel_single_solve": {
            "device": "cpu",
            "method": "CVXPY DPP-parameterized Clarabel interior-point solve, warm_start=False, per mission on CPU (one untimed DPP setup solve per fold)",
            "cases": int(len(clarabel_ms)),
            "median_ms": float(np.median(clarabel_ms)),
            "mean_ms": float(clarabel_ms.mean()),
            "p95_ms": float(np.percentile(clarabel_ms, 95)),
        },
        "e_guidance_batch": measure_e_guidance_batch(fold0[0], fold0[1], device=default_device),
        "kkt_vectorized_batch": measure_kkt_batch(fold0[0], fold0[1], lam),
        "note": "Timings are warmed and synchronized; Clarabel includes one untimed DPP setup solve per fold.",
    }
    if default_device.platform != "cpu":
        timing["jax_single_plan_cpu"] = measure_jax_single_plan(
            model, params, lat_x, lat_g, device=jax.devices("cpu")[0]
        )

    nn_beats_eg = float((S["neural"]["loss"] < S["e_guidance"]["loss"]).mean())

    print("Running paired velocity sweep (1x, 1.5x, 2x, 3x, 4x)…", flush=True)
    velocity_sweep = run_paired_velocity_sweep(
        model, params, eval_seed, n, plim, vlim, lam, VELOCITY_SWEEP_MULTIPLIERS
    )
    row_2x = next((row for row in velocity_sweep["rows"] if abs(row["multiplier"] - 2.0) < 1e-9), None)
    stress_2x = (
        {
            "velocity_limit": row_2x["velocity_limit"],
            "neural_gap_pct_mean": row_2x["neural_gap_pct_mean"],
            "neural_gap_pct_median": row_2x["neural_gap_pct_median"],
            "neural_gap_pct_p95": row_2x["neural_gap_pct_p95"],
            "neural_mean_miss": row_2x["neural_mean_miss"],
            "optimal_mean_miss": row_2x["reference_mean_miss"],
            "e_guidance_gap_pct_mean": row_2x["e_guidance_gap_pct_mean"],
        }
        if row_2x is not None
        else None
    )

    cv["convex_vs_exact_on_benchmark"] = {
        "cases": int(folds * n),
        "max_abs_loss_diff": float(np.concatenate(convex_vs_opt).max()),
    }
    cv["generalization"] = {
        "folds": folds,
        "problems_per_fold": n,
        "gap_pct_mean_per_fold": fold_gap_means,
        "gap_pct_mean": float(np.mean(fold_gap_means)),
        "gap_pct_std_across_folds": float(np.std(fold_gap_means, ddof=1)) if folds > 1 else 0.0,
        "gap_pct_bootstrap_95ci": [100.0 * v for v in _bootstrap_ci(gaps)],
        "gap_pct_median": float(100.0 * np.median(gaps)),
        "gap_pct_p95": float(100.0 * np.percentile(gaps, 95)),
        "gap_pct_p99": float(100.0 * np.percentile(gaps, 99)),
        "gap_definition": "per mission (J_nn - J*) / J*, then averaged (mean per-mission gap)",
        "delta_pct_definition": "(mean J_a - mean J_b) / mean J_b (ratio of means)",
    }

    ckpt_info = _file_info(checkpoint)
    sidecar_info = _file_info(sidecar)
    base_dir = Path(save_dir) if save_dir is not None else PACKAGE_ROOT
    out_json = Path(out_json) if out_json is not None else base_dir / "outputs" / "benchmark_results.json"
    out_md = Path(out_md) if out_md is not None else base_dir / "outputs" / "BENCHMARK.md"
    out_html = Path(out_html) if out_html is not None else base_dir / "outputs" / "benchmark.html"

    results = {
        "schema_version": 2,
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": {
            "path": ckpt_info["path"],
            "bytes": ckpt_info["bytes"],
            "sha256": ckpt_info["sha256"],
            "sidecar_path": sidecar_info["path"],
            "sidecar_bytes": sidecar_info["bytes"],
            "sidecar_sha256": sidecar_info["sha256"],
        },
        "git": _git_info(PACKAGE_ROOT.parent),
        "seeds": {
            "train_seed": train_seed,
            "train_seed_source": validated["train_seed_source"],
            "eval_seed": eval_seed,
            "heldout_stream_base": TEST_STREAM_BASE,
            "sweep_stream_id": SWEEP_STREAM_ID,
        },
        "model": {
            k: meta.get(k)
            for k in ("size", "n_params", "step", "steps_completed", "train_seconds", "batch_size", "learning_rate", "device")
        },
        "problem": {
            "vehicle": "rocket",
            "n_steps": config.N_STEPS,
            "dt": config.DT,
            "horizon": config.N_STEPS * config.DT,
            "max_thrust": config.MAX_THRUST,
            "lambda_fuel": lam,
            "position_limit": plim,
            "velocity_limit": vlim,
            "dynamics": (
                "planar point mass (double integrator), state [x, y, vx, vy], "
                "v' = (F/m) u with F/m = 1 m/s^2, no gravity or drag; "
                "thrust held constant over each step, propagated with the exact ZOH linear transition"
            ),
            "objective": "J = ||p_N - goal||^2 + lambda * sum_k ||u_k||^2",
            "control_bound": f"|u_x|, |u_y| <= {config.MAX_THRUST:g} per step",
            "bound_tolerance": CONTROL_BOUND_TOL,
            "bound_enforcement": (
                f"finite check; reject |u| > {config.MAX_THRUST:g} + {CONTROL_BOUND_TOL:.1e}; "
                "clip only numerical tolerance overshoot"
            ),
            "terminal_condition": (
                "soft: terminal position error is penalized in J, terminal velocity is free "
                "(interception, not rendezvous); E-guidance steers for zero terminal position error "
                "when the goal is reachable within the thrust limit"
            ),
            "folds": folds,
            "missions_per_fold": n,
            "test_missions": folds * n,
            "sampling": (
                f"{folds} disjoint folds x {n} missions; start and goal positions uniform in "
                f"[-{plim}, {plim}]^2 m, initial velocity uniform in [-{vlim}, {vlim}]^2 m/s, "
                f"drawn from PRNG streams fold_in(eval_seed={eval_seed}, {TEST_STREAM_BASE}+i); "
                f"paired velocity sweep drawn from fold_in(eval_seed={eval_seed}, {SWEEP_STREAM_ID})"
            ),
        },
        "environment": _environment_info(default_device),
        "methods": methods,
        "deltas": {
            "neural_minus_convex": deltas("neural", "convex"),
            "neural_minus_optimal": deltas("neural", "optimal"),
            "neural_minus_e_guidance": deltas("neural", "e_guidance"),
            "e_guidance_minus_optimal": deltas("e_guidance", "optimal"),
        },
        "neural_beats_e_guidance_fraction": nn_beats_eg,
        "timing": timing,
        "velocity_sweep": velocity_sweep,
        "stress_out_of_distribution": stress_2x,
        "cross_validation": cv,
        "folds": fold_results,
        "outputs": {
            "json": str(out_json),
            "markdown": str(out_md),
            "html": str(out_html),
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(results), encoding="utf-8")
    print(f"Wrote {out_json}\nWrote {out_md}", flush=True)
    try:
        from .export_benchmark import export
    except ImportError:
        from export_benchmark import export
    export(out_json, out_html)
    return results


def _f(v, d=4):
    return "—" if v is None else f"{v:.{d}f}"


def render_markdown(r):
    M, D, T, CV = r["methods"], r["deltas"], r["timing"], r["cross_validation"]
    P, S, E = r["problem"], r["seeds"], r["environment"]
    C, G_INFO = r["checkpoint"], r["git"]
    names = {
        "neural": "OTiS (neural net)",
        "convex": "Convex optimization (CVXPY + Clarabel)",
        "optimal": "Exact QP optimum (KKT)",
        "e_guidance": "Apollo E-guidance (ZEM law)",
    }
    g = CV["generalization"]
    det = CV["solvers"]["deterministic"]
    rev_str = G_INFO.get("short_revision") or "unknown"
    if G_INFO.get("dirty") is True:
        rev_str += " (dirty)"
    elif G_INFO.get("dirty") is False:
        rev_str += " (clean)"

    single = T["jax_single_plan"]
    batch = T["jax_batch"]
    clar = T["clarabel_single_solve"]
    eg_b = T["e_guidance_batch"]
    kkt_b = T["kkt_vectorized_batch"]
    json_path = r.get("outputs", {}).get("json", "benchmark_results.json")

    lines = [
        "# OTiS Rocket benchmark",
        "",
        f"Generated {r['generated']} by `python -m otis --benchmark`. Raw numbers: `{json_path}`.",
        "",
        f"- Model: **{r['model']['size']}**, {r['model']['n_params']:,} parameters, best step {r['model']['step']} of {r['model']['steps_completed']}, trained {_f(r['model']['train_seconds'], 1)} s on `{r['model']['device']}`.",
        f"- Checkpoint: `{C['path']}` ({C['bytes']:,} bytes, SHA256 `{C['sha256'][:16]}…`); sidecar ({C['sidecar_bytes']:,} bytes, SHA256 `{C['sidecar_sha256'][:16]}…`).",
        f"- Revision: `{rev_str}` on branch `{G_INFO.get('branch') or 'unknown'}`.",
        f"- Environment: `{E['device']}` ({E['device_platform']}), JAX {E['jax']}, CPU `{E['cpu']}` ({E['cpu_count']} logical cores).",
        f"- Seeds: train `{S['train_seed']}` ({S['train_seed_source']}), eval `{S['eval_seed']}`; held-out stream base `{S['heldout_stream_base']}`, paired sweep stream `{S['sweep_stream_id']}`.",
        f"- Problem: Rocket unit plant, {P['n_steps']} steps × {P['dt']} s = {P['horizon']:.2f} s, |u| ≤ {P['max_thrust']:g}, λ = {P['lambda_fuel']:g}, start/goal in ±{P['position_limit']}, initial velocity in ±{P['velocity_limit']}.",
        f"- Test set: {g['folds']} disjoint folds × {g['problems_per_fold']} missions ({P['test_missions']} total). All 4 planners run on every held-out mission.",
        "",
        "Every method is scored by rolling its controls through the same exact ZOH linear-transition simulator with uniform bound enforcement (only numerical tolerance clipped) and objective J = ‖p_N − goal‖² + λ Σ‖u‖².",
        "",
        "## Head-to-head (means over all held-out missions)",
        "",
        "| Method | Objective J | Miss (m) | p99 miss (m) | Control effort Σu² | Δv (m/s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for k in ("neural", "convex", "optimal", "e_guidance"):
        m = M[k]
        lines.append(
            f"| {names[k]} | {_f(m['loss']['mean'], 5)} | {_f(m['miss']['mean'], 4)} | "
            f"{_f(m['miss'].get('p99'), 4)} | {_f(m['fuel']['mean'], 3)} | {_f(m['delta_v']['mean'], 3)} |"
        )
    lines += [
        "",
        "## Numerical deltas",
        "",
        "ΔJ % is a ratio of means: (mean J_a − mean J_b) / mean J_b.",
        "",
        "| Comparison | ΔJ | ΔJ % (of mean) | Δ miss (m) | Δ control effort | Δ control effort % | Δ Δv % |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    labels = {
        "neural_minus_convex": "Neural − convex optimization (Clarabel)",
        "neural_minus_optimal": "Neural − exact optimum (KKT)",
        "neural_minus_e_guidance": "Neural − Apollo E-guidance",
        "e_guidance_minus_optimal": "E-guidance − exact optimum",
    }
    for k, lab in labels.items():
        d = D[k]
        lines.append(
            f"| {lab} | {d['loss']['abs']:+.2e} | {d['loss']['pct']:+.3f}% | {d['miss']['abs']:+.2e} | "
            f"{d['fuel']['abs']:+.2e} | {d['fuel']['pct']:+.3f}% | {d['delta_v']['pct']:+.3f}% |"
        )
    lines += [
        "",
        f"Per mission, the network scores a lower objective than E-guidance on **{100.0 * r['neural_beats_e_guidance_fraction']:.1f}%** of held-out missions.",
        f"Mean per-mission optimality gap of the network: {g['gap_pct_mean']:.3g}% ± {g['gap_pct_std_across_folds']:.3g}% across folds, bootstrap 95% CI [{g['gap_pct_bootstrap_95ci'][0]:.3g}%, {g['gap_pct_bootstrap_95ci'][1]:.3g}%], median {g['gap_pct_median']:.3g}%, p95 {g['gap_pct_p95']:.3g}%, p99 {g['gap_pct_p99']:.3g}%.",
        "",
        "KKT referee vs training: " + (
            f"same discretization (dt = {CV['kkt_consistency']['kkt_dt']} s, N = {CV['kkt_consistency']['kkt_n_steps']}, λ = {CV['kkt_consistency']['lambda_fuel']:g}, Rocket plant matches); "
            f"closed-form terminal map agrees with the exact ZOH simulator to {CV['kkt_consistency']['max_abs_terminal_pos_kkt_map_vs_simulator']:.1e} m on {CV['kkt_consistency']['cases']} KKT plans."
            if CV.get("kkt_consistency", {}).get("consistent")
            else f"MISMATCH: {CV.get('kkt_consistency')}"
        ),
        "",
        "## Timing (warmed, synchronized)",
        "",
        "| Measurement | Device | Batch | Metric | Method |",
        "| --- | --- | --- | --- | --- |",
        f"| Neural net, single-plan median | `{single['device']}` ({single['device_platform']}) | 1 | {single['median_ms']:.3f} ms (p95 {single['p95_ms']:.3f} ms) | {single['method']} |",
    ]
    if "jax_single_plan_cpu" in T:
        scpu = T["jax_single_plan_cpu"]
        lines.append(
            f"| Neural net, single-plan median (CPU) | `{scpu['device']}` ({scpu['device_platform']}) | 1 | {scpu['median_ms']:.3f} ms (p95 {scpu['p95_ms']:.3f} ms) | {scpu['method']} |"
        )
    lines += [
        f"| Neural net, batch throughput | `{batch['device']}` ({batch['device_platform']}) | {batch['batch_size']} | {batch['plans_per_sec']:.0f} plans/s ({batch['ms_per_plan']:.5f} ms/plan, {batch['median_batch_ms']:.3f} ms/batch) | {batch['method']} |",
        f"| Clarabel, single solve (separate) | `{clar['device']}` | 1 | {clar['median_ms']:.3f} ms median (p95 {clar['p95_ms']:.3f} ms, n={clar['cases']}) | {clar['method']} |",
        f"| E-guidance, batch throughput | `{eg_b['device']}` ({eg_b['device_platform']}) | {eg_b['batch_size']} | {eg_b['plans_per_sec']:.0f} plans/s ({eg_b['ms_per_plan']:.5f} ms/plan) | {eg_b['method']} |",
        f"| Exact KKT, vectorized batch | `{kkt_b['device']}` | {kkt_b['batch_size']} | {kkt_b['plans_per_sec']:.0f} plans/s ({kkt_b['ms_per_plan']:.5f} ms/plan) | {kkt_b['method']} |",
        "",
        "Clarabel timing includes one untimed DPP setup solve per fold.",
        "",
        "## Cross-validation",
        "",
        "| Check | Result |",
        "| --- | --- |",
        f"| JAX exact ZOH transition (float32) vs closed form, {CV['integrator']['cases']} random plans | max abs error {CV['integrator']['max_abs_jax_vs_closed_form']:.2e} |",
        f"| JAX exact ZOH transition (float32) vs SciPy DOP853 (rtol 1e-12) | max abs error {CV['integrator']['max_abs_jax_vs_scipy_dop853']:.2e} |",
        f"| Closed form vs DOP853 (both float64) | max abs error {CV['integrator']['max_abs_closed_form_vs_dop853']:.2e} |",
        f"| Autodiff vs finite differences (λ={CV['gradient']['lambda_fuel']:g}), {CV['gradient']['checks']} entries | max abs error {CV['gradient']['max_abs_autodiff_vs_finite_difference']:.2e} |",
        f"| Clarabel vs exact KKT, {det['cases']} deterministic pos/neg active + interior cases (λ={CV['solvers']['lambda_fuel']:g}) | max Δu {det['clarabel']['max_abs_control_diff_vs_exact']:.1e}, max ΔJ {det['clarabel']['max_abs_loss_diff_vs_exact']:.1e} |",
        f"| OSQP vs exact KKT, {det['cases']} deterministic pos/neg active + interior cases (λ={CV['solvers']['lambda_fuel']:g}) | max Δu {det['osqp']['max_abs_control_diff_vs_exact']:.1e}, max ΔJ {det['osqp']['max_abs_loss_diff_vs_exact']:.1e} |",
        f"| Clarabel vs exact KKT across all held-out missions ({CV['convex_vs_exact_on_benchmark']['cases']}) | max ΔJ {CV['convex_vs_exact_on_benchmark']['max_abs_loss_diff']:.1e} |",
        f"| Optimality gap per fold | " + ", ".join(f"{v:.3f}%" for v in g["gap_pct_mean_per_fold"]) + " |",
        "",
        "## Paired velocity sweep",
        "",
        f"Same fixed positions, goals, and normalized velocities (stream `{r['velocity_sweep']['stream_id']}`, n={r['velocity_sweep']['n']}) scaled across velocity multipliers relative to training range ±{r['velocity_sweep']['base_velocity_limit']:g} m/s.",
        "",
        "| Scale | v_lim (m/s) | NN gap median % | NN gap p95 % | NN mean miss (m) | Ref (KKT) mean miss (m) | E-guidance gap median % |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in r["velocity_sweep"]["rows"]:
        lines.append(
            f"| {row['multiplier']:g}× | {row['velocity_limit']:.3g} | {row['neural_gap_pct_median']:.3f}% | "
            f"{row['neural_gap_pct_p95']:.3f}% | {row['neural_mean_miss']:.4f} | {row['reference_mean_miss']:.4f} | "
            f"{row['e_guidance_gap_pct_median']:.3f}% |"
        )
    lines += [
        "",
        "## Notes",
        "",
        "- Two averages appear above: \"ΔJ %\" compares mean objectives across all missions, while the per-mission optimality gap averages each mission's own relative gap (which weights low-cost missions more).",
        "- The exact KKT solver applies only to this linear plant and serves as the ground-truth reference.",
        "- Timing was measured on the actual device and hardware recorded in the JSON; Clarabel includes one untimed DPP setup solve per fold.",
        "",
    ]
    return "\n".join(lines)
