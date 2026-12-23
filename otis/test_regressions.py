"""Regression tests for the issues found in outputs/stress-test/REPORT.md.

    python test_regressions.py          (plain asserts, no pytest needed; numpy only)

Covers the numerical items (stiff drag, long horizons, precision of tiny
controls), the API validation rules and the copy that must not promise
behaviour the objective does not implement.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vehicles as V  # noqa: E402


def exact_point_mass(controls, x0, spec):
    """Independent closed-form propagation of v' = a u - k v - [0, g] (zero-order hold)."""

    k, a, g, dt = spec["drag"], spec["gain"], spec["gravity"], spec["dt"]
    p, v = np.array(x0[:2], float), np.array(x0[2:], float)
    for u in np.clip(np.asarray(controls, float), -1, 1):
        acc = a * u - np.array([0.0, g])
        if k > 1e-12:
            e = math.exp(-k * dt)
            p = p + v * (1 - e) / k + acc / k * (dt - (1 - e) / k)
            v = v * e + acc / k * (1 - e)
        else:
            p = p + v * dt + 0.5 * acc * dt * dt
            v = v + acc * dt
    return np.r_[p, v]


def test_presets_unchanged():
    for vid in ("rocket", "uav", "usv"):
        spec = V.resolve(vid)
        assert spec["substeps"] == 1 and spec["error"] is None, vid


def test_stiff_plants_match_exact_integration():
    rng = np.random.default_rng(0)
    for vid, over in (("usv", {"horizon": 200}), ("uav", {"drag": 100}), ("uav", {"horizon": 200}), ("uav", {"horizon": 600}), ("usv", {}), ("rocket", {})):
        spec = V.resolve(vid, over)
        u = rng.uniform(-1, 1, (V.N, 2))
        x0 = np.array([0.3, -0.2, 0.5, 0.1])
        ours = V.simulate_point_mass(u, x0, spec)[-1]
        ref = exact_point_mass(u, x0, spec)
        scale = max(1.0, np.abs(ref).max())
        assert np.abs(ours - ref).max() / scale < 2e-10, (vid, over, ours, ref)


def test_long_horizon_usv_plan_is_real():
    # Report: KKT controls ~6e-8 "reached" the goal only because RK4 added energy.
    spec = V.resolve("usv", {"horizon": 200})
    out = V.plan_vehicle(spec, [0, 0, 0, 0], [1, 1], methods=["convex"])
    plan = out["plans"]["convex"]
    end = exact_point_mass(plan["controls"], [0, 0, 0, 0], spec)
    assert np.linalg.norm(end[:2] - np.array(plan["path"][-1][:2])) < 1e-5
    assert max(abs(c) for row in plan["controls"] for c in row) > 1e-4  # controls survive serialization


def test_heavy_drag_is_stable():
    spec = V.resolve("uav", {"drag": 100})
    out = V.plan_vehicle(spec, [-5, -3, 1, 0], [5, 4], methods=["convex", "e_guidance"])
    for name, plan in out["plans"].items():
        assert np.isfinite(plan["miss"]) and np.abs(np.array(plan["path"])).max() < 50, name


def test_absurd_stiffness_rejected():
    spec = V.resolve("uav", {"drag": 100000, "mass": 0.01})
    assert spec["substeps"] == 0 and "too stiff" in spec["error"]


def test_near_stationary_classical():
    for vid in ("rocket", "uav", "usv"):
        spec = V.resolve(vid)
        out = V.plan_vehicle(spec, [0, 0, 0, 0], [1e-5, 0], methods=["convex"])
        plan = out["plans"]["convex"]
        assert abs(plan["loss"] - out["optimal_loss"]) < 1e-6, vid  # it is the optimum
        if spec["gravity"] == 0:  # with gravity, hovering costs effort, so the optimum sags slightly
            assert plan["miss"] < 1e-3, vid


def test_api_validation():
    try:
        import server  # needs JAX; skipped on machines without it
    except Exception as exc:  # pragma: no cover
        print(f"  (skipping API validation: {exc.__class__.__name__})")
        return
    ok = {"x0": [0, 0, 0, 0], "goal": [1, 1], "vehicle": "rocket"}
    server.validate_plan_request(ok)
    for bad in ({**ok, "vehicle": "car"}, {**ok, "x0": [1, 2]}, {**ok, "x0": None}, {"goal": [1, 1]},
                {**ok, "vehicle": []}, {**ok, "vehicle": {}}, {**ok, "methods": [{}]},
                {**ok, "methods": [[]]}, {**ok, "methods": ["magic"]}, {**ok, "params": {"mass": "heavy"}}, {**ok, "x0": [0, 0, float("inf"), 0]}):
        try:
            server.validate_plan_request(bad)
        except server.BadRequest:
            continue
        raise AssertionError(f"accepted invalid request {bad}")


def test_about_copy_is_honest():
    html = (Path(__file__).resolve().parent / "web" / "index.html").read_text(encoding="utf-8")
    assert "exact rendezvous" not in html and "hits exactly" not in html
    assert "even on reachable missions" in html and "not a reachability guarantee" in html


def test_long_horizon_uav_continuous_miss():
    for horizon in (200, 600):
        spec = V.resolve("uav", {"horizon": horizon})
        plan = V.plan_vehicle(spec, [0, 0, 0, 0], [1, 1], methods=["convex"])["plans"]["convex"]
        end = exact_point_mass(plan["controls"], [0, 0, 0, 0], spec)
        assert abs(np.linalg.norm(end[:2] - [1, 1]) - plan["miss"]) < 1e-6, (horizon, end, plan["miss"])


def test_rejected_plant_current_diagnostics():
    spec = V.resolve("uav", {"drag": 100000})
    assert spec["error"] and abs(spec["derived"]["top_speed"] - 0.0003) < 1e-12
    assert np.isfinite(spec["derived"]["stiffness"])
    assert 0 < spec["derived"]["reach"] < 0.01


def test_malformed_types_http_400():
    import server
    # Exercise the actual handler/catch path without a socket, server or Session.
    class NoPlanning:
        def plan(self, *args):
            raise AssertionError("invalid request reached planning")
    handler = server.make_handler(NoPlanning())
    ok = {"x0": [0, 0, 0, 0], "goal": [1, 1], "vehicle": "rocket"}
    class Request:
        path = "/api/plan"
        def _body(self):
            return self.body
        def _json(self, payload, code=200):
            self.code, self.payload = code, payload
    for extra in ({"vehicle": []}, {"vehicle": {}}, {"methods": [{}]}):
        req = Request()
        req.body = {**ok, **extra}
        handler.do_POST(req)
        assert req.code == 400 and req.payload["kind"] == "invalid", req.payload
    server.validate_plan_request({**ok, "methods": ["convex", "e_guidance", "neural"]})


def test_jax_exact_transition_and_gradient():
    import jax
    import jax.numpy as jnp
    from simulator import simulate
    rng = np.random.default_rng(42)
    # Float64 checks isolate integrator error from JAX's default float32 roundoff.
    with jax.enable_x64():
        for vid, over in (("uav", {"horizon": 600}), ("usv", {"horizon": 200}),
                          ("uav", {"drag": 100}), ("rocket", {})):
            spec = V.resolve(vid, over)
            u = rng.uniform(-1, 1, (V.N, 2))
            x0 = np.array([0.3, -0.2, 0.5, 0.1])
            end, _ = simulate(jnp.array(u), jnp.array(x0), spec["dt"], V.plant_tuple(spec))
            assert np.max(np.abs(np.asarray(end) - exact_point_mass(u, x0, spec))) < 1e-8
        spec = V.resolve("usv")
        gradient = jax.grad(lambda u: simulate(u, jnp.zeros(4), spec["dt"], V.plant_tuple(spec))[0][0])(jnp.zeros((V.N, 2)))
        assert np.allclose(np.asarray(gradient)[:, 0], V.influence_weights(spec), atol=1e-10)


def test_frontend_mirrors():
    root = Path(__file__).resolve().parent.parent
    for name in ("app.js", "plant.js", "index.html"):
        assert (root / "otis" / "web" / name).read_bytes() == (root / "docs" / name).read_bytes(), name


def test_near_zero_drag_and_parity():
    import jax
    import jax.numpy as jnp
    import baselines as B
    import simulator as S

    rocket = V.resolve("rocket")
    dt = rocket["dt"]
    # Parity of influence weights and KKT solver between vehicles.py and baselines.py/simulator.py
    w_v = V.influence_weights(rocket)
    w_s, _c, _h = S.terminal_map(V.N, dt)
    assert np.allclose(w_v, w_s, atol=1e-12, rtol=1e-12)

    rng = np.random.default_rng(7)
    x0 = np.array([0.4, -0.3, 0.25, -0.2], dtype=np.float64)
    goal = np.array([-1.2, 1.5], dtype=np.float64)
    u_v = V.qp_solve_point_mass(x0, goal, rocket)
    u_b = B.qp_solve_exact(x0[None, :], goal[None, :], lambda_fuel=rocket["lambda_fuel"])[0]
    assert np.allclose(u_v, u_b, atol=1e-11, rtol=1e-11)

    # Independent 50-digit Decimal oracle (zero catastrophic cancellation near drag=0).
    from decimal import Decimal, localcontext

    def decimal_exact_point_mass(controls, x0_vals, spec):
        with localcontext() as ctx:
            ctx.prec = 50
            k = Decimal(str(spec["drag"]))
            a = Decimal(str(spec["gain"]))
            g = Decimal(str(spec["gravity"]))
            dt_d = Decimal(str(spec["dt"]))
            px, py, vx, vy = [Decimal(str(float(val))) for val in x0_vals]
            if k == 0:
                e, tau, q = Decimal(1), dt_d, dt_d * dt_d / Decimal(2)
            else:
                e = (-k * dt_d).exp()
                tau = (Decimal(1) - e) / k
                q = (dt_d - tau) / k
            for u_row in controls:
                ax = a * Decimal(str(float(u_row[0])))
                ay = a * Decimal(str(float(u_row[1]))) - g
                px, py = px + tau * vx + q * ax, py + tau * vy + q * ay
                vx, vy = e * vx + tau * ax, e * vy + tau * ay
            return np.array([float(px), float(py), float(vx), float(vy)], dtype=np.float64)

    # Continuity across the Taylor-series switch at |drag * dt| = 1e-3 and exact parity.
    z_switch = 1e-3
    drags = [0.0, 1e-12, 1e-7, (z_switch * 0.999) / dt, (z_switch * 1.001) / dt, 0.05, 5.0]
    with jax.enable_x64():
        for drag in drags:
            c_v = V.point_mass_coefficients(drag, dt)
            c_s = S.point_mass_coefficients(drag, dt)
            assert np.allclose(c_v, c_s, atol=0.0, rtol=0.0), drag
            spec = V.resolve("rocket", {"drag": drag})
            u = rng.uniform(-1.0, 1.0, (V.N, 2))
            end_jax, _ = S.simulate(jnp.array(u), jnp.array(x0), dt, V.plant_tuple(spec))
            end_np = V.simulate_point_mass(u, x0, spec)[-1]
            end_ref = decimal_exact_point_mass(u, x0, spec)
            assert np.max(np.abs(np.asarray(end_jax) - end_ref)) < 1e-12, drag
            assert np.max(np.abs(end_np - end_ref)) < 1e-12, drag
    c_below = S.point_mass_coefficients((z_switch * 0.999) / dt, dt)
    c_above = S.point_mass_coefficients((z_switch * 1.001) / dt, dt)
    assert np.allclose(c_below, c_above, rtol=1e-5, atol=1e-8), (c_below, c_above)


def test_bound_active_solver_crosscheck_and_bound_enforcement():
    import baselines as B
    import evaluate as E

    # Uniform bound enforcement: clips numerical tolerance, rejects genuine violations & non-finite.
    u_ok = np.zeros((1, 50, 2), dtype=np.float64)
    u_ok[0, 0, 0] = 1.0 + 0.5 * B.CONTROL_BOUND_TOL
    u_ok[0, 1, 1] = -(1.0 + 0.5 * B.CONTROL_BOUND_TOL)
    clipped, viol = B.enforce_control_bounds(u_ok, max_thrust=1.0)
    assert 0.0 < viol <= B.CONTROL_BOUND_TOL
    assert np.max(np.abs(clipped)) == 1.0

    for bad_val in (1.0 + 10.0 * B.CONTROL_BOUND_TOL, -(1.0 + 10.0 * B.CONTROL_BOUND_TOL), float("nan"), float("inf")):
        u_bad = np.zeros((1, 50, 2), dtype=np.float64)
        u_bad[0, 0, 0] = bad_val
        try:
            B.enforce_control_bounds(u_bad, max_thrust=1.0)
        except ValueError:
            continue
        raise AssertionError(f"accepted out-of-bounds/non-finite control {bad_val}")

    # Deterministic pos/neg bound-active + mixed + interior solver crosscheck across two lambdas.
    for lam in (0.01, 0.05):
        cv = E.crossval_solvers(None, None, n=0, lambda_fuel=lam)
        assert abs(cv["lambda_fuel"] - lam) < 1e-12
        det = cv["deterministic"]
        by_name = {r["name"]: r for r in det["regimes"]}
        assert by_name["positive_bound_active"]["positive_active_entries"] > 0
        assert by_name["positive_bound_active"]["negative_active_entries"] == 0
        assert by_name["negative_bound_active"]["negative_active_entries"] > 0
        assert by_name["negative_bound_active"]["positive_active_entries"] == 0
        assert by_name["mixed_bound_active"]["positive_active_entries"] > 0
        assert by_name["mixed_bound_active"]["negative_active_entries"] > 0
        assert by_name["interior"]["positive_active_entries"] == 0
        assert by_name["interior"]["negative_active_entries"] == 0
        assert by_name["interior"]["max_abs_control"] < 0.9
        for solver_name in ("clarabel", "osqp"):
            assert det[solver_name]["max_abs_control_diff_vs_exact"] < 1e-4, (lam, solver_name, det[solver_name])
            assert det[solver_name]["max_abs_loss_diff_vs_exact"] < 1e-4, (lam, solver_name, det[solver_name])
            assert det[solver_name]["max_control_violation_pre_clip"] <= B.CONTROL_BOUND_TOL

    # Confirm non-default lambda actually changes the KKT solution.
    _names, x0_det, g_det = E.deterministic_solver_cases(lambda_fuel=0.05)
    u_01 = B.qp_solve_exact(x0_det, g_det, lambda_fuel=0.01)
    u_05 = B.qp_solve_exact(x0_det, g_det, lambda_fuel=0.05)
    assert np.max(np.abs(u_01 - u_05)) > 1e-2


def test_metadata_lambda_and_seed_validation():
    import baselines as B
    import evaluate as E

    good = {
        "seed": 0,
        "lambda_fuel": 0.01,
        "position_limit": 2.0,
        "velocity_limit": 0.5,
        "n_steps_horizon": 50,
        "dt": 0.08,
        "plant": {"gain": 1.0, "gravity": 0.0, "drag": 0.0, "horizon": 4.0},
    }
    parsed = E.validate_rocket_metadata(good)
    assert parsed["train_seed"] == 0 and parsed["lambda_fuel"] == 0.01

    invalid_metas = [
        {**good, "vehicle": "uav"},
        {**good, "vehicle_id": "usv"},
        {**good, "plant": {**good["plant"], "drag": 0.3}},
        {**good, "plant": {**good["plant"], "gravity": 9.81}},
        {**good, "plant": {**good["plant"], "gain": 20.0}},
        {**good, "plant": {**good["plant"], "horizon": 25.0}},
        {k: v for k, v in good.items() if k != "plant"},
        {**good, "n_steps_horizon": 40},
        {**good, "dt": 0.1},
        {**good, "max_thrust": 2.0},
        {k: v for k, v in good.items() if k != "lambda_fuel"},
    ]
    for bad_lam in (0, -0.01, float("nan"), float("inf"), True, "0.01", None):
        invalid_metas.append({**good, "lambda_fuel": bad_lam})
        try:
            B.validate_lambda_fuel(bad_lam)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid lambda_fuel {bad_lam!r}")

    for meta in invalid_metas:
        try:
            E.validate_rocket_metadata(meta)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid metadata {meta!r}")

    # eval_seed must differ from train_seed; convex_subset cannot drop held-out missions.
    import tempfile
    import json
    import jax
    import network as N
    from flax import serialization

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "best_params.pkl"
        model = N.build_policy("small")
        params = N.init_params(model, jax.random.PRNGKey(0))
        ckpt.write_bytes(serialization.to_bytes(params))
        ckpt.with_suffix(".json").write_text(json.dumps({**good, "size": "small"}), encoding="utf-8")
        for kw in ({"eval_seed": 0}, {"convex_subset": 1, "n": 4}):
            try:
                E.run_benchmark(ckpt, save_dir=tmp, folds=1, **kw)
            except ValueError:
                continue
            raise AssertionError(f"accepted invalid run_benchmark args {kw}")


def test_cpu_benchmark_smoke_cli():
    import json
    import subprocess
    import tempfile
    import jax
    import network as N
    from flax import serialization
    import plot_benchmark

    repo_root = Path(__file__).resolve().parent.parent
    tracked_md = repo_root / "BENCHMARK.md"
    tracked_html = repo_root / "exports" / "benchmark.html"
    md_before = tracked_md.read_bytes()
    html_before = tracked_html.read_bytes()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        ckpt_dir = tmp_path / "ckpt"
        ckpt_dir.mkdir()
        ckpt = ckpt_dir / "best_params.pkl"
        save_dir = tmp_path / "run"

        model = N.build_policy("small")
        params = N.init_params(model, jax.random.PRNGKey(0))
        ckpt.write_bytes(serialization.to_bytes(params))
        meta = {
            "seed": 0,
            "size": "small",
            "n_params": N.count_params(params),
            "position_limit": 2.0,
            "velocity_limit": 0.5,
            "lambda_fuel": 0.02,
            "learning_rate": 6e-4,
            "batch_size": 16,
            "n_steps_horizon": 50,
            "dt": 0.08,
            "device": str(jax.devices()[0]),
            "plant": {"gain": 1.0, "gravity": 0.0, "drag": 0.0, "horizon": 4.0},
            "step": 0,
            "steps_completed": 0,
            "train_seconds": 0.0,
        }
        ckpt.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")

        env = {"JAX_PLATFORMS": "cpu", "PATH": __import__("os").environ.get("PATH", "")}
        main_py = repo_root / "otis" / "main.py"
        proc = subprocess.run(
            [
                sys.executable, str(main_py), "--benchmark",
                "--checkpoint", str(ckpt),
                "--save-dir", str(save_dir),
                "--benchmark-folds", "2",
                "--benchmark-cases", "4",
                "--eval-seed", "1",
            ],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr

        out_json = save_dir / "outputs" / "benchmark_results.json"
        out_md = save_dir / "outputs" / "BENCHMARK.md"
        out_html = save_dir / "outputs" / "benchmark.html"
        assert out_json.exists() and out_md.exists() and out_html.exists()

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["seeds"]["train_seed"] == 0
        assert data["seeds"]["eval_seed"] == 1
        assert data["seeds"]["heldout_stream_base"] != data["seeds"]["sweep_stream_id"]
        assert data["checkpoint"]["bytes"] == ckpt.stat().st_size
        assert len(data["checkpoint"]["sha256"]) == 64
        assert len(data["checkpoint"]["sidecar_sha256"]) == 64
        assert data["git"]["revision"] is not None
        assert isinstance(data["git"]["dirty"], bool)
        assert data["problem"]["lambda_fuel"] == 0.02
        assert data["problem"]["test_missions"] == 8
        assert data["cross_validation"]["convex_vs_exact_on_benchmark"]["cases"] == 8
        assert data["cross_validation"]["solvers"]["lambda_fuel"] == 0.02
        assert "speedup_neural_vs_convex" not in data
        assert "jax_single_plan" in data["timing"]
        assert "jax_batch" in data["timing"]
        assert data["timing"]["jax_batch"]["batch_size"] == 4
        assert "clarabel_single_solve" in data["timing"]
        assert data["timing"]["clarabel_single_solve"]["cases"] == 8
        assert data["velocity_sweep"]["multipliers"] == [1.0, 1.5, 2.0, 3.0, 4.0]
        assert data["environment"]["device_platform"] == "cpu"
        assert "neural_batched_gpu" not in json.dumps(data).lower()
        assert "rk4" not in out_md.read_text(encoding="utf-8").lower()
        assert "rk4" not in out_html.read_text(encoding="utf-8").lower()
        assert "(gpu)" not in out_html.read_text(encoding="utf-8").lower()
        assert "ryzen" not in out_md.read_text(encoding="utf-8").lower()

        # Standalone --export-benchmark honors --save-dir
        out_html.unlink()
        exp = subprocess.run(
            [sys.executable, str(main_py), "--export-benchmark", "--save-dir", str(save_dir)],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert exp.returncode == 0, exp.stdout + exp.stderr
        assert out_html.exists()

        # Figure generator produces a non-empty PNG from JSON
        png = plot_benchmark.plot_benchmark(out_json, save_dir / "outputs" / "benchmark_summary.png")
        assert png.exists() and png.read_bytes().startswith(b"\x89PNG")

    assert tracked_md.read_bytes() == md_before
    assert tracked_html.read_bytes() == html_before


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} regression tests passed")
