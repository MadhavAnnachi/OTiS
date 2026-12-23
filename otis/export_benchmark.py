"""Export the benchmark as one standalone, hand-editable HTML file.

    python -m otis --export-benchmark [--save-dir DIR]
    python otis/export_benchmark.py [results.json] [out.html]

By default reads ``otis/outputs/benchmark_results.json`` and writes
``otis/outputs/benchmark.html`` (isolated from historical
``exports/benchmark.html``). The page is plain HTML and CSS with every number
written in as text: no JavaScript, no server, no external files except the
optional Google Fonts link (it falls back to system fonts offline).
"""

from __future__ import annotations

import html
import json
import math
import sys
import time
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
DEFAULT_IN = PACKAGE_ROOT / "outputs" / "benchmark_results.json"
DEFAULT_OUT = PACKAGE_ROOT / "outputs" / "benchmark.html"


def sig3(v):
    if v is None or not math.isfinite(v):
        return "—"
    if abs(v) >= 1000:
        return f"{round(v):,}"
    s = f"{v:.3g}"
    if "e" in s:  # expand small numbers instead of exponent notation
        s = f"{v:.{max(0, 2 - int(math.floor(math.log10(abs(v)))))}f}"
    return s


def signed_pct(v, d=2):
    return f"{'+' if v >= 0 else '−'}{abs(v):.{d}f}%"


def delta_cell(v, d, pct=False):
    cls = "good" if v < 0 else "bad" if v > 0 else ""
    sign = "+" if v >= 0 else "−"
    if pct:
        txt = f"{sign}{abs(v):.3f}%"
    elif abs(v) < 1e-2:
        txt = f"{sign}{abs(v):.2e}"
    else:
        txt = f"{sign}{abs(v):.{d}f}"
    return f'<td class="{cls}">{txt}</td>'


CSS = """
:root {
  /* Edit these to restyle the whole page. */
  --bg: #333333; --panel: #333333; --line: #5e5e5e; --sep: #474747;
  --text: #ececec; --text-2: #b4b4b4; --text-3: #8c8c8c;
  --accent: #f0bc5a; --green: #52c08a; --red: #e65b55; --coral: #ee7f5c; --purple: #a898f2;
  --serif: "Newsreader", "Iowan Old Style", Palatino, serif;
  --sans: "Source Sans 3", "Segoe UI", system-ui, sans-serif;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html, body { margin: 0; background: var(--bg); color: var(--text); font-family: var(--sans); -webkit-font-smoothing: antialiased; }
main { max-width: 1600px; margin: 0 auto; padding: 48px 32px 64px; }
header.page { text-align: center; margin-bottom: 36px; }
header.page h1 { font-family: var(--serif); font-weight: 500; font-size: 56px; letter-spacing: -0.02em; margin: 0 0 12px; }
header.page p { font-family: var(--serif); font-style: italic; font-size: 22px; color: var(--text-2); max-width: 900px; margin: 0 auto; line-height: 1.45; }
section { border: 1px solid var(--line); background: var(--panel); padding: 24px 28px; margin-bottom: 22px; }
section > h2 { margin: 0 0 16px; font-size: 24px; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 20px; margin-bottom: 22px; }
.tile { border: 1px solid var(--line); padding: 26px 26px 22px; }
.t-lab { font-size: 16px; font-weight: 600; color: var(--text-2); }
.t-val { font-size: 46px; font-weight: 700; letter-spacing: -0.03em; line-height: 1.1; margin: 10px 0 6px; font-variant-numeric: tabular-nums; }
.t-sub { font-size: 15px; color: var(--text-2); line-height: 1.4; }
.c-gold { color: var(--accent); } .c-green { color: var(--green); } .c-purple { color: var(--purple); } .c-coral { color: var(--coral); }
table { width: 100%; border-collapse: collapse; font-size: 16px; }
th { text-align: right; font-size: 13px; font-weight: 600; color: var(--text-2); padding: 9px 12px; border-bottom: 1px solid var(--sep); white-space: nowrap; }
td { text-align: right; padding: 12px; border-bottom: 1px solid var(--sep); font-family: var(--mono); font-size: 15px; font-variant-numeric: tabular-nums; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; font-family: var(--sans); font-size: 16px; }
td:first-child { font-weight: 500; }
tr:last-child td { border-bottom: 0; }
td.good { color: var(--green); } td.bad { color: var(--red); }
dl.defs { margin: 0; border-top: 1px solid var(--sep); }
dl.defs > div { display: grid; grid-template-columns: 220px 1fr; gap: 16px; padding: 11px 0; border-bottom: 1px solid var(--sep); }
dl.defs > div:last-child { border-bottom: 0; }
dt { color: var(--accent); font-weight: 600; font-size: 16px; }
dd { margin: 0; font-size: 16px; line-height: 1.45; }
.legend { display: flex; flex-wrap: wrap; gap: 8px 24px; margin-top: 14px; font-size: 14.5px; color: var(--text-2); }
.legend i { display: inline-block; width: 12px; height: 12px; margin-right: 7px; vertical-align: -1px; }
.legend .g { background: var(--green); } .legend .r { background: var(--red); }
.legend .note { color: var(--text-3); }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
.two > section { margin-bottom: 22px; }
ul.checks { list-style: none; margin: 0; padding: 0; }
ul.checks li { display: flex; gap: 14px; padding: 12px 0; border-bottom: 1px solid var(--sep); }
ul.checks li:last-child { border-bottom: 0; }
.ok { width: 26px; height: 26px; background: var(--green); color: #2b2b2b; display: grid; place-items: center; flex: none; font-weight: 700; }
.c-t { font-weight: 500; font-size: 16px; }
.c-v { font-family: var(--mono); font-size: 14px; color: var(--text-2); margin-top: 2px; }
.bars { display: flex; flex-direction: column; gap: 17px; }
.bar-lab { display: flex; justify-content: space-between; gap: 12px; font-size: 15.5px; margin-bottom: 6px; }
.bar-lab span:last-child { font-family: var(--mono); font-size: 14px; color: var(--text-2); white-space: nowrap; }
.bar-track { height: 12px; background: #2a2a2a; }
.bar-fill { height: 100%; }
small, .foot { color: var(--text-3); font-size: 14px; }
.foot { text-align: center; margin-top: 10px; line-height: 1.5; }
.tw { overflow-x: auto; }
@media (max-width: 1100px) { .tiles { grid-template-columns: repeat(2, 1fr); } .two { grid-template-columns: 1fr; } }
@media (max-width: 700px) {
  main { padding: 28px 16px 40px; }
  header.page h1 { font-size: 38px; } header.page p { font-size: 18px; }
  .tiles { grid-template-columns: 1fr; }
  section { padding: 18px 16px; }
  dl.defs > div { grid-template-columns: 1fr; gap: 4px; }
}
"""


def render(r: dict) -> str:
    M, D, T, CV = r["methods"], r["deltas"], r["timing"], r["cross_validation"]
    G = CV["generalization"]
    P = r.get("problem", {})
    S = r.get("seeds", {})
    E = r.get("environment", {})
    C = r.get("checkpoint", {})
    GIT = r.get("git", {})
    SW = r.get("velocity_sweep", {})
    n_test = P.get("test_missions", G["folds"] * G["problems_per_fold"])
    eg = D["neural_minus_e_guidance"]
    dv = eg["delta_v"]["pct"]
    e = html.escape

    single = T["jax_single_plan"]
    batch = T["jax_batch"]
    clar = T["clarabel_single_solve"]
    eg_b = T["e_guidance_batch"]
    kkt_b = T["kkt_vectorized_batch"]
    dev_tag = f"{single['device']} ({single['device_platform']})"

    tiles = [
        (
            "c-gold",
            "Mean per-mission gap",
            f"{sig3(G['gap_pct_mean'])}%",
            f"95% CI {sig3(G['gap_pct_bootstrap_95ci'][0])}–{sig3(G['gap_pct_bootstrap_95ci'][1])}% · median {sig3(G['gap_pct_median'])}% vs exact optimum",
        ),
        (
            "c-green",
            f"JAX batch throughput · batch {batch['batch_size']:,}",
            f"{batch['plans_per_sec']:,.0f}/s",
            f"{batch['ms_per_plan']:.4f} ms/plan on {batch['device']} ({batch['device_platform']})",
        ),
        (
            "c-purple",
            "Single-plan latency (separate)",
            f"{single['median_ms']:.2f} ms",
            f"neural median on {dev_tag} · Clarabel single solve {clar['median_ms']:.2f} ms (CPU)",
        ),
        (
            "c-coral",
            "Control effort vs Apollo E-guidance",
            signed_pct(eg["fuel"]["pct"]),
            f"for {M['neural']['miss']['mean']:.4f} m terminal miss · Apollo uses {abs(dv):.2f}% {'less' if dv >= 0 else 'more'} Δv",
        ),
    ]
    tiles_html = "\n".join(
        f'    <div class="tile"><div class="t-lab">{e(l)}</div><div class="t-val {c}">{e(v)}</div><div class="t-sub">{e(s)}</div></div>'
        for c, l, v, s in tiles
    )

    dt, N, lam = P.get("dt"), P.get("n_steps"), P.get("lambda_fuel")
    horizon = P.get("horizon", (N or 0) * (dt or 0))
    rev = GIT.get("short_revision") or "unknown"
    if GIT.get("dirty") is True:
        rev += " (dirty)"
    elif GIT.get("dirty") is False:
        rev += " (clean)"

    defs = [
        (
            "Dynamics",
            "Planar point mass (double integrator), state [x, y, v<sub>x</sub>, v<sub>y</sub>]: "
            "v̇ = (F/m)·u with F/m = 1 m/s², no gravity or drag. Thrust is held constant over each "
            "step and propagated with the exact zero-order-hold (ZOH) linear transition.",
        ),
        ("Time step / horizon", f"dt = {dt} s · N = {N} steps (T = {horizon:.2f} s)"),
        (
            "Objective",
            f"J = ‖p<sub>N</sub> − goal‖² + λ·Σ<sub>k</sub>‖u<sub>k</sub>‖², λ = {lam}; "
            f"|u<sub>x</sub>|, |u<sub>y</sub>| ≤ {P.get('max_thrust', 1):g} per step "
            f"(tolerance {P.get('bound_tolerance', 1e-6):.1e}, clip only numerical tolerance)",
        ),
        (
            "Terminal condition",
            "Soft penalty on terminal position; terminal velocity is free (interception, not rendezvous). "
            "E-guidance steers for zero terminal position error when reachable within the thrust limit.",
        ),
        (
            "Held-out missions",
            f"{n_test:,} ({G['folds']} disjoint folds × {G['problems_per_fold']:,}), all 4 planners on every mission",
        ),
        (
            "Seeds & streams",
            f"train seed {S.get('train_seed')} ({S.get('train_seed_source')}) · eval seed {S.get('eval_seed')} · "
            f"held-out fold_in base {S.get('heldout_stream_base')} · paired sweep stream {S.get('sweep_stream_id')}",
        ),
        (
            "Checkpoint & git",
            f"{e(str(C.get('bytes')))} bytes · SHA256 {e(str(C.get('sha256', ''))[:16])}… · "
            f"sidecar SHA256 {e(str(C.get('sidecar_sha256', ''))[:16])}… · rev {e(rev)}",
        ),
    ]
    defs_html = "\n".join(f"      <div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in defs)

    names = {
        "neural": "OTiS (neural net)",
        "convex": "Convex optimization (Clarabel)",
        "optimal": "Exact optimum (KKT)",
        "e_guidance": "Apollo E-guidance",
    }
    h2h = "\n".join(
        f"      <tr><td>{n}</td><td>{M[k]['loss']['mean']:.5f}</td><td>{M[k]['miss']['mean']:.4f}</td>"
        f"<td>{M[k]['miss'].get('p99', float('nan')):.4f}</td><td>{M[k]['fuel']['mean']:.3f}</td>"
        f"<td>{M[k]['delta_v']['mean']:.3f}</td></tr>"
        for k, n in names.items()
    )

    labs = {
        "neural_minus_convex": "Network − convex optimization",
        "neural_minus_optimal": "Network − exact optimum",
        "neural_minus_e_guidance": "Network − E-guidance",
        "e_guidance_minus_optimal": "E-guidance − exact optimum",
    }
    deltas = "\n".join(
        f"      <tr><td>{l}</td>{delta_cell(D[k]['loss']['abs'], 5)}{delta_cell(D[k]['loss']['pct'], 2, True)}"
        f"{delta_cell(D[k]['miss']['abs'], 4)}{delta_cell(D[k]['fuel']['abs'], 3)}"
        f"{delta_cell(D[k]['fuel']['pct'], 2, True)}{delta_cell(D[k]['delta_v']['pct'], 2, True)}</tr>"
        for k, l in labs.items()
        if k in D
    )

    KC = CV.get("kkt_consistency")
    det = CV["solvers"]["deterministic"]
    checks = []
    if KC:
        checks.append((
            "KKT referee = training problem",
            f"dt {KC['kkt_dt']} s, N {KC['kkt_n_steps']}, λ={KC['lambda_fuel']:g}; "
            f"terminal map vs simulator {KC['max_abs_terminal_pos_kkt_map_vs_simulator']:.1e} m on {KC['cases']} plans"
            if KC["consistent"]
            else "MISMATCH",
        ))
    checks += [
        (
            "Exact ZOH simulator vs closed-form physics",
            f"max error {CV['integrator']['max_abs_jax_vs_closed_form']:.1e} over {CV['integrator']['cases']} random plans",
        ),
        (
            "Exact ZOH simulator vs SciPy DOP853",
            f"max error {CV['integrator']['max_abs_jax_vs_scipy_dop853']:.1e} (independent 8th-order integrator)",
        ),
        (
            "Autodiff vs finite differences",
            f"max error {CV['gradient']['max_abs_autodiff_vs_finite_difference']:.1e} over {CV['gradient']['checks']} entries (λ={CV['gradient']['lambda_fuel']:g})",
        ),
        (
            "Clarabel vs exact KKT (active + interior)",
            f"max Δu {det['clarabel']['max_abs_control_diff_vs_exact']:.1e}, max ΔJ {det['clarabel']['max_abs_loss_diff_vs_exact']:.1e} on {det['cases']} deterministic cases",
        ),
        (
            "OSQP vs exact KKT (active + interior)",
            f"max Δu {det['osqp']['max_abs_control_diff_vs_exact']:.1e}, max ΔJ {det['osqp']['max_abs_loss_diff_vs_exact']:.1e} on {det['cases']} deterministic cases",
        ),
        (
            f"{G['folds']}-fold generalization",
            "mean per-mission gap " + " · ".join(f"{sig3(v)}%" for v in G["gap_pct_mean_per_fold"]),
        ),
    ]
    checks_html = "\n".join(
        f'      <li><span class="ok">✓</span><div><div class="c-t">{e(t)}</div><div class="c-v">{e(v)}</div></div></li>'
        for t, v in checks
    )

    bars = [
        (f"Neural · single plan ({single['device']}, {single['device_platform']})", single["median_ms"], "var(--accent)"),
    ]
    if "jax_single_plan_cpu" in T:
        scpu = T["jax_single_plan_cpu"]
        bars.append((f"Neural · single plan ({scpu['device']}, cpu)", scpu["median_ms"], "var(--accent)"))
    bars += [
        (f"Neural · batched ({batch['batch_size']:,} plans, {batch['device_platform']})", batch["ms_per_plan"], "var(--accent)"),
        (f"Clarabel · single solve (cpu, n={clar['cases']:,})", clar["median_ms"], "var(--green)"),
        (f"E-guidance · batched ({eg_b['batch_size']:,} plans, {eg_b['device_platform']})", eg_b["ms_per_plan"], "var(--coral)"),
        (f"Exact KKT · batched ({kkt_b['batch_size']:,} plans, cpu)", kkt_b["ms_per_plan"], "var(--purple)"),
    ]
    hi = math.log10(max(b[1] for b in bars)) + 0.3
    lo = math.log10(max(min(b[1] for b in bars), 1e-9)) - 0.3
    bars_html = "\n".join(
        f'      <div><div class="bar-lab"><span>{e(l)}</span><span>{(f"{v:.1e}" if v < 0.01 else f"{v:.3f}")} ms/plan</span></div>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{max(2.0, 100 * (math.log10(max(v, 1e-9)) - lo) / (hi - lo)):.1f}%;background:{c}"></div></div></div>'
        for l, v, c in bars
    )

    sweep_rows_html = "\n".join(
        f"      <tr><td>{row['multiplier']:g}×</td><td>{row['velocity_limit']:.3g}</td>"
        f"<td>{row['neural_gap_pct_median']:.3f}%</td><td>{row['neural_gap_pct_p95']:.3f}%</td>"
        f"<td>{row['neural_mean_miss']:.4f}</td><td>{row['reference_mean_miss']:.4f}</td>"
        f"<td>{row['e_guidance_gap_pct_median']:.3f}%</td></tr>"
        for row in SW.get("rows", [])
    )

    model = r.get("model", {})
    foot = (
        f"{model.get('size')} model · {model.get('n_params', 0):,} parameters · "
        f"{G['folds']} × {G['problems_per_fold']:,} held-out missions · "
        f"device {E.get('device')} ({E.get('device_platform')}) · CPU {E.get('cpu')} · "
        f"run {r.get('generated')} · exported {time.strftime('%Y-%m-%d %H:%M')}"
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OTiS Rocket benchmark</title>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400..700;1,6..72,300..500&family=Source+Sans+3:wght@400..700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<!-- Generated by otis/export_benchmark.py from benchmark_results.json.
     Every number below is plain text: edit freely. Re-exporting overwrites this file. -->
<main>
  <header class="page">
    <h1>Rocket guidance benchmark.</h1>
    <p>Disjoint held-out Rocket missions, all four planners scored by the exact ZOH transition simulator. Timings are warmed and synchronized, with one untimed DPP setup solve per fold for Clarabel.</p>
  </header>

  <div class="tiles">
{tiles_html}
  </div>

  <section>
    <h2>Problem &amp; provenance</h2>
    <dl class="defs">
{defs_html}
    </dl>
  </section>

  <section>
    <h2>Head-to-head</h2>
    <div class="tw"><table>
      <thead><tr><th>Method</th><th>Objective J</th><th>Miss (m)</th><th>p99 miss (m)</th><th>Control effort Σu²</th><th>Δv (m/s)</th></tr></thead>
      <tbody>
{h2h}
      </tbody>
    </table></div>
  </section>

  <section>
    <h2>Numerical deltas</h2>
    <div class="tw"><table>
      <thead><tr><th>Comparison</th><th>ΔJ</th><th>ΔJ % (of mean)</th><th>Δ miss (m)</th><th>Δ control effort</th><th>Δ control effort %</th><th>Δ Δv %</th></tr></thead>
      <tbody>
{deltas}
      </tbody>
    </table></div>
    <div class="legend"><span><i class="g"></i>green = better for the first method</span><span><i class="r"></i>red = worse for the first method</span><span class="note">ΔJ % is a ratio of means: (mean J<sub>a</sub> − mean J<sub>b</sub>) / mean J<sub>b</sub>. Lower is better in every column.</span></div>
  </section>

  <div class="two">
    <section>
      <h2>Cross-validation</h2>
      <ul class="checks">
{checks_html}
      </ul>
    </section>
    <section>
      <h2>Compute per plan (separate, synchronized)</h2>
      <div class="bars">
{bars_html}
      </div>
      <p><small>Log scale. JAX timings are warmed and synchronized via block_until_ready() on {e(str(E.get('device')))} ({e(str(E.get('device_platform')))}). Clarabel single solve is reported separately (one untimed DPP setup solve per fold).</small></p>
    </section>
  </div>

  <section>
    <h2>Paired velocity sweep</h2>
    <div class="tw"><table>
      <thead><tr><th>Scale</th><th>v_lim (m/s)</th><th>NN gap median %</th><th>NN gap p95 %</th><th>NN mean miss (m)</th><th>Ref (KKT) mean miss (m)</th><th>E-guidance gap median %</th></tr></thead>
      <tbody>
{sweep_rows_html}
      </tbody>
    </table></div>
    <p><small>Same fixed positions, goals, and normalized velocities (stream {e(str(SW.get('stream_id')))}, n={e(str(SW.get('n')))}) scaled across initial velocity multipliers.</small></p>
  </section>

  <p class="foot">{e(foot)}</p>
</main>
</body>
</html>
"""


def export(results_path=DEFAULT_IN, out_path=DEFAULT_OUT) -> Path:
    results_path, out_path = Path(results_path), Path(out_path)
    if not results_path.exists():
        raise SystemExit(f"No benchmark results at {results_path}. Run: python -m otis --benchmark")
    r = json.loads(results_path.read_text(encoding="utf-8"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render(r), encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return out_path


if __name__ == "__main__":
    export(*(sys.argv[1:3]))
