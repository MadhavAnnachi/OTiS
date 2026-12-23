"""Generate a polished summary PNG figure from ``benchmark_results.json``.

    python otis/plot_benchmark.py <benchmark_results.json> [out.png]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


_COLORS = {
    "neural": "#1d5fa7",
    "convex": "#2e8b57",
    "optimal": "#3f4a56",
    "e_guidance": "#c85a32",
    "band": "#8cb8e8",
    "muted": "#5c6773",
    "grid": "#e3e7ec",
    "text": "#1f262e",
}


def _should_use_log(values) -> bool:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2 or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        return False
    return bool(arr.max() / arr.min() >= 25.0)


def render_figure(r: dict, out_path: Path, dpi: int = 200) -> Path:
    M = r["methods"]
    CV = r["cross_validation"]
    G = CV["generalization"]
    P = r["problem"]
    S = r["seeds"]
    E = r["environment"]
    T = r["timing"]
    C = r["checkpoint"]
    GIT = r["git"]
    SW = r["velocity_sweep"]
    model = r.get("model", {})

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#c7cfd8",
        "axes.linewidth": 0.8,
        "text.color": _COLORS["text"],
        "axes.labelcolor": _COLORS["text"],
        "xtick.color": _COLORS["muted"],
        "ytick.color": _COLORS["muted"],
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), facecolor="#fbfcfd")
    fig.subplots_adjust(left=0.08, right=0.96, top=0.84, bottom=0.14, wspace=0.28, hspace=0.38)

    # Header
    rev = GIT.get("short_revision") or "unknown"
    if GIT.get("dirty") is True:
        rev += " (dirty)"
    elif GIT.get("dirty") is False:
        rev += " (clean)"

    fig.text(
        0.08, 0.945,
        "OTiS Rocket Benchmark Summary",
        fontsize=18, fontweight="bold", ha="left", va="top",
    )
    subtitle = (
        f"Model: {model.get('size')} ({model.get('n_params', 0):,} params, step {model.get('step')}/{model.get('steps_completed')})  ·  "
        f"{G['folds']}×{G['problems_per_fold']} held-out missions  ·  exact ZOH transition  ·  "
        f"λ={P['lambda_fuel']:g}  ·  train seed {S['train_seed']} / eval seed {S['eval_seed']}  ·  "
        f"{E['device']} ({E['device_platform']})"
    )
    fig.text(0.08, 0.903, subtitle, fontsize=9.5, color=_COLORS["muted"], ha="left", va="top")

    # Panel A: Head-to-head mean objective J (with miss annotated)
    ax = axes[0, 0]
    order = ["optimal", "convex", "neural", "e_guidance"]
    labels = ["Exact KKT", "Clarabel QP", "OTiS neural", "E-guidance"]
    vals = [M[k]["loss"]["mean"] for k in order]
    misses = [M[k]["miss"]["mean"] for k in order]
    colors = [_COLORS[k] for k in order]
    y = np.arange(len(order))
    bars = ax.barh(y, vals, color=colors, height=0.58, edgecolor="none", zorder=3)
    ax.set_yticks(y, labels, fontsize=9.5)
    ax.set_xlabel("Mean objective J  (lower is better)", fontsize=9.5)
    ax.set_title("A. Held-out objective & terminal miss", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="x", color=_COLORS["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    xmax = max(vals) if vals else 1.0
    ax.set_xlim(0, xmax * 1.48)
    for bar, v, miss in zip(bars, vals, misses):
        ax.text(
            v + xmax * 0.025,
            bar.get_y() + bar.get_height() / 2.0,
            f"J={v:.4f}  (miss {miss:.3f} m)",
            va="center", ha="left", fontsize=8.3, color=_COLORS["text"],
        )

    # Panel B: Per-fold mean per-mission optimality gap (%)
    ax = axes[0, 1]
    fold_gaps = G["gap_pct_mean_per_fold"]
    fx = np.arange(len(fold_gaps))
    ax.bar(fx, fold_gaps, color=_COLORS["neural"], width=0.56, zorder=3, label="Fold mean gap")
    mean_gap = G["gap_pct_mean"]
    ci_lo, ci_hi = G["gap_pct_bootstrap_95ci"]
    ax.axhspan(ci_lo, ci_hi, color=_COLORS["band"], alpha=0.35, zorder=1, label="Bootstrap 95% CI")
    ax.axhline(mean_gap, color=_COLORS["optimal"], linestyle="--", linewidth=1.2, zorder=4, label=f"Mean {mean_gap:.2f}%")
    ax.set_xticks(fx, [f"F{i}" for i in range(len(fold_gaps))], fontsize=9)
    ax.set_ylabel("Mean per-mission gap (%)", fontsize=9.5)
    ax.set_title("B. In-distribution optimality gap by fold", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.grid(axis="y", color=_COLORS["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    top_b = max(max(fold_gaps, default=0.0), ci_hi, mean_gap, 1e-6)
    ax.set_ylim(0, top_b * 1.32)
    ax.legend(frameon=False, fontsize=8.2, loc="upper right")
    ax.text(
        0.02, 0.94,
        f"median {G['gap_pct_median']:.2f}%  ·  p95 {G['gap_pct_p95']:.2f}%",
        transform=ax.transAxes, fontsize=8.4, color=_COLORS["muted"], va="top",
    )

    # Panel C: Paired velocity sweep — neural median & p95 gap (%)
    ax = axes[1, 0]
    rows = SW["rows"]
    mults = np.array([row["multiplier"] for row in rows], dtype=np.float64)
    gap_med = np.array([row["neural_gap_pct_median"] for row in rows], dtype=np.float64)
    gap_p95 = np.array([row["neural_gap_pct_p95"] for row in rows], dtype=np.float64)
    ax.plot(mults, gap_med, marker="o", linewidth=2.0, color=_COLORS["neural"], label="Median gap (%)", zorder=4)
    ax.plot(mults, gap_p95, marker="s", linewidth=1.6, linestyle="--", color=_COLORS["e_guidance"], label="p95 gap (%)", zorder=4)
    ax.fill_between(mults, gap_med, gap_p95, color=_COLORS["band"], alpha=0.25, zorder=2)
    ax.set_xticks(mults, [f"{m:g}×" for m in mults], fontsize=9.2)
    ax.set_xlabel("Initial velocity range multiplier (paired missions)", fontsize=9.5)
    ax.set_ylabel("Neural optimality gap (%)", fontsize=9.5)
    ax.set_title("C. Paired velocity sweep: optimality gap", fontsize=11, fontweight="bold", loc="left", pad=8)
    if _should_use_log(np.concatenate([gap_med, gap_p95])):
        ax.set_yscale("log")
        ymin = float(min(gap_med.min(), gap_p95.min()))
        ymax = float(max(gap_med.max(), gap_p95.max()))
        ax.set_ylim(ymin * 0.65, ymax * 3.0)
    else:
        ax.set_ylim(0, max(float(gap_p95.max()), 1e-6) * 1.35)
    ax.grid(True, which="major", color=_COLORS["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)

    # Panel D: Paired velocity sweep — neural vs exact KKT reference miss (m)
    ax = axes[1, 1]
    nn_miss = np.array([row["neural_mean_miss"] for row in rows], dtype=np.float64)
    ref_miss = np.array([row["reference_mean_miss"] for row in rows], dtype=np.float64)
    ax.plot(mults, nn_miss, marker="o", linewidth=2.0, color=_COLORS["neural"], label="OTiS neural mean miss", zorder=4)
    ax.plot(mults, ref_miss, marker="^", linewidth=1.8, linestyle="--", color=_COLORS["optimal"], label="Exact KKT ref mean miss", zorder=4)
    ax.set_xticks(mults, [f"{m:g}×" for m in mults], fontsize=9.2)
    ax.set_xlabel("Initial velocity range multiplier (paired missions)", fontsize=9.5)
    ax.set_ylabel("Mean terminal miss (m)", fontsize=9.5)
    ax.set_title("D. Paired velocity sweep: terminal miss", fontsize=11, fontweight="bold", loc="left", pad=8)
    ax.set_ylim(0, max(float(nn_miss.max()), float(ref_miss.max()), 1e-6) * 1.25)
    ax.grid(True, color=_COLORS["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # Footer: separate synchronized timings + crosscheck + provenance
    single = T["jax_single_plan"]
    batch = T["jax_batch"]
    clar = T["clarabel_single_solve"]
    det = CV["solvers"]["deterministic"]
    foot1 = (
        f"Timing (warmed, synchronized):  "
        f"JAX single-plan median {single['median_ms']:.3f} ms ({single['device_platform']})  ·  "
        f"JAX batch {batch['plans_per_sec']:,.0f} plans/s (batch {batch['batch_size']}, {batch['device_platform']})  ·  "
        f"Clarabel single solve {clar['median_ms']:.3f} ms median (CPU, n={clar['cases']}, 1 untimed DPP setup/fold)"
    )
    foot2 = (
        f"Solver crosscheck (active + interior, λ={CV['solvers']['lambda_fuel']:g}): "
        f"Clarabel max ΔJ {det['clarabel']['max_abs_loss_diff_vs_exact']:.1e}, "
        f"OSQP max ΔJ {det['osqp']['max_abs_loss_diff_vs_exact']:.1e}  ·  "
        f"ckpt SHA256 {C['sha256'][:12]}  ·  git {rev}"
    )
    fig.text(0.08, 0.055, foot1, fontsize=8.3, color=_COLORS["text"], ha="left", va="bottom")
    fig.text(0.08, 0.025, foot2, fontsize=8.0, color=_COLORS["muted"], ha="left", va="bottom")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_benchmark(results_path, out_path=None, dpi: int = 200) -> Path:
    results_path = Path(results_path)
    if not results_path.exists():
        raise SystemExit(f"No benchmark results at {results_path}")
    data = json.loads(results_path.read_text(encoding="utf-8"))
    dest = Path(out_path) if out_path is not None else results_path.with_name("benchmark_summary.png")
    render_figure(data, dest, dpi=dpi)
    print(f"Wrote {dest}", flush=True)
    return dest


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python otis/plot_benchmark.py <benchmark_results.json> [out.png]")
    plot_benchmark(sys.argv[1], sys.argv[2] if len(sys.argv) >= 3 else None)
