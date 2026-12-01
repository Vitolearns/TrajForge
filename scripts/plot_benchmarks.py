from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def build_benchmark_figure(real_eval_json: Path, out_path: Path) -> None:
    data = json.loads(real_eval_json.read_text(encoding="utf-8"))
    prec = data["multi_precision_real_eval"]
    abl = data["safety_guard_real_ablation"]

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(14.6, 5.2),
        dpi=180,
        facecolor="#0B1120",
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.28},
    )

    # --- Left Panel: Latency & Speedup across Backends ---
    ax1.set_facecolor("#111827")
    order = [
        ("PyTorch_FP32", "PyTorch\nFP32", "#64748B"),
        ("TRT_INT8_pure", "TRT INT8\nPure (PTQ)", "#EF4444"),
        ("TRT_FP32", "TRT\nFP32", "#38BDF8"),
        ("TRT_INT8_mixed", "TRT INT8\nMixed (89 MB)", "#C084FC"),
        ("TRT_FP16", "TRT FP16\n(Default)", "#22C55E"),
    ]
    labels = [x[1] for x in order]
    means = [prec[x[0]]["mean_ms"] for x in order]
    speedups = [prec[x[0]]["speedup_vs_pt_fp32"] for x in order]
    ades = [prec[x[0]]["mean_ade_2s_m"] for x in order]
    colors = [x[2] for x in order]

    y = np.arange(len(order))
    bars = ax1.barh(y, means, height=0.58, color=colors, edgecolor="#E2E8F0", linewidth=0.6, alpha=0.92, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color="#E2E8F0", fontsize=9.2, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(10, 620)
    ax1.set_xlabel("Mean Inference Latency (ms, log scale — lower is better)", color="#CBD5E1", fontsize=9.5)
    ax1.set_title("RTX 5090 Real-Scene Latency & Accuracy (70 Scenes)", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=10)
    ax1.grid(True, axis="x", which="major", color="#1E293B", linestyle="--", linewidth=0.8, zorder=0)
    ax1.tick_params(colors="#94A3B8", labelsize=8.8)
    for sp in ax1.spines.values():
        sp.set_edgecolor("#334155")

    for bar, ms, sp, ade in zip(bars, means, speedups, ades):
        tag = f" {ms:.1f} ms ({sp:.1f}×) | ADE {ade:.3f}m"
        ax1.text(
            ms * 1.07,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            color="#F8FAFC",
            fontsize=8.6,
            fontweight="bold",
        )

    # --- Right Panel: SafetyGuard Ablation (ADE vs Collision & Fallback) ---
    ax2.set_facecolor("#111827")
    policies = [
        ("raw_argmax", "Raw\nArgmax"),
        ("safety_guard_kin_risk", "Kin +\nRisk"),
        ("safety_guard_static_3d", "Static\n3D Box"),
        ("safety_guard_dynamic_cv_4s", "Dyn CV\n(4s Hard)"),
        ("safety_guard_dynamic_cv_rh", "Receding\nDyn CV ★"),
    ]
    p_labels = [p[1] for p in policies]
    p_ade = [abl[p[0]]["mean_ade_2s_m"] for p in policies]
    p_fb = [abl[p[0]]["fallback_rate"] * 100.0 for p in policies]
    p_coll = [abl[p[0]]["dyn_gt_collision_rate_2s"] * 100.0 for p in policies]

    x = np.arange(len(policies))
    bar_colors = ["#64748B", "#38BDF8", "#F97316", "#FACC15", "#22C55E"]
    b_ade = ax2.bar(x, p_ade, width=0.52, color=bar_colors, edgecolor="#E2E8F0", linewidth=0.6, alpha=0.92, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, color="#E2E8F0", fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0.0, 1.28)
    ax2.set_ylabel("Human GT ADE@2s (m — lower is better)", color="#CBD5E1", fontsize=9.5)
    ax2.set_title("SafetyGuard Real-Road Ablation (TRT FP16, 70 Scenes)", color="#F8FAFC", fontsize=11.5, fontweight="bold", pad=10)
    ax2.grid(True, axis="y", color="#1E293B", linestyle="--", linewidth=0.8, zorder=0)
    ax2.tick_params(colors="#94A3B8", labelsize=8.8)
    for sp in ax2.spines.values():
        sp.set_edgecolor("#334155")

    # Reference dashed line for PyTorch FP32 unguarded ADE (0.636 m)
    ax2.axhline(0.636, color="#94A3B8", linestyle=":", linewidth=1.3, zorder=2, label="PyTorch FP32 Baseline (0.636 m)")
    ax2.legend(loc="upper left", fontsize=8.3, facecolor="#0B1120", edgecolor="#334155", labelcolor="#CBD5E1")

    for bar, ade, coll, fb in zip(b_ade, p_ade, p_coll, p_fb):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax2.text(cx, ade + 0.025, f"{ade:.3f}m", ha="center", va="bottom", color="#F8FAFC", fontsize=8.8, fontweight="bold")
        status_col = "#86EFAC" if (coll == 0.0 and fb == 0.0) else ("#FCA5A5" if fb > 0 else "#FDE047")
        badge = f"Coll {coll:.1f}%\nFB {fb:.1f}%"
        ax2.text(
            cx,
            ade * 0.45,
            badge,
            ha="center",
            va="center",
            color=status_col,
            fontsize=7.9,
            fontweight="bold",
            bbox=dict(facecolor="#0B1120", edgecolor=status_col, alpha=0.82, boxstyle="round,pad=0.25", linewidth=0.8),
            zorder=5,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.22, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    build_benchmark_figure(
        real_eval_json=Path("results/navsim_real_eval.json"),
        out_path=Path("assets/benchmark_overview.png"),
    )
    print("Generated assets/benchmark_overview.png")
