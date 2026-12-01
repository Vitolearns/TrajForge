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
        figsize=(13.6, 4.6),
        dpi=180,
        facecolor="#FFFFFF",
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.26},
    )

    # --- Left Panel: Latency & Speedup across Backends ---
    ax1.set_facecolor("#FFFFFF")
    order = [
        ("PyTorch_FP32", "PyTorch FP32", "#94A3B8"),
        ("TRT_INT8_pure", "TRT INT8 Pure", "#EF4444"),
        ("TRT_FP32", "TRT FP32", "#0EA5E9"),
        ("TRT_INT8_mixed", "TRT INT8 Mixed", "#8B5CF6"),
        ("TRT_FP16", "TRT FP16", "#16A34A"),
    ]
    labels = [x[1] for x in order]
    means = [prec[x[0]]["mean_ms"] for x in order]
    speedups = [prec[x[0]]["speedup_vs_pt_fp32"] for x in order]
    ades = [prec[x[0]]["mean_ade_2s_m"] for x in order]
    colors = [x[2] for x in order]

    y = np.arange(len(order))
    bars = ax1.barh(y, means, height=0.55, color=colors, alpha=0.92, zorder=3)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, color="#0F172A", fontsize=9.8, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(10, 820)
    ax1.set_xlabel("Mean Latency (ms, log scale — lower is better)", color="#334155", fontsize=9.8)
    ax1.set_title("Latency & ADE on 70 Real NAVSIM v2 Scenes (RTX 5090)", color="#0F172A", fontsize=11, fontweight="bold", pad=12)
    ax1.grid(True, axis="x", which="major", color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax1.tick_params(colors="#475569", labelsize=9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.spines["left"].set_color("#CBD5E1")
    ax1.spines["bottom"].set_color("#CBD5E1")

    for bar, ms, sp, ade in zip(bars, means, speedups, ades):
        tag = f" {ms:.1f} ms ({sp:.1f}×) · ADE {ade:.3f}m"
        ax1.text(
            ms * 1.08,
            bar.get_y() + bar.get_height() / 2.0,
            tag,
            va="center",
            ha="left",
            color="#1E293B",
            fontsize=8.8,
            fontweight="bold",
        )

    # --- Right Panel: SafetyGuard Ablation (ADE vs Collision & Fallback) ---
    ax2.set_facecolor("#FFFFFF")
    policies = [
        ("raw_argmax", "Raw\nArgmax"),
        ("safety_guard_kin_risk", "Kin +\nRisk"),
        ("safety_guard_static_3d", "Static\n3D Box"),
        ("safety_guard_dynamic_cv_4s", "Dyn CV\n(4s Hard)"),
        ("safety_guard_dynamic_cv_rh", "Receding\nDyn CV"),
    ]
    p_labels = [p[1] for p in policies]
    p_ade = [abl[p[0]]["mean_ade_2s_m"] for p in policies]
    p_fb = [abl[p[0]]["fallback_rate"] * 100.0 for p in policies]
    p_coll = [abl[p[0]]["dyn_gt_collision_rate_2s"] * 100.0 for p in policies]

    x = np.arange(len(policies))
    bar_colors = ["#94A3B8", "#0EA5E9", "#F97316", "#EAB308", "#16A34A"]
    b_ade = ax2.bar(x, p_ade, width=0.52, color=bar_colors, alpha=0.92, zorder=3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, color="#0F172A", fontsize=9.2, fontweight="bold")
    ax2.set_ylim(0.0, 1.26)
    ax2.set_ylabel("Human GT ADE@2s (m — lower is better)", color="#334155", fontsize=9.8)
    ax2.set_title("SafetyGuard Ablation (TRT FP16, 70 Scenes)", color="#0F172A", fontsize=11, fontweight="bold", pad=12)
    ax2.grid(True, axis="y", color="#E2E8F0", linestyle="--", linewidth=0.8, zorder=0)
    ax2.tick_params(colors="#475569", labelsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#CBD5E1")
    ax2.spines["bottom"].set_color("#CBD5E1")

    # Reference dashed line for PyTorch FP32 unguarded ADE (0.636 m)
    ax2.axhline(0.636, color="#64748B", linestyle=":", linewidth=1.3, zorder=2, label="PyTorch FP32 (0.636 m)")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.6, facecolor="#FFFFFF", edgecolor="#E2E8F0", labelcolor="#334155")

    for bar, ade, coll, fb in zip(b_ade, p_ade, p_coll, p_fb):
        cx = bar.get_x() + bar.get_width() / 2.0
        ax2.text(cx, ade + 0.025, f"{ade:.3f}m", ha="center", va="bottom", color="#0F172A", fontsize=9.0, fontweight="bold")
        ax2.text(
            cx,
            0.05,
            f"Coll {coll:.1f}%\nFB {fb:.1f}%",
            ha="center",
            va="bottom",
            color="#FFFFFF",
            fontsize=8.0,
            fontweight="bold",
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
