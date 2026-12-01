from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from trajforge.config import SafetyConfig, TrajForgeConfig
from trajforge.data.navsim_loader import (
    NavsimSceneSample,
    check_trajectory_box_collision,
    check_trajectory_cv_box_collision,
    check_trajectory_dynamic_box_collision,
    extract_dynamic_obstacles,
    load_navsim_warmup_dataset,
    sample_obstacle_clearance_points,
)
from trajforge.deploy.int8_calibrator import make_int8_calibrator
from trajforge.deploy.trt_runner import (
    TensorRTPlannerEngine,
    benchmark_cuda_callable,
    build_trt_engine,
)
from trajforge.models.checkpoint import load_upstream_sparsedrive_v2
from trajforge.models.decoder import TrajForgePlanner
from trajforge.safety.guard import SafetyGuard


def _compute_ade_fde(pred_traj: np.ndarray, gt_traj: np.ndarray) -> tuple[float, float]:
    t = min(pred_traj.shape[0], gt_traj.shape[0])
    dists = np.linalg.norm(pred_traj[:t, :2] - gt_traj[:t, :2], axis=-1)
    return float(np.mean(dists)), float(dists[-1])


def _draw_rotated_box(ax, cx: float, cy: float, length: float, width: float, yaw: float, color: str, alpha: float = 0.75, lw: float = 1.2):
    hl, hw = 0.5 * length, 0.5 * width
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = corners @ rot.T + np.array([cx, cy])
    # Plot with ego-forward (+X) pointing UP on BEV (plot y_plot = x_ego, x_plot = -y_ego)
    plot_pts = np.stack([-world[:, 1], world[:, 0]], axis=-1)
    poly = patches.Polygon(plot_pts, closed=True, facecolor=color, edgecolor="white", linewidth=lw, alpha=alpha, zorder=4)
    ax.add_patch(poly)


def render_scene_panel(
    sample: NavsimSceneSample,
    cands: np.ndarray,
    logits: np.ndarray,
    scores: np.ndarray,
    pt_traj: np.ndarray,
    fp16_traj: np.ndarray,
    int8_traj: np.ndarray,
    guard_verdict,
    out_path: Path,
    title_tag: str = "",
) -> None:
    fig = plt.figure(figsize=(15.5, 8.8), dpi=160, facecolor="#0f172a")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.45], width_ratios=[1.35, 1.0], hspace=0.22, wspace=0.14)

    # Top row: stitched 3-camera real view (CAM_L0 | CAM_F0 | CAM_R0)
    ax_cam = fig.add_subplot(gs[0, :])
    if sample.vis_rgb_views is not None and len(sample.vis_rgb_views) == 3:
        stitched = np.concatenate(sample.vis_rgb_views, axis=1)
        ax_cam.imshow(stitched)
        w = sample.vis_rgb_views[0].shape[1]
        for idx, lbl in enumerate(["CAM_L0 (Front-Left)", "CAM_F0 (Front)", "CAM_R0 (Front-Right)"]):
            ax_cam.text(
                idx * w + 12,
                22,
                lbl,
                color="#f8fafc",
                fontsize=10,
                fontweight="bold",
                bbox=dict(facecolor="#0f172a", alpha=0.72, edgecolor="none", pad=3),
            )
            if idx > 0:
                ax_cam.axvline(idx * w, color="#38bdf8", linewidth=1.2, alpha=0.7)
    ax_cam.set_xticks([])
    ax_cam.set_yticks([])
    for sp in ax_cam.spines.values():
        sp.set_edgecolor("#334155")
    ax_cam.set_title(
        f"TrajForge Real-World Replay  |  {sample.map_location}  |  Scene {sample.scene_id[:10]}  |  "
        f"Ego Speed: {sample.ego_speed:.1f} m/s  {title_tag}",
        color="#f8fafc",
        fontsize=12.5,
        fontweight="bold",
        pad=8,
    )

    # Bottom-left: BEV view (forward = +Y axis, left = -X axis -> plot (-y_ego, x_ego))
    ax_bev = fig.add_subplot(gs[1, 0], facecolor="#111827")
    ax_bev.set_xlim(-22, 22)
    ax_bev.set_ylim(-8, 48)
    ax_bev.set_aspect("equal", adjustable="box")
    ax_bev.grid(True, color="#1f2937", linestyle="--", linewidth=0.7, zorder=0)
    ax_bev.set_xlabel("Lateral Y (m, left positive -> plotted left)", color="#cbd5e1", fontsize=9.5)
    ax_bev.set_ylabel("Longitudinal X (m, ego forward)", color="#cbd5e1", fontsize=9.5)
    ax_bev.tick_params(colors="#94a3b8", labelsize=8.5)
    for sp in ax_bev.spines.values():
        sp.set_edgecolor("#334155")

    # Draw 200 fine candidate trajectories colored by learned EPDMS score
    norm_s = (scores - scores.min()) / max(float(scores.max() - scores.min()), 1e-6)
    order = np.argsort(norm_s)
    cmap = plt.cm.viridis
    for idx in order:
        tr = cands[idx]
        xs = np.concatenate([[0.0], tr[:, 0]])
        ys = np.concatenate([[0.0], tr[:, 1]])
        ax_bev.plot(-ys, xs, color=cmap(norm_s[idx]), alpha=0.14 + 0.35 * norm_s[idx], linewidth=0.9, zorder=2)

    # Draw real 3D GT obstacle boxes + constant-velocity motion arrows for moving agents
    for idx, box in enumerate(sample.gt_boxes):
        cx, cy, _, bl, bw, _, byaw = [float(v) for v in box[:7]]
        if cx < -10 or cx > 50 or abs(cy) > 24:
            continue
        name = sample.gt_names[idx] if idx < len(sample.gt_names) else "vehicle"
        col = "#f97316" if name == "vehicle" else ("#ec4899" if name == "pedestrian" else "#a855f7")
        _draw_rotated_box(ax_bev, cx, cy, bl, bw, byaw, color=col, alpha=0.72)
        if sample.gt_velocities is not None and idx < len(sample.gt_velocities):
            vx, vy = float(sample.gt_velocities[idx, 0]), float(sample.gt_velocities[idx, 1])
            if np.hypot(vx, vy) >= 0.8:
                # Plot 1.0 s constant-velocity forecast vector in BEV plot coords (-y_ego, x_ego)
                ax_bev.annotate(
                    "",
                    xy=(-(cy + vy), cx + vx),
                    xytext=(-cy, cx),
                    arrowprops=dict(arrowstyle="->", color="#fde047", lw=1.3, alpha=0.85),
                    zorder=6,
                )

    # Draw ego vehicle footprint
    _draw_rotated_box(ax_bev, 0.0, 0.0, 4.6, 1.9, 0.0, color="#38bdf8", alpha=0.95, lw=1.6)

    # Plot trajectories
    def _plot_traj(tr, label, color, ls="-", lw=2.6, marker="o", ms=3.5, z=8):
        xs = np.concatenate([[0.0], tr[:, 0]])
        ys = np.concatenate([[0.0], tr[:, 1]])
        ax_bev.plot(-ys, xs, linestyle=ls, color=color, linewidth=lw, marker=marker, markersize=ms, label=label, zorder=z)

    if sample.gt_future_traj is not None:
        _plot_traj(sample.gt_future_traj, "Human Expert GT (2.0s)", "#ffffff", ls="--", lw=2.2, marker="s", ms=3.8, z=9)
    _plot_traj(pt_traj, "PyTorch FP32 (Raw)", "#60a5fa", ls="-", lw=2.8, marker="o", ms=3.0, z=7)
    _plot_traj(fp16_traj, "TensorRT FP16 (19.9ms)", "#facc15", ls=":", lw=2.5, marker="^", ms=3.5, z=8)
    _plot_traj(int8_traj, "TensorRT INT8-Mixed", "#c084fc", ls="-.", lw=2.0, marker="d", ms=3.0, z=8)
    guard_lbl = "SafetyGuard (Fallback Brake)" if guard_verdict.fallback_triggered else (
        "SafetyGuard Dyn-CV (Override)" if guard_verdict.raw_top1_overridden else "SafetyGuard Dyn-CV (Verified)"
    )
    _plot_traj(guard_verdict.trajectory, guard_lbl, "#22c55e", ls="-", lw=3.0, marker="o", ms=4.0, z=10)

    leg = ax_bev.legend(loc="upper right", fontsize=8.0, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    leg.set_zorder(12)
    ax_bev.set_title("BEV 200-Candidate Heatmap + 3D Obstacles + Multi-Precision Trajectories", color="#e2e8f0", fontsize=10.5, pad=6)

    # Bottom-right: EPDMS sub-score breakdown + SafetyGuard telemetry
    ax_bar = fig.add_subplot(gs[1, 1], facecolor="#111827")
    metric_labels = [
        "No Collision",
        "Drivable Area",
        "Direction",
        "Traffic Light",
        "TTC Bound",
        "Ego Progress",
        "Lane Keeping",
        "Comfort",
    ]
    raw_idx = int(np.argmax(scores))
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    raw_p = probs[:, raw_idx]
    sel_idx = guard_verdict.selected_index if guard_verdict.selected_index >= 0 else raw_idx
    sel_p = probs[:, sel_idx]

    y_pos = np.arange(len(metric_labels))
    h = 0.36
    ax_bar.barh(y_pos + h / 2, raw_p, height=h, color="#60a5fa", alpha=0.85, label="Raw Top-1")
    ax_bar.barh(y_pos - h / 2, sel_p, height=h, color="#22c55e", alpha=0.90, label="SafetyGuard Selected")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(metric_labels, color="#e2e8f0", fontsize=9.0)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0.0, 1.12)
    ax_bar.set_xlabel("Predicted Compliance / Quality Probability", color="#cbd5e1", fontsize=9.5)
    ax_bar.tick_params(colors="#94a3b8", labelsize=8.5)
    ax_bar.grid(True, axis="x", color="#1f2937", linestyle="--", linewidth=0.7)
    for sp in ax_bar.spines.values():
        sp.set_edgecolor("#334155")
    ax_bar.legend(loc="lower right", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    ade_fp16, fde_fp16 = _compute_ade_fde(fp16_traj, sample.gt_future_traj) if sample.gt_future_traj is not None else (0.0, 0.0)
    ade_guard, fde_guard = _compute_ade_fde(guard_verdict.trajectory, sample.gt_future_traj) if sample.gt_future_traj is not None else (0.0, 0.0)
    l2_fp16 = float(np.linalg.norm(pt_traj[:, :2] - fp16_traj[:, :2], axis=-1).mean())
    l2_int8 = float(np.linalg.norm(pt_traj[:, :2] - int8_traj[:, :2], axis=-1).mean())

    info_lines = [
        f"Real-Scene Telemetry ({sample.scene_id[:8]})",
        f"• 3D Obstacles: {len(sample.gt_boxes)}  |  Valid Cands: {guard_verdict.num_valid}/{guard_verdict.num_candidates}",
        f"• Rejected (Risk / Kin / Obs): {guard_verdict.rejected_by_risk} / {guard_verdict.rejected_by_kinematics} / {guard_verdict.rejected_by_obstacle}",
        f"• TRT FP16 Drift vs PT: {l2_fp16 * 1000:.1f} mm  |  INT8-Mixed Drift: {l2_int8 * 1000:.1f} mm",
        f"• 2.0s Human GT ADE -> FP16: {ade_fp16:.2f} m | SafetyGuard: {ade_guard:.2f} m",
    ]
    info_text = "\n".join(info_lines)
    ax_bar.text(
        0.02,
        -0.25,
        info_text,
        transform=ax_bar.transAxes,
        color="#cbd5e1",
        fontsize=8.6,
        family="monospace",
        va="top",
        bbox=dict(facecolor="#1e293b", edgecolor="#334155", boxstyle="round,pad=0.45"),
    )
    ax_bar.set_title("8-Head EPDMS Sub-Metrics & SafetyGuard Diagnostics", color="#e2e8f0", fontsize=10.5, pad=6)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real NAVSIM v2 multi-precision INT8/FP16 & SafetyGuard evaluation.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.home() / "e2e_assets" / "datasets" / "navsim_warmup",
    )
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path.home() / "e2e_assets" / "checkpoints" / "sparsedrive_v2",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path.home() / "e2e_assets" / "engines",
    )
    parser.add_argument("--calib-scenes", type=int, default=32)
    parser.add_argument("--bench-iters", type=int, default=150)
    parser.add_argument("--out-json", type=Path, default=Path("results/navsim_real_eval.json"))
    parser.add_argument("--vis-dir", type=Path, default=Path("assets"))
    parser.add_argument("--rebuild-int8", action="store_true", help="Force rebuilding cached INT8 TensorRT engines.")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"=== TrajForge M3 Real NAVSIM Evaluation on {gpu_name} ===")

    cfg = TrajForgeConfig(
        use_timm_backbone=True,
        path_anchor_path=str(args.asset_dir / "path_1024.npy"),
        velocity_anchor_path=str(args.asset_dir / "velocity_256.npy"),
        trajectory_anchor_path=str(args.asset_dir / "trajectory_1024_256.npz"),
    )

    print("Loading real NAVSIM v2 warmup scenes (frame_index=0 for 2.0s human GT trajectory)...")
    all_samples = load_navsim_warmup_dataset(
        args.dataset_root, config=cfg, frame_index=0, keep_vis_images=True
    )
    print(f"Loaded {len(all_samples)} real scenes.")
    calib_samples = all_samples[: args.calib_scenes]
    eval_samples = all_samples[args.calib_scenes :]
    print(f"Split -> Calibration: {len(calib_samples)} scenes | Evaluation: {len(eval_samples)} independent scenes")

    # Build & load PyTorch golden reference planner
    planner = TrajForgePlanner(cfg).eval()
    missing, unexpected = load_upstream_sparsedrive_v2(
        planner, args.asset_dir / "sparsedrive_navsimv2_90p3.ckpt", strict=True, map_location="cpu"
    )
    assert len(missing) == 0 and len(unexpected) == 0
    planner_gpu = planner.cuda()

    onnx_path = args.build_dir / "trajforge_planner_b1.onnx"
    assert onnx_path.exists(), f"Missing ONNX model at {onnx_path}; run benchmark_runtime.py first."

    # Build INT8 pure & INT8 mixed-precision engines calibrated on REAL camera scenes (calib split)
    calib_inputs = [s.inputs_tuple for s in calib_samples]
    calib_cache = args.build_dir / "trajforge_navsim_entropy_32.calib"

    engines_spec = [
        ("TRT_FP32", args.build_dir / "trajforge_planner_b1_fp32.engine", False, False, False),
        ("TRT_FP16", args.build_dir / "trajforge_planner_b1_fp16_pure.engine", True, False, False),
        ("TRT_INT8_pure", args.build_dir / "trajforge_planner_b1_int8_pure.engine", True, True, False),
        ("TRT_INT8_mixed", args.build_dir / "trajforge_planner_b1_int8_mixed.engine", True, True, True),
    ]

    runners: dict[str, TensorRTPlannerEngine] = {}
    engine_sizes_mb: dict[str, float] = {}
    for name, eng_path, use_fp16, use_int8, keep_dec_fp16 in engines_spec:
        if (use_int8 and args.rebuild_int8) or not eng_path.exists():
            print(f"Building {name} -> {eng_path} ...")
            calibrator = (
                make_int8_calibrator(calib_inputs, cache_file=calib_cache, algorithm="entropy", device="cuda:0")
                if use_int8
                else None
            )
            build_trt_engine(
                onnx_path,
                eng_path,
                fp16=use_fp16,
                int8=use_int8,
                calibrator=calibrator,
                int8_keep_decoder_fp16=keep_dec_fp16,
                workspace_mb=4096,
            )
        runners[name] = TensorRTPlannerEngine(eng_path, device="cuda:0")
        engine_sizes_mb[name] = round(eng_path.stat().st_size / (1024**2), 2)

    # Benchmark GPU latency on real scene #0 from eval split
    real_inp_gpu = tuple(t.cuda() for t in eval_samples[0].inputs_tuple)
    latencies: dict[str, dict] = {}
    latencies["PyTorch_FP32"] = asdict(
        benchmark_cuda_callable(
            lambda: planner_gpu(*real_inp_gpu),
            backend="PyTorch",
            precision="FP32",
            benchmark_iters=args.bench_iters,
        )
    )
    for name, runner in runners.items():
        latencies[name] = asdict(
            benchmark_cuda_callable(
                lambda r=runner: r.infer(*real_inp_gpu),
                backend="TensorRT",
                precision=name,
                benchmark_iters=args.bench_iters,
                stream=runner.stream,
            )
        )
        print(
            f"Latency {name:15s}: mean={latencies[name]['mean_ms']:.2f} ms "
            f"({latencies[name]['throughput_hz']:.1f} Hz), p95={latencies[name]['p95_ms']:.2f} ms, "
            f"size={engine_sizes_mb[name]:.1f} MB"
        )

    # Evaluate all 5 backends on the 70 independent real scenes
    backend_names = ["PyTorch_FP32", "TRT_FP32", "TRT_FP16", "TRT_INT8_pure", "TRT_INT8_mixed"]
    per_backend_records: dict[str, list[dict]] = {b: [] for b in backend_names}
    cached_outputs: list[dict] = []

    for s_idx, sample in enumerate(eval_samples):
        inp_gpu = tuple(t.cuda() for t in sample.inputs_tuple)
        with torch.no_grad():
            pt_traj_t, pt_cands_t, pt_logits_t, pt_scores_t = planner_gpu(*inp_gpu)
        torch.cuda.synchronize()

        pt_traj = pt_traj_t[0].cpu().numpy()
        pt_cands = pt_cands_t[0].cpu().numpy()
        pt_logits = pt_logits_t[0].cpu().numpy()
        pt_scores = pt_scores_t[0].cpu().numpy()
        pt_top1 = int(np.argmax(pt_scores))

        scene_cache = {
            "sample": sample,
            "pt_traj": pt_traj,
            "pt_cands": pt_cands,
            "pt_logits": pt_logits,
            "pt_scores": pt_scores,
        }

        for b_name in backend_names:
            if b_name == "PyTorch_FP32":
                traj, cands, logits, scores = pt_traj, pt_cands, pt_logits, pt_scores
            else:
                r = runners[b_name]
                t_tr, t_c, t_l, t_s = r.infer(*inp_gpu)
                r.synchronize()
                traj = t_tr[0].float().cpu().numpy()
                cands = t_c[0].float().cpu().numpy()
                logits = t_l[0].float().cpu().numpy()
                scores = t_s[0].float().cpu().numpy()

            nan_cnt = int(np.isnan(traj).sum() + np.isnan(scores).sum())
            top1_idx = int(np.nanargmax(scores)) if nan_cnt < scores.size else -1
            l2_vs_pt = float(np.linalg.norm(traj[:, :2] - pt_traj[:, :2], axis=-1).mean()) if nan_cnt == 0 else float("nan")
            ade_2s, fde_2s = (
                _compute_ade_fde(traj, sample.gt_future_traj)
                if (sample.gt_future_traj is not None and nan_cnt == 0)
                else (float("nan"), float("nan"))
            )
            epdms_pred = float(scores[top1_idx]) if (top1_idx >= 0 and np.isfinite(scores[top1_idx])) else float("nan")
            coll_2s, clr_2s = check_trajectory_box_collision(traj, sample.gt_boxes, sample.gt_names, horizon_steps=4)
            coll_4s, clr_4s = check_trajectory_box_collision(traj, sample.gt_boxes, sample.gt_names, horizon_steps=8)

            per_backend_records[b_name].append(
                {
                    "scene_id": sample.scene_id,
                    "nan_count": nan_cnt,
                    "top1_match": bool(top1_idx == pt_top1),
                    "l2_drift_vs_pt_m": l2_vs_pt,
                    "ade_2s_m": ade_2s,
                    "fde_2s_m": fde_2s,
                    "epdms_pred": epdms_pred,
                    "coll_2s": coll_2s,
                    "clr_2s_m": clr_2s,
                    "coll_4s": coll_4s,
                    "clr_4s_m": clr_4s,
                }
            )
            if b_name == "TRT_FP16":
                scene_cache["fp16_traj"] = traj
                scene_cache["fp16_cands"] = cands
                scene_cache["fp16_logits"] = logits
                scene_cache["fp16_scores"] = scores
            elif b_name == "TRT_INT8_mixed":
                scene_cache["int8_mixed_traj"] = traj

        cached_outputs.append(scene_cache)

    # Aggregate multi-precision summary on 70 independent real scenes
    precision_summary = {}
    for b_name in backend_names:
        recs = per_backend_records[b_name]
        precision_summary[b_name] = {
            "num_scenes": len(recs),
            "engine_size_mb": engine_sizes_mb.get(b_name),
            "mean_ms": round(latencies[b_name]["mean_ms"], 3),
            "p95_ms": round(latencies[b_name]["p95_ms"], 3),
            "throughput_hz": round(latencies[b_name]["throughput_hz"], 2),
            "speedup_vs_pt_fp32": round(latencies["PyTorch_FP32"]["mean_ms"] / latencies[b_name]["mean_ms"], 2),
            "total_nan_count": int(sum(r["nan_count"] for r in recs)),
            "top1_match_rate": round(float(np.mean([r["top1_match"] for r in recs])), 4),
            "mean_l2_drift_vs_pt_m": round(float(np.nanmean([r["l2_drift_vs_pt_m"] for r in recs])), 4),
            "max_l2_drift_vs_pt_m": round(float(np.nanmax([r["l2_drift_vs_pt_m"] for r in recs])), 4),
            "mean_ade_2s_m": round(float(np.nanmean([r["ade_2s_m"] for r in recs])), 4),
            "mean_fde_2s_m": round(float(np.nanmean([r["fde_2s_m"] for r in recs])), 4),
            "mean_epdms_pred": round(float(np.nanmean([r["epdms_pred"] for r in recs])), 4),
            "box_collision_rate_2s": round(float(np.mean([r["coll_2s"] for r in recs])), 4),
            "box_collision_rate_4s": round(float(np.mean([r["coll_4s"] for r in recs])), 4),
        }
        s = precision_summary[b_name]
        print(
            f"[REAL-70] {b_name:14s} | {s['mean_ms']:6.2f} ms ({s['speedup_vs_pt_fp32']:5.2f}x) | "
            f"NaN={s['total_nan_count']} | Top1={s['top1_match_rate']*100:5.1f}% | "
            f"L2={s['mean_l2_drift_vs_pt_m']*1000:5.1f}mm | ADE@2s={s['mean_ade_2s_m']:.3f}m | "
            f"FDE@2s={s['mean_fde_2s_m']:.3f}m | Coll2s={s['box_collision_rate_2s']*100:.1f}%"
        )

    # SafetyGuard Ablation on the 70 real scenes using TensorRT FP16 outputs
    guard_cfg_rh = SafetyConfig(
        min_no_collision_prob=0.55,
        min_drivable_area_prob=0.60,
        max_lat_accel_mps2=3.5,
        max_jerk_mps3=6.0,
        kinematic_roughness_weight=0.15,
        dynamic_obstacle_clearance_m=0.15,
        dynamic_horizon_steps=4,
        dynamic_soft_horizon_steps=8,
        dynamic_soft_clearance_margin_m=0.50,
        dynamic_soft_penalty_weight=1.5,
        dynamic_substeps=2,
    )
    guard_cfg_4s = SafetyConfig(
        min_no_collision_prob=0.55,
        min_drivable_area_prob=0.60,
        max_lat_accel_mps2=3.5,
        max_jerk_mps3=6.0,
        kinematic_roughness_weight=0.15,
        dynamic_obstacle_clearance_m=0.15,
        dynamic_horizon_steps=8,
        dynamic_soft_penalty_weight=0.0,
        dynamic_substeps=2,
    )
    guard = SafetyGuard(guard_cfg_rh)
    guard_4s = SafetyGuard(guard_cfg_4s)

    ablation_modes = [
        "raw_argmax",
        "safety_guard_kin_risk",
        "safety_guard_static_3d",
        "safety_guard_dynamic_cv_4s",
        "safety_guard_dynamic_cv_rh",
    ]
    ablation_records: dict[str, list[dict]] = {m: [] for m in ablation_modes}
    guard_verdicts_dyn = []
    dyn_guard_times_ms: list[float] = []

    for item in cached_outputs:
        sample: NavsimSceneSample = item["sample"]
        cands = item["fp16_cands"]
        logits = item["fp16_logits"]
        raw_traj = item["fp16_traj"]
        obs_pts = sample_obstacle_clearance_points(sample.gt_boxes, sample.gt_names, max_range_m=45.0)
        dyn_obs = extract_dynamic_obstacles(sample.gt_boxes, sample.gt_velocities, sample.gt_names, max_range_m=55.0)

        v_kin = guard.select(cands, logits, ego_speed=sample.ego_speed, obstacle_points=None)
        v_static = guard.select(
            cands, logits, ego_speed=sample.ego_speed, obstacle_points=obs_pts, min_obstacle_clearance_m=1.4
        )
        v_dyn_4s = guard_4s.select(
            cands,
            logits,
            ego_speed=sample.ego_speed,
            dynamic_obstacles=dyn_obs,
        )
        t0 = time.perf_counter()
        v_dyn_rh = guard.select(
            cands,
            logits,
            ego_speed=sample.ego_speed,
            dynamic_obstacles=dyn_obs,
        )
        dyn_guard_times_ms.append((time.perf_counter() - t0) * 1000.0)
        guard_verdicts_dyn.append(v_dyn_rh)

        mode_trajs = {
            "raw_argmax": (raw_traj, False, False),
            "safety_guard_kin_risk": (v_kin.trajectory, v_kin.raw_top1_overridden, v_kin.fallback_triggered),
            "safety_guard_static_3d": (v_static.trajectory, v_static.raw_top1_overridden, v_static.fallback_triggered),
            "safety_guard_dynamic_cv_4s": (v_dyn_4s.trajectory, v_dyn_4s.raw_top1_overridden, v_dyn_4s.fallback_triggered),
            "safety_guard_dynamic_cv_rh": (v_dyn_rh.trajectory, v_dyn_rh.raw_top1_overridden, v_dyn_rh.fallback_triggered),
        }
        for mode_name, (tr, overridden, fallback) in mode_trajs.items():
            kin = guard.evaluate_kinematics(tr[None, ...], ego_speed=sample.ego_speed)
            kin_viol = bool(
                (kin["max_speed"][0] > guard_cfg_rh.max_speed_mps)
                or (kin["max_accel"][0] > guard_cfg_rh.max_accel_mps2)
                or (kin["min_accel"][0] < -guard_cfg_rh.max_decel_mps2)
                or (kin["max_lat_accel"][0] > guard_cfg_rh.max_lat_accel_mps2)
                or (kin["max_jerk"][0] > guard_cfg_rh.max_jerk_mps3)
            )
            ade_2s, fde_2s = _compute_ade_fde(tr, sample.gt_future_traj) if sample.gt_future_traj is not None else (0.0, 0.0)
            coll_2s, clr_2s = check_trajectory_box_collision(tr, sample.gt_boxes, sample.gt_names, horizon_steps=4)
            coll_4s, clr_4s = check_trajectory_box_collision(tr, sample.gt_boxes, sample.gt_names, horizon_steps=8)
            dyn_gt_coll_2s, dyn_gt_clr_2s = (
                check_trajectory_dynamic_box_collision(tr, sample.gt_future_boxes)
                if sample.gt_future_boxes is not None
                else (False, 99.0)
            )
            cv_coll_4s, cv_clr_4s = check_trajectory_cv_box_collision(
                tr, sample.gt_boxes, sample.gt_velocities, sample.gt_names, dt=guard_cfg_rh.dt, horizon_steps=8
            )
            ablation_records[mode_name].append(
                {
                    "scene_id": sample.scene_id,
                    "ade_2s_m": ade_2s,
                    "fde_2s_m": fde_2s,
                    "coll_2s": coll_2s,
                    "clr_2s_m": clr_2s,
                    "coll_4s": coll_4s,
                    "clr_4s_m": clr_4s,
                    "dyn_gt_coll_2s": dyn_gt_coll_2s,
                    "dyn_gt_clr_2s_m": dyn_gt_clr_2s,
                    "cv_coll_4s": cv_coll_4s,
                    "cv_clr_4s_m": cv_clr_4s,
                    "kin_violation": kin_viol,
                    "max_lat_accel": float(kin["max_lat_accel"][0]),
                    "max_jerk": float(kin["max_jerk"][0]),
                    "overridden": overridden,
                    "fallback": fallback,
                }
            )

    ablation_summary = {}
    for m_name in ablation_modes:
        recs = ablation_records[m_name]
        ablation_summary[m_name] = {
            "num_scenes": len(recs),
            "mean_ade_2s_m": round(float(np.mean([r["ade_2s_m"] for r in recs])), 4),
            "mean_fde_2s_m": round(float(np.mean([r["fde_2s_m"] for r in recs])), 4),
            "dyn_gt_collision_rate_2s": round(float(np.mean([r["dyn_gt_coll_2s"] for r in recs])), 4),
            "cv_collision_rate_4s": round(float(np.mean([r["cv_coll_4s"] for r in recs])), 4),
            "box_collision_rate_2s": round(float(np.mean([r["coll_2s"] for r in recs])), 4),
            "box_collision_rate_4s": round(float(np.mean([r["coll_4s"] for r in recs])), 4),
            "mean_min_dyn_clearance_2s_m": round(float(np.mean([min(r["dyn_gt_clr_2s_m"], 25.0) for r in recs])), 3),
            "kinematic_violation_rate": round(float(np.mean([r["kin_violation"] for r in recs])), 4),
            "mean_max_lat_accel_mps2": round(float(np.mean([r["max_lat_accel"] for r in recs])), 3),
            "mean_max_jerk_mps3": round(float(np.mean([r["max_jerk"] for r in recs])), 3),
            "override_rate": round(float(np.mean([r["overridden"] for r in recs])), 4),
            "fallback_rate": round(float(np.mean([r["fallback"] for r in recs])), 4),
        }
        if m_name == "safety_guard_dynamic_cv_rh":
            ablation_summary[m_name]["mean_guard_cpu_ms"] = round(float(np.mean(dyn_guard_times_ms)), 3)
        s = ablation_summary[m_name]
        print(
            f"[ABLATION] {m_name:26s} | ADE@2s={s['mean_ade_2s_m']:.3f}m | "
            f"DynGT2s={s['dyn_gt_collision_rate_2s']*100:.1f}% | CV4s={s['cv_collision_rate_4s']*100:.1f}% | "
            f"Stat2s={s['box_collision_rate_2s']*100:.1f}% | KinViol={s['kinematic_violation_rate']*100:.1f}% | "
            f"MaxJerk={s['mean_max_jerk_mps3']:.2f} | Override={s['override_rate']*100:.1f}% | Fallback={s['fallback_rate']*100:.1f}%"
        )

    # Select 3 representative real scenes for high-res visualization
    # 1) Moving urban scene with many obstacles and good accuracy
    # 2) Scene where SafetyGuard overrode raw top-1 (if any)
    # 3) Different city / higher speed cruise
    picked_indices: list[tuple[int, str, str]] = []
    # Find a Dynamic-CV override scene with ego_speed > 3.0 m/s
    for idx, (item, v) in enumerate(zip(cached_outputs, guard_verdicts_dyn)):
        if v.raw_top1_overridden and not v.fallback_triggered and item["sample"].ego_speed > 3.0:
            picked_indices.append((idx, "real_scene_safety_override.png", "[SafetyGuard Dyn-CV Override]"))
            break
    # Find a fast moving multi-vehicle scene (prefer Boston or Singapore)
    for idx, item in enumerate(cached_outputs):
        if any(idx == p[0] for p in picked_indices):
            continue
        s = item["sample"]
        if s.ego_speed >= 6.0 and len(s.gt_boxes) >= 20:
            picked_indices.append((idx, "real_scene_urban_cruise.png", "[Urban Multi-Agent Cruise]"))
            break
    # Find a Singapore or fallback/dense-traffic scene
    for idx, (item, v) in enumerate(zip(cached_outputs, guard_verdicts_dyn)):
        if any(idx == p[0] for p in picked_indices):
            continue
        s = item["sample"]
        if s.map_location == "sg-one-north" or (len(s.gt_boxes) >= 25 and s.ego_speed >= 2.0):
            picked_indices.append((idx, "real_scene_dense_traffic.png", "[Dense Traffic Interaction]"))
            break
    # Fallback fill if < 3 scenes matched
    for idx in range(len(cached_outputs)):
        if len(picked_indices) >= 3:
            break
        if not any(idx == p[0] for p in picked_indices):
            picked_indices.append((idx, f"real_scene_sample_{idx}.png", ""))

    rendered_files = []
    for idx, fname, tag in picked_indices:
        item = cached_outputs[idx]
        v = guard_verdicts_dyn[idx]
        out_png = args.vis_dir / fname
        render_scene_panel(
            sample=item["sample"],
            cands=item["fp16_cands"],
            logits=item["fp16_logits"],
            scores=item["fp16_scores"],
            pt_traj=item["pt_traj"],
            fp16_traj=item["fp16_traj"],
            int8_traj=item["int8_mixed_traj"],
            guard_verdict=v,
            out_path=out_png,
            title_tag=tag,
        )
        rendered_files.append(str(out_png))
        print(f"Rendered visualization -> {out_png}")

    import tensorrt as trt

    report = {
        "hardware": {
            "gpu": gpu_name,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tensorrt": trt.__version__,
        },
        "dataset": {
            "source": "NAVSIM v2.2 warmup_two_stage (openscene_meta_datas + sensor_blobs)",
            "calibration_scenes": len(calib_samples),
            "evaluation_scenes": len(eval_samples),
            "cities": sorted(list({s.map_location for s in eval_samples})),
        },
        "multi_precision_real_eval": precision_summary,
        "safety_guard_real_ablation": ablation_summary,
        "visualizations": rendered_files,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved real NAVSIM evaluation report to {args.out_json}")


if __name__ == "__main__":
    main()
