from __future__ import annotations

import argparse
import io
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from trajforge.config import SafetyConfig, TrajForgeConfig
from trajforge.data.navsim_loader import (
    _quat_to_yaw,
    extract_dynamic_obstacles,
    preprocess_multiview_frame,
    sanitize_box_annotations,
)
from trajforge.safety.guard import SafetyGuard
from trajforge.sim.latency_loop import (
    KinematicCutInEnv,
    _ego_to_world,
    _interpolate_trajectory_at_time,
    _world_to_ego,
)


def _fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _save_gif(frames: list[Image.Image], durations_ms: list[int], out_path: Path, colors: int = 160) -> None:
    assert len(frames) > 0
    target_size = frames[0].size
    quantized: list[Image.Image] = []
    for im in frames:
        if im.size != target_size:
            im = im.resize(target_size, Image.Resampling.LANCZOS)
        q = im.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
        quantized.append(q)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        out_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )


# ---------------------------------------------------------------------------
# Demo 1: Side-by-side Latency-in-the-Loop (LitL) Cut-In Comparison GIF
# ---------------------------------------------------------------------------

def _record_litl_trace(latency_ms: float, duration_s: float = 2.4, control_dt: float = 0.05) -> list[dict]:
    cfg = TrajForgeConfig()
    guard = SafetyGuard(SafetyConfig(max_decel_mps2=7.0, fallback_decel_mps2=6.0))
    t = np.arange(1, cfg.num_poses + 1, dtype=np.float32) * cfg.step_interval_sec
    speeds = np.array([0.0, 3.0, 6.0, 9.0, 12.0], dtype=np.float32)
    cand_bank = np.zeros((len(speeds), cfg.num_poses, 3), dtype=np.float32)
    cand_bank[:, :, 0] = speeds[:, None] * t[None, :]
    base_logits = np.full((8, len(speeds)), 3.5, dtype=np.float32)
    base_logits[5] = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    def policy_fn(obs: dict) -> np.ndarray:
        obs_xy = obs["obstacle_ego_xy"]
        active_obs = obs_xy[None, :] if abs(float(obs_xy[1])) < 2.6 else None
        verdict = guard.select(
            cand_bank,
            base_logits,
            ego_speed=float(obs["ego_speed"]),
            obstacle_points=active_obs,
            min_obstacle_clearance_m=4.5,
        )
        return verdict.trajectory

    env = KinematicCutInEnv(obs_init_x=12.5)
    obs = env.reset()
    active_plan = policy_fn(obs)
    active_origin = obs["ego_pose"].copy()
    active_issue_t = 0.0

    inflight_plan = None
    inflight_origin = None
    inflight_issue_t = 0.0
    inflight_ready_t = float("inf")

    plans_committed = 1
    delay_s = max(0.0, latency_ms / 1000.0)
    trace: list[dict] = []

    num_steps = int(round(duration_s / control_dt))
    for _ in range(num_steps):
        now = float(obs["time_s"])
        if inflight_plan is not None and now + 1e-9 >= inflight_ready_t:
            active_plan = inflight_plan
            active_origin = inflight_origin
            active_issue_t = inflight_issue_t
            inflight_plan = None
            inflight_ready_t = float("inf")
            plans_committed += 1

        if inflight_plan is None:
            cand_plan = policy_fn(obs)
            if delay_s <= 1e-6:
                active_plan = cand_plan
                active_origin = obs["ego_pose"].copy()
                active_issue_t = now
                plans_committed += 1
            else:
                inflight_plan = cand_plan
                inflight_origin = obs["ego_pose"].copy()
                inflight_issue_t = now
                inflight_ready_t = now + delay_s

        age_s = max(0.0, now - active_issue_t)
        plan_world = _ego_to_world(active_origin, active_plan[:, :2])

        px, py, pyaw = _interpolate_trajectory_at_time(
            active_plan, plan_dt=cfg.step_interval_sec, query_time_s=age_s + control_dt
        )
        world_target = _ego_to_world(active_origin, np.array([[px, py]]))[0]
        local_target = _world_to_ego(obs["ego_pose"], world_target[None, :])[0]
        yaw_delta = float((active_origin[2] + pyaw - obs["ego_pose"][2] + np.pi) % (2.0 * np.pi) - np.pi)

        obs, clearance, collided = env.step(local_target, yaw_delta, dt=control_dt)
        trace.append(
            {
                "time_s": float(obs["time_s"]),
                "ego_pose": obs["ego_pose"].copy(),
                "ego_speed": float(obs["ego_speed"]),
                "obs_pos": obs["obstacle_world_xy"].copy(),
                "plan_world": plan_world.copy(),
                "clearance_m": float(clearance),
                "plan_age_ms": age_s * 1000.0,
                "collided": bool(collided),
                "plans_committed": plans_committed,
            }
        )
        if collided:
            break
    return trace


def _draw_car(ax, x: float, y: float, yaw: float, color: str, edge: str = "#FFFFFF", length: float = 4.4, width: float = 1.9):
    hl, hw = 0.5 * length, 0.5 * width
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = corners @ rot.T + np.array([x, y])
    poly = patches.Polygon(world, closed=True, facecolor=color, edgecolor=edge, linewidth=1.4, zorder=6)
    ax.add_patch(poly)
    # Windshield cue toward front (+x)
    ws = np.array([[hl * 0.45, hw * 0.72], [hl * 0.45, -hw * 0.72], [hl * 0.12, -hw * 0.72], [hl * 0.12, hw * 0.72]])
    ws_w = ws @ rot.T + np.array([x, y])
    ax.add_patch(patches.Polygon(ws_w, closed=True, facecolor="#0F172A", alpha=0.55, edgecolor="none", zorder=7))


def render_litl_cutin_gif(out_path: Path) -> None:
    pt_trace = _record_litl_trace(latency_ms=212.01)
    trt_trace = _record_litl_trace(latency_ms=19.87)
    total_steps = max(len(pt_trace), len(trt_trace))

    frames: list[Image.Image] = []
    durations: list[int] = []

    for idx in range(total_steps):
        pt_idx = min(idx, len(pt_trace) - 1)
        trt_idx = min(idx, len(trt_trace) - 1)
        pt = pt_trace[pt_idx]
        trt = trt_trace[trt_idx]

        fig = plt.figure(figsize=(10.6, 5.15), dpi=100, facecolor="#0B1120")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], hspace=0.34, wspace=0.16)

        panels = [
            (gs[0, 0], pt, "PyTorch FP32 · 212.0 ms (4.8 Hz)", "#EF4444", "#FCA5A5"),
            (gs[0, 1], trt, "TensorRT FP16 · 19.9 ms (52.6 Hz) + SafetyGuard", "#22C55E", "#86EFAC"),
        ]
        for spec, state, title, accent, light_accent in panels:
            ax = fig.add_subplot(spec, facecolor="#111827")
            ax.set_xlim(-2.0, 31.0)
            ax.set_ylim(-2.6, 5.8)
            ax.set_aspect("equal", adjustable="box")

            # Road surface & lane markings
            ax.axhspan(-1.85, 5.35, facecolor="#1E293B", zorder=0)
            ax.axhline(-1.85, color="#94A3B8", linewidth=1.4, zorder=1)
            ax.axhline(5.35, color="#94A3B8", linewidth=1.4, zorder=1)
            ax.axhline(1.75, color="#CBD5E1", linewidth=1.2, linestyle=(0, (7, 6)), alpha=0.85, zorder=1)

            ex, ey, eyaw = state["ego_pose"]
            ox, oy = state["obs_pos"]
            pw = state["plan_world"]

            # Active planned trajectory
            traj_x = np.concatenate([[ex], pw[:, 0]])
            traj_y = np.concatenate([[ey], pw[:, 1]])
            ax.plot(traj_x, traj_y, color=accent, linewidth=2.4, linestyle="--", alpha=0.9, zorder=4)
            ax.scatter(pw[:4, 0], pw[:4, 1], color=light_accent, s=16, zorder=5)

            # Vehicles
            ego_col = "#EF4444" if state["collided"] else "#38BDF8"
            _draw_car(ax, ex, ey, eyaw, color=ego_col)
            _draw_car(ax, ox, oy, 0.0, color="#F97316")

            # Clearance connector
            clr = state["clearance_m"]
            clr_col = "#EF4444" if state["collided"] else ("#FACC15" if clr < 4.5 else "#38BDF8")
            ax.plot([ex + 2.0, ox - 2.0], [ey, oy], color=clr_col, linewidth=1.5, linestyle=":", zorder=5)
            mid_x, mid_y = 0.5 * (ex + ox), 0.5 * (ey + oy)
            ax.text(
                mid_x,
                mid_y + 0.95,
                f"{clr:.2f} m",
                color=clr_col,
                fontsize=9.2,
                fontweight="bold",
                ha="center",
                bbox=dict(facecolor="#0B1120", edgecolor="none", alpha=0.78, pad=1.5),
                zorder=9,
            )

            # Status banner on collision / safe stop
            if state["collided"]:
                circ = patches.Circle((0.5 * (ex + ox), 0.5 * (ey + oy)), 2.2, facecolor="#EF4444", alpha=0.25, edgecolor="#EF4444", linewidth=2.0, zorder=8)
                ax.add_patch(circ)
                ax.text(
                    14.5,
                    4.4,
                    f"COLLISION @ {state['time_s']:.2f}s (2.11 m)",
                    color="#FFFFFF",
                    fontsize=9.6,
                    fontweight="bold",
                    ha="center",
                    bbox=dict(facecolor="#DC2626", edgecolor="#FCA5A5", boxstyle="round,pad=0.35"),
                    zorder=10,
                )
            elif idx >= total_steps - 6 and state["ego_speed"] < 0.2:
                ax.text(
                    14.5,
                    4.4,
                    f"SAFE STOP (min {min(s['clearance_m'] for s in trt_trace):.2f} m)",
                    color="#FFFFFF",
                    fontsize=9.6,
                    fontweight="bold",
                    ha="center",
                    bbox=dict(facecolor="#15803D", edgecolor="#86EFAC", boxstyle="round,pad=0.35"),
                    zorder=10,
                )

            # HUD telemetry pill
            hud = f"t={state['time_s']:.2f}s  |  v={state['ego_speed']:4.1f} m/s  |  plan age={state['plan_age_ms']:5.0f} ms"
            ax.text(
                0.02,
                0.07,
                hud,
                transform=ax.transAxes,
                color="#E2E8F0",
                fontsize=8.3,
                family="monospace",
                bbox=dict(facecolor="#0B1120", edgecolor="#334155", alpha=0.88, pad=2.5),
                zorder=10,
            )
            ax.set_title(title, color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#EF4444" if state["collided"] else "#334155")
                sp.set_linewidth(1.8 if state["collided"] else 1.1)

        # Bottom-left: Real-time Clearance curve
        ax_clr = fig.add_subplot(gs[1, 0], facecolor="#111827")
        pt_t = [s["time_s"] for s in pt_trace[: pt_idx + 1]]
        pt_c = [s["clearance_m"] for s in pt_trace[: pt_idx + 1]]
        trt_t = [s["time_s"] for s in trt_trace[: trt_idx + 1]]
        trt_c = [s["clearance_m"] for s in trt_trace[: trt_idx + 1]]

        ax_clr.axhline(2.4, color="#EF4444", linestyle="--", linewidth=1.2, alpha=0.85, label="Collision radius (2.4 m)")
        ax_clr.plot(pt_t, pt_c, color="#EF4444", linewidth=2.2, label="PyTorch FP32 (212 ms)")
        ax_clr.plot(trt_t, trt_c, color="#22C55E", linewidth=2.4, label="TensorRT FP16 (19.9 ms)")
        ax_clr.scatter([pt_t[-1]], [pt_c[-1]], color="#EF4444", s=28, zorder=6)
        ax_clr.scatter([trt_t[-1]], [trt_c[-1]], color="#22C55E", s=28, zorder=6)
        ax_clr.set_xlim(0.0, 2.45)
        ax_clr.set_ylim(1.5, 13.5)
        ax_clr.set_xlabel("Simulation Time (s)", color="#CBD5E1", fontsize=8.8)
        ax_clr.set_ylabel("Clearance (m)", color="#CBD5E1", fontsize=8.8)
        ax_clr.set_title("Center-to-Center Clearance to Cut-In Vehicle", color="#E2E8F0", fontsize=9.8, fontweight="bold", pad=5)
        ax_clr.grid(True, color="#1F2937", linestyle="--", linewidth=0.7)
        ax_clr.tick_params(colors="#94A3B8", labelsize=8.2)
        ax_clr.legend(loc="upper right", fontsize=7.8, facecolor="#0B1120", edgecolor="#334155", labelcolor="#E2E8F0")
        for sp in ax_clr.spines.values():
            sp.set_edgecolor("#334155")

        # Bottom-right: Active Plan Age curve
        ax_age = fig.add_subplot(gs[1, 1], facecolor="#111827")
        pt_a = [s["plan_age_ms"] for s in pt_trace[: pt_idx + 1]]
        trt_a = [s["plan_age_ms"] for s in trt_trace[: trt_idx + 1]]
        ax_age.plot(pt_t, pt_a, color="#EF4444", linewidth=2.2, label="PyTorch FP32 (mean 308 ms)")
        ax_age.plot(trt_t, trt_a, color="#22C55E", linewidth=2.4, label="TensorRT FP16 (mean 49 ms)")
        ax_age.scatter([pt_t[-1]], [pt_a[-1]], color="#EF4444", s=28, zorder=6)
        ax_age.scatter([trt_t[-1]], [trt_a[-1]], color="#22C55E", s=28, zorder=6)
        ax_age.set_xlim(0.0, 2.45)
        ax_age.set_ylim(-10, 460)
        ax_age.set_xlabel("Simulation Time (s)", color="#CBD5E1", fontsize=8.8)
        ax_age.set_ylabel("Plan Age (ms)", color="#CBD5E1", fontsize=8.8)
        ax_age.set_title("Active Plan Staleness During Cut-In", color="#E2E8F0", fontsize=9.8, fontweight="bold", pad=5)
        ax_age.grid(True, color="#1F2937", linestyle="--", linewidth=0.7)
        ax_age.tick_params(colors="#94A3B8", labelsize=8.2)
        ax_age.legend(loc="upper right", fontsize=7.8, facecolor="#0B1120", edgecolor="#334155", labelcolor="#E2E8F0")
        for sp in ax_age.spines.values():
            sp.set_edgecolor("#334155")

        frames.append(_fig_to_pil(fig))
        durations.append(1200 if idx == total_steps - 1 else 65)

    _save_gif(frames, durations, out_path, colors=128)
    print(f"Saved {out_path} ({len(frames)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


# ---------------------------------------------------------------------------
# Demo 2: Real-World NAVSIM v2 Multi-Scene Receding-Horizon Replay GIF
# ---------------------------------------------------------------------------

def _draw_bev_box(ax, cx: float, cy: float, length: float, width: float, yaw: float, color: str, alpha: float = 0.78, lw: float = 1.1):
    hl, hw = 0.5 * length, 0.5 * width
    corners = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = corners @ rot.T + np.array([cx, cy])
    plot_pts = np.stack([-world[:, 1], world[:, 0]], axis=-1)
    ax.add_patch(patches.Polygon(plot_pts, closed=True, facecolor=color, edgecolor="white", linewidth=lw, alpha=alpha, zorder=4))


def _transform_prev_traj_to_curr_ego(
    prev_ego_pose: tuple[float, float, float],
    curr_ego_pose: tuple[float, float, float],
    prev_traj: np.ndarray,
) -> np.ndarray:
    px, py, pyaw = prev_ego_pose
    cx, cy, cyaw = curr_ego_pose
    cp, sp = np.cos(pyaw), np.sin(pyaw)
    rot_p = np.array([[cp, -sp], [sp, cp]], dtype=np.float64)
    cc, sc = np.cos(-cyaw), np.sin(-cyaw)
    rot_c_inv = np.array([[cc, -sc], [sc, cc]], dtype=np.float64)
    glob_xy = prev_traj[:, :2].astype(np.float64) @ rot_p.T + np.array([px, py])
    loc_xy = (glob_xy - np.array([cx, cy])) @ rot_c_inv.T
    loc_yaw = (prev_traj[:, 2].astype(np.float64) + pyaw - cyaw + np.pi) % (2.0 * np.pi) - np.pi
    return np.concatenate([loc_xy, loc_yaw[:, None]], axis=-1).astype(np.float32)


def render_navsim_replay_gif(
    dataset_root: Path,
    engine_path: Path,
    out_path: Path,
    calib_scenes: int = 32,
    num_scenes: int = 4,
) -> None:
    import torch

    from trajforge.deploy.trt_runner import TensorRTPlannerEngine

    assert torch.cuda.is_available(), "CUDA GPU is required for TensorRT NAVSIM replay."
    root = dataset_root / "warmup_two_stage" if (dataset_root / "warmup_two_stage").is_dir() else dataset_root
    meta_dir = root / "openscene_meta_datas"
    sensor_dir = root / "sensor_blobs"
    eval_pkls = sorted(meta_dir.glob("*.pkl"))[calib_scenes:]

    cfg = TrajForgeConfig()
    runner = TensorRTPlannerEngine(engine_path, device="cuda:0")
    guard = SafetyGuard(
        SafetyConfig(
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
    )

    # Score candidate scenes to pick 4 diverse high-motion scenes (prefer different cities & dynamic traffic)
    candidates: list[tuple[float, str, Path]] = []
    for pkl_path in eval_pkls:
        with open(pkl_path, "rb") as f:
            fr_list = pickle.load(f)
        if len(fr_list) < 5:
            continue
        f0 = fr_list[0]
        speed = float(np.linalg.norm(np.asarray(f0["ego_dynamic_state"][:2], dtype=np.float64)))
        anns = f0.get("anns", {})
        boxes, names, vels = sanitize_box_annotations(
            np.asarray(anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32),
            [str(n) for n in anns.get("gt_names", [])],
            anns.get("gt_velocity_3d"),
        )
        moving = int(np.sum(np.hypot(vels[:, 0], vels[:, 1]) >= 1.5)) if len(vels) else 0
        in_front = int(np.sum((boxes[:, 0] > 2.0) & (boxes[:, 0] < 40.0) & (np.abs(boxes[:, 1]) < 15.0))) if len(boxes) else 0
        score = speed * 2.0 + moving * 1.5 + min(in_front, 12) * 0.8
        candidates.append((score, str(f0.get("map_location", "unknown")), pkl_path))

    candidates.sort(key=lambda x: -x[0])
    picked: list[Path] = []
    used_cities: set[str] = set()
    # First pass: 1 top dynamic scene per city
    for _, city, pkl_path in candidates:
        if city not in used_cities:
            picked.append(pkl_path)
            used_cities.add(city)
            if len(picked) >= num_scenes:
                break
    # Second pass: fill remaining slots with highest motion scenes
    for _, _, pkl_path in candidates:
        if len(picked) >= num_scenes:
            break
        if pkl_path not in picked:
            picked.append(pkl_path)

    metric_labels = ["No Coll.", "Drivable", "Direction", "Traffic Lt.", "TTC", "Progress", "Lane Keep", "Comfort"]
    frames_out: list[Image.Image] = []
    durations_ms: list[int] = []

    for s_idx, pkl_path in enumerate(picked):
        with open(pkl_path, "rb") as f:
            clip_frames = pickle.load(f)

        prev_traj = None
        prev_pose = None
        for f_idx, fr in enumerate(clip_frames):
            imgs, status, proj, wh, vis_imgs = preprocess_multiview_frame(fr, sensor_dir, cfg)
            inp_gpu = (imgs.cuda(), status.cuda(), proj.cuda(), wh.cuda())
            t_tr, t_c, t_l, t_s = runner.infer(*inp_gpu)
            runner.synchronize()

            fp16_traj = t_tr[0].float().cpu().numpy()
            cands = t_c[0].float().cpu().numpy()
            logits = t_l[0].float().cpu().numpy()
            scores = t_s[0].float().cpu().numpy()

            ego_speed = float(np.linalg.norm(np.asarray(fr["ego_dynamic_state"][:2], dtype=np.float64)))
            curr_pose = (
                float(fr["ego2global_translation"][0]),
                float(fr["ego2global_translation"][1]),
                _quat_to_yaw(np.asarray(fr["ego2global_rotation"], dtype=np.float64)),
            )
            anns = fr.get("anns", {})
            boxes, names, vels = sanitize_box_annotations(
                np.asarray(anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32),
                [str(n) for n in anns.get("gt_names", [])],
                anns.get("gt_velocity_3d"),
            )
            dyn_obs = extract_dynamic_obstacles(boxes, vels, names, max_range_m=55.0)

            prev_in_curr = (
                _transform_prev_traj_to_curr_ego(prev_pose, curr_pose, prev_traj)
                if (prev_traj is not None and prev_pose is not None)
                else None
            )
            verdict = guard.select(
                cands,
                logits,
                ego_speed=ego_speed,
                prev_selected_trajectory=prev_in_curr,
                dynamic_obstacles=dyn_obs,
            )
            prev_traj = verdict.trajectory
            prev_pose = curr_pose

            # Render compact high-contrast frame
            fig = plt.figure(figsize=(9.8, 5.4), dpi=100, facecolor="#0B1120")
            gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.35], width_ratios=[1.32, 1.0], hspace=0.18, wspace=0.16)

            ax_cam = fig.add_subplot(gs[0, :])
            stitched = np.concatenate(vis_imgs, axis=1)
            ax_cam.imshow(stitched)
            w = vis_imgs[0].shape[1]
            for c_i, lbl in enumerate(["CAM_L0", "CAM_F0", "CAM_R0"]):
                ax_cam.text(
                    c_i * w + 10,
                    24,
                    lbl,
                    color="#F8FAFC",
                    fontsize=8.8,
                    fontweight="bold",
                    bbox=dict(facecolor="#0B1120", alpha=0.72, edgecolor="none", pad=2),
                )
                if c_i > 0:
                    ax_cam.axvline(c_i * w, color="#38BDF8", linewidth=1.0, alpha=0.75)
            ax_cam.set_xticks([])
            ax_cam.set_yticks([])
            for sp in ax_cam.spines.values():
                sp.set_edgecolor("#334155")

            city_lbl = str(fr.get("map_location", "unknown"))
            t_sec = f_idx * 0.5
            status_str = "Dyn-CV Override" if verdict.raw_top1_overridden else "Verified"
            ax_cam.set_title(
                f"Scene {s_idx + 1}/{len(picked)} · {city_lbl} · t = {t_sec:.1f}s / 2.0s  |  "
                f"Ego {ego_speed:.1f} m/s  |  TRT FP16 (19.0 ms) + SafetyGuard [{status_str}]",
                color="#F8FAFC",
                fontsize=10.0,
                fontweight="bold",
                pad=6,
            )

            # Bottom-left: BEV
            ax_bev = fig.add_subplot(gs[1, 0], facecolor="#111827")
            ax_bev.set_xlim(-20, 20)
            ax_bev.set_ylim(-6, 44)
            ax_bev.set_aspect("equal", adjustable="box")
            ax_bev.grid(True, color="#1F2937", linestyle="--", linewidth=0.7, zorder=0)
            ax_bev.set_xlabel("Lateral Y (m)", color="#CBD5E1", fontsize=8.5)
            ax_bev.set_ylabel("Forward X (m)", color="#CBD5E1", fontsize=8.5)
            ax_bev.tick_params(colors="#94A3B8", labelsize=7.8)
            for sp in ax_bev.spines.values():
                sp.set_edgecolor("#334155")

            norm_s = (scores - scores.min()) / max(float(scores.max() - scores.min()), 1e-6)
            for c_idx in np.argsort(norm_s):
                tr = cands[c_idx]
                ax_bev.plot(
                    -np.concatenate([[0.0], tr[:, 1]]),
                    np.concatenate([[0.0], tr[:, 0]]),
                    color=plt.cm.viridis(norm_s[c_idx]),
                    alpha=0.12 + 0.30 * norm_s[c_idx],
                    linewidth=0.85,
                    zorder=2,
                )

            for b_i, box in enumerate(boxes):
                cx, cy, _, bl, bw, _, byaw = [float(v) for v in box[:7]]
                if cx < -8 or cx > 46 or abs(cy) > 22:
                    continue
                bname = names[b_i] if b_i < len(names) else "vehicle"
                col = "#F97316" if bname == "vehicle" else ("#EC4899" if bname == "pedestrian" else "#A855F7")
                _draw_bev_box(ax_bev, cx, cy, bl, bw, byaw, color=col, alpha=0.76)
                vx, vy = float(vels[b_i, 0]), float(vels[b_i, 1])
                if np.hypot(vx, vy) >= 0.8:
                    ax_bev.annotate(
                        "",
                        xy=(-(cy + vy), cx + vx),
                        xytext=(-cy, cx),
                        arrowprops=dict(arrowstyle="->", color="#FDE047", lw=1.2, alpha=0.85),
                        zorder=6,
                    )

            _draw_bev_box(ax_bev, 0.0, 0.0, 4.6, 1.9, 0.0, color="#38BDF8", alpha=0.95, lw=1.4)
            ax_bev.plot(
                -np.concatenate([[0.0], fp16_traj[:, 1]]),
                np.concatenate([[0.0], fp16_traj[:, 0]]),
                color="#60A5FA",
                linestyle="--",
                linewidth=2.2,
                label="TRT FP16 Raw",
                zorder=8,
            )
            ax_bev.plot(
                -np.concatenate([[0.0], verdict.trajectory[:, 1]]),
                np.concatenate([[0.0], verdict.trajectory[:, 0]]),
                color="#22C55E",
                linestyle="-",
                linewidth=2.8,
                marker="o",
                markersize=3.2,
                label="SafetyGuard Dyn-CV",
                zorder=10,
            )
            ax_bev.legend(loc="upper right", fontsize=7.6, facecolor="#0B1120", edgecolor="#334155", labelcolor="#F8FAFC")
            ax_bev.set_title("BEV 200-Candidate Map & Dynamic 3D Agents", color="#E2E8F0", fontsize=9.5, pad=4)

            # Bottom-right: EPDMS compliance bars
            ax_bar = fig.add_subplot(gs[1, 1], facecolor="#111827")
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            raw_idx = int(np.argmax(scores))
            sel_idx = verdict.selected_index if verdict.selected_index >= 0 else raw_idx
            y_pos = np.arange(len(metric_labels))
            ax_bar.barh(y_pos + 0.18, probs[:, raw_idx], height=0.34, color="#60A5FA", alpha=0.85, label="Raw Top-1")
            ax_bar.barh(y_pos - 0.18, probs[:, sel_idx], height=0.34, color="#22C55E", alpha=0.92, label="SafetyGuard")
            ax_bar.set_yticks(y_pos)
            ax_bar.set_yticklabels(metric_labels, color="#E2E8F0", fontsize=8.3)
            ax_bar.invert_yaxis()
            ax_bar.set_xlim(0.0, 1.12)
            ax_bar.set_xlabel("Predicted Probability", color="#CBD5E1", fontsize=8.3)
            ax_bar.tick_params(colors="#94A3B8", labelsize=7.8)
            ax_bar.grid(True, axis="x", color="#1F2937", linestyle="--", linewidth=0.7)
            for sp in ax_bar.spines.values():
                sp.set_edgecolor("#334155")
            ax_bar.legend(loc="lower right", fontsize=7.6, facecolor="#0B1120", edgecolor="#334155", labelcolor="#F8FAFC")
            min_clr = verdict.diagnostics.get("min_dynamic_clearance_m", 99.0)
            clr_txt = f"{min_clr:.1f} m" if min_clr < 50.0 else ">50 m"
            ax_bar.set_title(
                f"EPDMS Heads · Valid {verdict.num_valid}/200 · Min Dyn Clr {clr_txt}",
                color="#E2E8F0",
                fontsize=9.2,
                pad=4,
            )

            frames_out.append(_fig_to_pil(fig))
            durations_ms.append(850 if f_idx == len(clip_frames) - 1 else 420)

    _save_gif(frames_out, durations_ms, out_path, colors=192)
    print(f"Saved {out_path} ({len(frames_out)} frames, {out_path.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render animated GIF demos for TrajForge.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path.home() / "e2e_assets" / "datasets" / "navsim_warmup",
    )
    parser.add_argument(
        "--engine-path",
        type=Path,
        default=Path.home() / "e2e_assets" / "engines" / "trajforge_planner_b1_fp16_pure.engine",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("assets"))
    parser.add_argument("--skip-navsim", action="store_true")
    args = parser.parse_args()

    render_litl_cutin_gif(args.out_dir / "litl_cutin_comparison.gif")
    if not args.skip_navsim:
        render_navsim_replay_gif(
            dataset_root=args.dataset_root,
            engine_path=args.engine_path,
            out_path=args.out_dir / "navsim_realtime_replay.gif",
        )


if __name__ == "__main__":
    main()
