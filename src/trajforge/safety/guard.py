from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from ..config import SafetyConfig


def _to_numpy(arr) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class SafetyVerdict:
    """Structured output and telemetry from ``SafetyGuard.select()``."""

    trajectory: np.ndarray  # [T, 3] (x, y, heading) in ego frame
    selected_index: int  # -1 if deterministic emergency fallback was triggered
    fallback_triggered: bool
    num_candidates: int
    num_valid: int
    rejected_by_risk: int
    rejected_by_kinematics: int
    rejected_by_obstacle: int
    raw_top1_index: int
    raw_top1_overridden: bool
    selected_score: float
    diagnostics: Dict[str, float] = field(default_factory=dict)


class SafetyGuard:
    """Explicit kinematic & risk-floor safety gate over fine-grained trajectory candidates.

    Evaluates all ``K`` candidate trajectories (default 200) against:
    1. Learned EPDMS compliance probability floors (collision, drivable area,
       driving direction, traffic light, TTC).
    2. Physical vehicle kinematic bounds (max speed, longitudinal accel/decel,
       lateral acceleration, longitudinal jerk).
    3. Optional geometric obstacle point clearance in ego coordinates.
    4. Temporal hysteresis bonus relative to the previous frame's committed trajectory
       plus soft kinematic roughness penalty.
    5. Deterministic minimum-risk emergency braking fallback when zero candidates pass.
    """

    def __init__(self, config: SafetyConfig | None = None):
        self.config = config or SafetyConfig()

    @staticmethod
    def compute_epdms_scores(probs: np.ndarray) -> np.ndarray:
        """Compute composite NAVSIM v2 EPDMS score from ``[8, K]`` probabilities."""
        safety_gate = probs[0] * probs[1] * probs[2] * probs[3]
        comfort_progress = 5.0 * probs[4] + 5.0 * probs[5] + 2.0 * probs[6] + 2.0 * probs[7]
        return safety_gate * comfort_progress

    def evaluate_kinematics(
        self,
        trajectories: np.ndarray,
        ego_speed: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Compute per-candidate kinematic metrics for ``[K, T, 3]`` ego-frame trajectories."""
        k_num, horizon, _ = trajectories.shape
        dt = self.config.dt

        origin_xy = np.zeros((k_num, 1, 2), dtype=np.float64)
        xy = np.concatenate([origin_xy, trajectories[..., :2].astype(np.float64)], axis=1)  # [K, T+1, 2]
        seg_vec = np.diff(xy, axis=1)  # [K, T, 2]
        seg_dist = np.linalg.norm(seg_vec, axis=-1)  # [K, T]
        speeds = seg_dist / dt  # [K, T]

        v_prev = np.concatenate([np.full((k_num, 1), float(ego_speed)), speeds[:, :-1]], axis=1)
        long_accel = (speeds - v_prev) / dt  # [K, T]

        a_prev = np.concatenate([np.zeros((k_num, 1)), long_accel[:, :-1]], axis=1)
        jerk = np.abs(long_accel - a_prev) / dt  # [K, T]

        origin_yaw = np.zeros((k_num, 1), dtype=np.float64)
        yaws = np.concatenate([origin_yaw, trajectories[..., 2].astype(np.float64)], axis=1)
        yaw_rate = np.abs(_wrap_angle(np.diff(yaws, axis=1))) / dt  # [K, T]
        lat_accel = speeds * yaw_rate  # [K, T]

        return {
            "max_speed": speeds.max(axis=1),
            "max_accel": long_accel.max(axis=1),
            "min_accel": long_accel.min(axis=1),
            "max_lat_accel": lat_accel.max(axis=1),
            "max_jerk": jerk.max(axis=1),
            "mean_lat_accel": lat_accel.mean(axis=1),
            "mean_jerk": jerk.mean(axis=1),
        }

    def generate_fallback_trajectory(
        self,
        horizon: int,
        ego_speed: float,
        steer_bias_y: float = 0.0,
    ) -> np.ndarray:
        """Synthesize a deterministic constant-deceleration stop trajectory in ego frame."""
        dt = self.config.dt
        decel = abs(self.config.fallback_decel_mps2)
        v = max(float(ego_speed), 0.0)
        x = 0.0
        y = 0.0
        poses = np.zeros((horizon, 3), dtype=np.float32)
        for step in range(horizon):
            v_next = max(0.0, v - decel * dt)
            ds = 0.5 * (v + v_next) * dt
            # Gentle lateral bias only while moving, damped smoothly
            dy = steer_bias_y * (ds / max(v * dt * horizon, 1e-3))
            heading = float(np.arctan2(dy, max(ds, 1e-4))) if ds > 1e-4 else 0.0
            x += ds * np.cos(heading)
            y += ds * np.sin(heading)
            poses[step] = (x, y, heading)
            v = v_next
        return poses

    def select(
        self,
        candidate_trajectories,
        metric_logits,
        ego_speed: float = 0.0,
        prev_selected_trajectory=None,
        obstacle_points=None,
        min_obstacle_clearance_m: float = 1.8,
    ) -> SafetyVerdict:
        """Select the highest-scoring trajectory that satisfies all safety & kinematic gates."""
        trajs = _to_numpy(candidate_trajectories).astype(np.float32)
        logits = _to_numpy(metric_logits).astype(np.float32)

        if trajs.ndim != 3 or logits.ndim != 2:
            raise ValueError(f"Expected trajs [K, T, 3] and logits [8, K], got {trajs.shape} and {logits.shape}")

        num_k, horizon, _ = trajs.shape
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        base_scores = self.compute_epdms_scores(probs)
        raw_top1_index = int(np.argmax(base_scores))

        # Gate 1: Learned safety compliance probability floors
        risk_ok = (
            (probs[0] >= self.config.min_no_collision_prob)
            & (probs[1] >= self.config.min_drivable_area_prob)
            & (probs[2] >= self.config.min_direction_prob)
            & (probs[3] >= self.config.min_traffic_light_prob)
            & (probs[4] >= self.config.min_ttc_prob)
        )

        # Gate 2: Physical kinematic & comfort bounds
        kin = self.evaluate_kinematics(trajs, ego_speed=ego_speed)
        kin_ok = (
            (kin["max_speed"] <= self.config.max_speed_mps)
            & (kin["max_accel"] <= self.config.max_accel_mps2)
            & (kin["min_accel"] >= -self.config.max_decel_mps2)
            & (kin["max_lat_accel"] <= self.config.max_lat_accel_mps2)
            & (kin["max_jerk"] <= self.config.max_jerk_mps3)
        )

        # Gate 3: Optional swept-segment geometric obstacle clearance in ego frame
        if obstacle_points is not None:
            obs = _to_numpy(obstacle_points).astype(np.float64)
            if obs.size > 0:
                origin_xy = np.zeros((num_k, 1, 2), dtype=np.float64)
                poly = np.concatenate([origin_xy, trajs[..., :2].astype(np.float64)], axis=1)  # [K, T+1, 2]
                seg_a = poly[:, :-1, None, :]  # [K, T, 1, 2]
                seg_b = poly[:, 1:, None, :]   # [K, T, 1, 2]
                ab = seg_b - seg_a             # [K, T, 1, 2]
                ap = obs[None, None, :, :2] - seg_a  # [K, T, M, 2]
                ab_len_sq = np.sum(ab * ab, axis=-1, keepdims=True)  # [K, T, 1, 1]
                t_proj = np.clip(np.sum(ap * ab, axis=-1, keepdims=True) / np.maximum(ab_len_sq, 1e-8), 0.0, 1.0)
                closest = seg_a + t_proj * ab  # [K, T, M, 2]
                dists = np.linalg.norm(obs[None, None, :, :2] - closest, axis=-1)  # [K, T, M]
                min_dists = dists.min(axis=(1, 2))  # [K]
                obs_ok = min_dists >= float(min_obstacle_clearance_m)
            else:
                obs_ok = np.ones(num_k, dtype=bool)
        else:
            obs_ok = np.ones(num_k, dtype=bool)

        valid_mask = risk_ok & kin_ok & obs_ok
        num_valid = int(valid_mask.sum())

        if num_valid == 0:
            fallback_traj = self.generate_fallback_trajectory(horizon=horizon, ego_speed=ego_speed)
            return SafetyVerdict(
                trajectory=fallback_traj,
                selected_index=-1,
                fallback_triggered=True,
                num_candidates=num_k,
                num_valid=0,
                rejected_by_risk=int((~risk_ok).sum()),
                rejected_by_kinematics=int((~kin_ok).sum()),
                rejected_by_obstacle=int((~obs_ok).sum()),
                raw_top1_index=raw_top1_index,
                raw_top1_overridden=True,
                selected_score=0.0,
                diagnostics={"ego_speed": float(ego_speed)},
            )

        # Soft re-ranking among valid candidates: roughness penalty + temporal hysteresis
        roughness_penalty = self.config.kinematic_roughness_weight * (
            (kin["mean_lat_accel"] / max(self.config.max_lat_accel_mps2, 1e-3))
            + (kin["mean_jerk"] / max(self.config.max_jerk_mps3, 1e-3))
        )
        adjusted_scores = base_scores - roughness_penalty

        if prev_selected_trajectory is not None:
            prev_traj = _to_numpy(prev_selected_trajectory).astype(np.float32)
            if prev_traj.shape == (horizon, 3):
                l2_diff = np.linalg.norm(trajs[..., :2] - prev_traj[None, :, :2], axis=-1).mean(axis=1)
                adjusted_scores = adjusted_scores - self.config.hysteresis_weight * l2_diff

        masked_scores = np.where(valid_mask, adjusted_scores, -np.inf)
        best_idx = int(np.argmax(masked_scores))

        return SafetyVerdict(
            trajectory=trajs[best_idx].copy(),
            selected_index=best_idx,
            fallback_triggered=False,
            num_candidates=num_k,
            num_valid=num_valid,
            rejected_by_risk=int((~risk_ok).sum()),
            rejected_by_kinematics=int((~kin_ok).sum()),
            rejected_by_obstacle=int((~obs_ok).sum()),
            raw_top1_index=raw_top1_index,
            raw_top1_overridden=(best_idx != raw_top1_index),
            selected_score=float(adjusted_scores[best_idx]),
            diagnostics={
                "max_lat_accel": float(kin["max_lat_accel"][best_idx]),
                "max_jerk": float(kin["max_jerk"][best_idx]),
                "no_collision_prob": float(probs[0, best_idx]),
            },
        )
