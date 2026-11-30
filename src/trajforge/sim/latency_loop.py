from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class LatencyProfile:
    """Inference runtime timing & drop characteristics injected into closed-loop stepping."""

    name: str
    latency_ms: float
    jitter_ms: float = 0.0
    drop_prob: float = 0.0
    seed: int = 42


@dataclass
class EpisodeMetrics:
    """Closed-loop safety, efficiency, and timing metrics for a rollout."""

    profile_name: str
    collided: bool
    collision_time_s: Optional[float]
    min_clearance_m: float
    mean_speed_mps: float
    max_jerk_mps3: float
    plans_committed: int
    frames_dropped: int
    mean_plan_age_ms: float


def _interpolate_trajectory_at_time(
    trajectory: np.ndarray,
    plan_dt: float,
    query_time_s: float,
) -> Tuple[float, float, float]:
    """Interpolate ``(x, y, heading)`` along an ego-frame trajectory ``[T, 3]``."""
    horizon = trajectory.shape[0]
    times = np.arange(1, horizon + 1, dtype=np.float64) * plan_dt
    xs = np.concatenate([[0.0], trajectory[:, 0].astype(np.float64)])
    ys = np.concatenate([[0.0], trajectory[:, 1].astype(np.float64)])
    yaws = np.concatenate([[0.0], trajectory[:, 2].astype(np.float64)])
    all_t = np.concatenate([[0.0], times])

    t_clamped = float(np.clip(query_time_s, 0.0, all_t[-1]))
    x = float(np.interp(t_clamped, all_t, xs))
    y = float(np.interp(t_clamped, all_t, ys))
    yaw = float(np.interp(t_clamped, all_t, yaws))
    return x, y, yaw


def _ego_to_world(ego_pose: np.ndarray, local_xy: np.ndarray) -> np.ndarray:
    ex, ey, eyaw = float(ego_pose[0]), float(ego_pose[1]), float(ego_pose[2])
    c, s = np.cos(eyaw), np.sin(eyaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local_xy @ rot.T + np.array([ex, ey], dtype=np.float64)


def _world_to_ego(ego_pose: np.ndarray, world_xy: np.ndarray) -> np.ndarray:
    ex, ey, eyaw = float(ego_pose[0]), float(ego_pose[1]), float(ego_pose[2])
    c, s = np.cos(-eyaw), np.sin(-eyaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return (world_xy - np.array([ex, ey], dtype=np.float64)) @ rot.T


class KinematicCutInEnv:
    """Deterministic 2D closed-loop cut-in benchmark for Latency-in-the-Loop testing.

    An ego vehicle cruises at ``ego_init_speed`` in lane ``y = 0`` while an adjacent
    vehicle merges abruptly into the ego lane at ``cut_in_time_s`` ahead of ego.
    High inference latency delays reaction to the cut-in event, directly reducing
    minimum clearance or causing a rear-end collision.
    """

    def __init__(
        self,
        ego_init_speed: float = 12.0,
        obs_init_x: float = 22.0,
        obs_init_y: float = 3.5,
        obs_speed: float = 3.5,
        cut_in_time_s: float = 0.25,
        cut_in_duration_s: float = 0.45,
        collision_radius_m: float = 2.4,
    ):
        self.ego_init_speed = float(ego_init_speed)
        self.obs_init_x = float(obs_init_x)
        self.obs_init_y = float(obs_init_y)
        self.obs_speed = float(obs_speed)
        self.cut_in_time_s = float(cut_in_time_s)
        self.cut_in_duration_s = float(cut_in_duration_s)
        self.collision_radius_m = float(collision_radius_m)

        self.time_s = 0.0
        self.ego_pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_speed = self.ego_init_speed
        self.obs_pos = np.array([self.obs_init_x, self.obs_init_y], dtype=np.float64)

    def reset(self) -> Dict[str, np.ndarray]:
        self.time_s = 0.0
        self.ego_pose = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        self.ego_speed = self.ego_init_speed
        self.obs_pos = np.array([self.obs_init_x, self.obs_init_y], dtype=np.float64)
        return self.observe()

    def observe(self) -> Dict[str, np.ndarray]:
        obs_ego = _world_to_ego(self.ego_pose, self.obs_pos[None, :])[0]
        return {
            "time_s": np.array(self.time_s),
            "ego_pose": self.ego_pose.copy(),
            "ego_speed": np.array(self.ego_speed),
            "obstacle_ego_xy": obs_ego.astype(np.float32),
            "obstacle_world_xy": self.obs_pos.copy(),
        }

    def step(self, target_local_xy: np.ndarray, target_local_yaw: float, dt: float) -> Tuple[Dict[str, np.ndarray], float, bool]:
        # Advance obstacle along lane + lateral cut-in profile
        self.time_s += dt
        obs_x = self.obs_init_x + self.obs_speed * self.time_s
        if self.time_s < self.cut_in_time_s:
            obs_y = self.obs_init_y
        else:
            alpha = min(1.0, (self.time_s - self.cut_in_time_s) / max(self.cut_in_duration_s, 1e-3))
            # Smoothstep lateral merge into ego lane y=0
            smooth = alpha * alpha * (3.0 - 2.0 * alpha)
            obs_y = self.obs_init_y * (1.0 - smooth)
        self.obs_pos = np.array([obs_x, obs_y], dtype=np.float64)

        # Advance ego toward local target point with realistic acceleration limit
        des_dist = float(np.linalg.norm(target_local_xy))
        des_speed = np.clip(des_dist / max(dt, 1e-4), 0.0, 22.0)
        max_dv = 6.5 * dt
        new_speed = float(np.clip(des_speed, self.ego_speed - max_dv, self.ego_speed + max_dv))
        move_dist = 0.5 * (self.ego_speed + new_speed) * dt

        if des_dist > 1e-5:
            direction = target_local_xy / des_dist
        else:
            direction = np.array([1.0, 0.0], dtype=np.float64)
        local_step = direction * move_dist
        world_next_xy = _ego_to_world(self.ego_pose, local_step[None, :])[0]
        new_yaw = float(self.ego_pose[2] + np.clip(target_local_yaw, -0.8 * dt, 0.8 * dt))

        self.ego_pose = np.array([world_next_xy[0], world_next_xy[1], new_yaw], dtype=np.float64)
        self.ego_speed = new_speed

        clearance = float(np.linalg.norm(self.ego_pose[:2] - self.obs_pos))
        collided = clearance <= self.collision_radius_m
        return self.observe(), clearance, collided


class LatencyClosedLoopWrapper:
    """Injects realistic asynchronous inference latency & frame drops into closed-loop rollouts."""

    def __init__(self, profile: LatencyProfile, plan_dt: float = 0.5):
        self.profile = profile
        self.plan_dt = float(plan_dt)
        self.rng = np.random.default_rng(profile.seed)

    def run_episode(
        self,
        env: KinematicCutInEnv,
        policy_fn: Callable[[Dict[str, np.ndarray]], np.ndarray],
        duration_s: float = 3.0,
        control_dt: float = 0.05,
    ) -> EpisodeMetrics:
        obs = env.reset()
        # Initial synchronous warm-start plan at t=0
        active_plan = policy_fn(obs)
        active_plan_origin_pose = obs["ego_pose"].copy()
        active_plan_issue_time = 0.0

        inflight_plan: Optional[np.ndarray] = None
        inflight_origin_pose: Optional[np.ndarray] = None
        inflight_issue_time: float = 0.0
        inflight_ready_time: float = float("inf")

        min_clearance = float("inf")
        collided = False
        collision_time: Optional[float] = None
        speeds: List[float] = []
        accels: List[float] = []
        plan_ages_ms: List[float] = []
        plans_committed = 1
        frames_dropped = 0
        prev_speed = float(obs["ego_speed"])

        num_steps = int(round(duration_s / control_dt))
        for _ in range(num_steps):
            now = float(obs["time_s"])

            # Commit completed async inference result if ready
            if inflight_plan is not None and now + 1e-9 >= inflight_ready_time:
                active_plan = inflight_plan
                active_plan_origin_pose = inflight_origin_pose
                active_plan_issue_time = inflight_issue_time
                inflight_plan = None
                inflight_ready_time = float("inf")
                plans_committed += 1

            # Trigger new inference if pipeline is idle
            if inflight_plan is None:
                if self.profile.drop_prob > 0.0 and self.rng.random() < self.profile.drop_prob:
                    frames_dropped += 1
                else:
                    jitter = (
                        float(self.rng.uniform(-self.profile.jitter_ms, self.profile.jitter_ms))
                        if self.profile.jitter_ms > 0.0
                        else 0.0
                    )
                    delay_s = max(0.0, (self.profile.latency_ms + jitter) / 1000.0)
                    cand_plan = policy_fn(obs)
                    if delay_s <= 1e-6:
                        active_plan = cand_plan
                        active_plan_origin_pose = obs["ego_pose"].copy()
                        active_plan_issue_time = now
                        plans_committed += 1
                    else:
                        inflight_plan = cand_plan
                        inflight_origin_pose = obs["ego_pose"].copy()
                        inflight_issue_time = now
                        inflight_ready_time = now + delay_s

            # Index along active plan accounting for elapsed age since observation capture
            age_s = max(0.0, now - active_plan_issue_time)
            plan_ages_ms.append(age_s * 1000.0)
            px, py, pyaw = _interpolate_trajectory_at_time(
                active_plan, plan_dt=self.plan_dt, query_time_s=age_s + control_dt
            )
            world_target = _ego_to_world(active_plan_origin_pose, np.array([[px, py]]))[0]
            local_target = _world_to_ego(obs["ego_pose"], world_target[None, :])[0]
            target_yaw_delta = float(
                (active_plan_origin_pose[2] + pyaw - obs["ego_pose"][2] + np.pi) % (2.0 * np.pi) - np.pi
            )

            obs, clearance, step_collided = env.step(local_target, target_yaw_delta, dt=control_dt)
            min_clearance = min(min_clearance, clearance)
            cur_speed = float(obs["ego_speed"])
            speeds.append(cur_speed)
            accels.append((cur_speed - prev_speed) / control_dt)
            prev_speed = cur_speed

            if step_collided and not collided:
                collided = True
                collision_time = float(obs["time_s"])
                break

        jerks = np.abs(np.diff(accels)) / control_dt if len(accels) > 1 else np.array([0.0])
        return EpisodeMetrics(
            profile_name=self.profile.name,
            collided=collided,
            collision_time_s=collision_time,
            min_clearance_m=float(min_clearance),
            mean_speed_mps=float(np.mean(speeds)) if speeds else 0.0,
            max_jerk_mps3=float(np.max(jerks)),
            plans_committed=plans_committed,
            frames_dropped=frames_dropped,
            mean_plan_age_ms=float(np.mean(plan_ages_ms)) if plan_ages_ms else 0.0,
        )
