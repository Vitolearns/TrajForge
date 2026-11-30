import numpy as np

from trajforge.config import SafetyConfig
from trajforge.safety.guard import SafetyGuard
from trajforge.sim.latency_loop import (
    KinematicCutInEnv,
    LatencyClosedLoopWrapper,
    LatencyProfile,
)


def _build_candidate_bank(dt: float = 0.5, horizon: int = 8) -> np.ndarray:
    t = np.arange(1, horizon + 1, dtype=np.float32) * dt
    speeds = [0.0, 3.0, 6.0, 9.0, 12.0]
    trajs = []
    for v in speeds:
        tr = np.zeros((horizon, 3), dtype=np.float32)
        tr[:, 0] = v * t
        trajs.append(tr)
    return np.stack(trajs, axis=0)


def test_tensorrt_low_latency_prevents_cut_in_collision():
    cand_bank = _build_candidate_bank()
    guard = SafetyGuard(SafetyConfig(max_decel_mps2=7.0, fallback_decel_mps2=6.0))
    logits = np.full((8, cand_bank.shape[0]), 3.5, dtype=np.float32)
    # Higher progress scores for faster cruise candidates when unobstructed
    logits[5] = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    def policy_fn(obs):
        ego_speed = float(obs["ego_speed"])
        obs_xy = obs["obstacle_ego_xy"]
        # Treat adjacent vehicle as active hazard once it begins encroaching into ego corridor
        active_obs = obs_xy[None, :] if abs(float(obs_xy[1])) < 2.6 else None
        verdict = guard.select(
            cand_bank,
            logits,
            ego_speed=ego_speed,
            obstacle_points=active_obs,
            min_obstacle_clearance_m=4.5,
        )
        return verdict.trajectory

    # Fast TensorRT FP16 runtime (12 ms)
    fast_runner = LatencyClosedLoopWrapper(LatencyProfile(name="trt_fp16", latency_ms=12.0))
    fast_metrics = fast_runner.run_episode(
        KinematicCutInEnv(obs_init_x=12.5), policy_fn, duration_s=2.4, control_dt=0.05
    )

    # Unoptimized slow runtime (190 ms + occasional drop)
    slow_runner = LatencyClosedLoopWrapper(
        LatencyProfile(name="unoptimized_py", latency_ms=190.0, drop_prob=0.10, seed=7)
    )
    slow_metrics = slow_runner.run_episode(
        KinematicCutInEnv(obs_init_x=12.5), policy_fn, duration_s=2.4, control_dt=0.05
    )

    assert fast_metrics.collided is False
    assert fast_metrics.min_clearance_m > slow_metrics.min_clearance_m
    assert fast_metrics.mean_plan_age_ms < slow_metrics.mean_plan_age_ms
    assert slow_metrics.collided is True
