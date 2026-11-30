import numpy as np

from trajforge.config import SafetyConfig
from trajforge.safety.guard import SafetyGuard


def _make_straight_traj(speed_mps: float, dt: float = 0.5, horizon: int = 8) -> np.ndarray:
    t = np.arange(1, horizon + 1, dtype=np.float32) * dt
    traj = np.zeros((horizon, 3), dtype=np.float32)
    traj[:, 0] = speed_mps * t
    return traj


def _make_swerve_traj(speed_mps: float, yaw_step: float, dt: float = 0.5, horizon: int = 8) -> np.ndarray:
    traj = np.zeros((horizon, 3), dtype=np.float32)
    x, y, yaw = 0.0, 0.0, 0.0
    for i in range(horizon):
        yaw += yaw_step
        x += speed_mps * dt * np.cos(yaw)
        y += speed_mps * dt * np.sin(yaw)
        traj[i] = (x, y, yaw)
    return traj


def test_safety_guard_overrides_kinematically_unsafe_top1():
    guard = SafetyGuard(SafetyConfig(max_lat_accel_mps2=4.0))
    # Candidate 0: high raw score, but violent swerve exceeding lateral accel limit
    unsafe_swerve = _make_swerve_traj(speed_mps=15.0, yaw_step=0.35)
    # Candidate 1: slightly lower raw score, smooth straight cruise
    safe_cruise = _make_straight_traj(speed_mps=10.0)
    trajs = np.stack([unsafe_swerve, safe_cruise], axis=0)

    logits = np.full((8, 2), 4.0, dtype=np.float32)
    logits[5, 0] = 6.0  # Give candidate 0 higher progress logit so raw argmax picks 0

    verdict = guard.select(trajs, logits, ego_speed=10.0)
    assert verdict.raw_top1_index == 0
    assert verdict.raw_top1_overridden is True
    assert verdict.selected_index == 1
    assert verdict.fallback_triggered is False
    assert verdict.rejected_by_kinematics == 1


def test_safety_guard_rejects_low_collision_compliance_prob():
    guard = SafetyGuard(SafetyConfig(min_no_collision_prob=0.60))
    trajs = np.stack([_make_straight_traj(8.0), _make_straight_traj(6.0)], axis=0)
    logits = np.full((8, 2), 3.0, dtype=np.float32)
    # Candidate 0 has high progress/comfort but low no-collision probability (sigmoid(0.0) = 0.50 < 0.60)
    logits[0, 0] = 0.0
    logits[5, 0] = 8.0

    verdict = guard.select(trajs, logits, ego_speed=8.0)
    assert verdict.selected_index == 1
    assert verdict.rejected_by_risk == 1


def test_safety_guard_triggers_deterministic_fallback_when_all_blocked():
    guard = SafetyGuard(SafetyConfig(fallback_decel_mps2=4.0))
    trajs = np.stack([_make_straight_traj(12.0), _make_straight_traj(10.0)], axis=0)
    logits = np.full((8, 2), 3.0, dtype=np.float32)
    # Place obstacle directly in front at x = 8.0 m
    obstacles = np.array([[8.0, 0.0]], dtype=np.float32)

    verdict = guard.select(
        trajs,
        logits,
        ego_speed=10.0,
        obstacle_points=obstacles,
        min_obstacle_clearance_m=2.0,
    )
    assert verdict.fallback_triggered is True
    assert verdict.selected_index == -1
    assert verdict.num_valid == 0
    # Fallback trajectory decelerates smoothly and stops well before 12.5 m
    step_dists = np.linalg.norm(np.diff(np.vstack([[0.0, 0.0], verdict.trajectory[:, :2]]), axis=0), axis=1)
    assert np.all(np.diff(step_dists) <= 1e-5)
    assert verdict.trajectory[-1, 0] <= 12.51


def test_safety_guard_temporal_hysteresis_prevents_chatter():
    guard = SafetyGuard(SafetyConfig(hysteresis_weight=0.30))
    traj_left = _make_straight_traj(9.0)
    traj_left[:, 1] = 0.6
    traj_right = _make_straight_traj(9.0)
    traj_right[:, 1] = -0.6
    trajs = np.stack([traj_left, traj_right], axis=0)

    logits = np.full((8, 2), 3.0, dtype=np.float32)
    # Tiny score edge for right trajectory, but previous frame committed to left trajectory
    logits[5, 1] = 3.15

    verdict = guard.select(trajs, logits, ego_speed=9.0, prev_selected_trajectory=traj_left)
    assert verdict.selected_index == 0
