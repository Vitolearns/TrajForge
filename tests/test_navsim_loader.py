import numpy as np

from trajforge.data.navsim_loader import (
    check_trajectory_box_collision,
    check_trajectory_cv_box_collision,
    check_trajectory_dynamic_box_collision,
    extract_dynamic_obstacles,
    global_poses_to_ego_frame,
    sample_obstacle_clearance_points,
)


def test_global_poses_to_ego_frame_rotation_and_translation():
    # Ego at (10, 20) facing +Y (yaw = pi/2); point directly 5m ahead is at (10, 25)
    future_global = np.array([[10.0, 25.0, np.pi / 2], [10.0, 30.0, np.pi / 2]], dtype=np.float64)
    local = global_poses_to_ego_frame((10.0, 20.0, float(np.pi / 2)), future_global)
    assert np.allclose(local[:, 0], [5.0, 10.0], atol=1e-5)
    assert np.allclose(local[:, 1], [0.0, 0.0], atol=1e-5)
    assert np.allclose(local[:, 2], [0.0, 0.0], atol=1e-5)


def test_box_collision_and_clearance_points():
    traj_hit = np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    traj_clear = np.array([[5.0, 4.0, 0.0], [10.0, 4.0, 0.0]], dtype=np.float32)
    gt_boxes = np.array([[10.0, 0.0, 0.0, 4.5, 2.0, 1.6, 0.0]], dtype=np.float32)
    gt_names = ["vehicle"]

    hit, clr_hit = check_trajectory_box_collision(traj_hit, gt_boxes, gt_names)
    clear, clr_ok = check_trajectory_box_collision(traj_clear, gt_boxes, gt_names)
    pts = sample_obstacle_clearance_points(gt_boxes, gt_names)

    assert hit is True
    assert clr_hit <= 0.0
    assert clear is False
    assert clr_ok > 1.5
    assert pts.shape == (7, 2)


def test_dynamic_obstacle_extraction_and_cv_future_collision_checks():
    # Ego moves 5 m per 0.5 s step (10 m/s)
    traj = np.array([[5.0, 0.0, 0.0], [10.0, 0.0, 0.0], [15.0, 0.0, 0.0], [20.0, 0.0, 0.0]], dtype=np.float32)
    # Lead vehicle at x=10 m moving at +10 m/s (same speed as ego -> never collides)
    gt_boxes = np.array([[10.0, 0.0, 0.0, 4.5, 2.0, 1.6, 0.0]], dtype=np.float32)
    gt_vels = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)
    gt_names = ["vehicle"]

    dyn_obs = extract_dynamic_obstacles(gt_boxes, gt_vels, gt_names)
    assert dyn_obs.shape == (1, 7)
    assert np.isclose(dyn_obs[0, 5], 10.0)

    static_hit, _ = check_trajectory_box_collision(traj, gt_boxes, gt_names)
    cv_hit, cv_clr = check_trajectory_cv_box_collision(traj, gt_boxes, gt_vels, gt_names)
    assert static_hit is True
    assert cv_hit is False
    assert cv_clr > 4.0

    # Future GT boxes matching the moving lead car at t=0.5, 1.0, 1.5, 2.0 s
    future_seq = [(gt_boxes + np.array([[5.0 * (k + 1), 0, 0, 0, 0, 0, 0]], dtype=np.float32), gt_names) for k in range(4)]
    dyn_gt_hit, dyn_gt_clr = check_trajectory_dynamic_box_collision(traj, future_seq)
    assert dyn_gt_hit is False
    assert dyn_gt_clr > 4.0


def test_sanitize_degenerate_boxes_and_velocity_spikes():
    # Box 0: degenerate zero-size vanished placeholder; Box 1: valid box with vanished-track velocity spike (120 m/s)
    gt_boxes = np.array(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-50.0, 5.0, 0.0, 4.5, 2.0, 1.6, 0.0],
        ],
        dtype=np.float32,
    )
    gt_vels = np.array([[0.0, 0.0, 0.0], [120.0, -10.0, 0.0]], dtype=np.float32)
    dyn_obs = extract_dynamic_obstacles(gt_boxes, gt_vels, ["vehicle", "vehicle"])
    # Box 0 dropped; Box 1 out of front range (< -10 m), check directly via cv collision on front box
    assert dyn_obs.shape == (0, 7)
    front_boxes = np.array([[15.0, 0.0, 0.0, 4.5, 2.0, 1.6, 0.0]], dtype=np.float32)
    front_vels = np.array([[-120.0, 0.0, 0.0]], dtype=np.float32)
    dyn_front = extract_dynamic_obstacles(front_boxes, front_vels, ["vehicle"])
    assert dyn_front.shape == (1, 7)
    assert np.allclose(dyn_front[0, 5:7], [0.0, 0.0])
