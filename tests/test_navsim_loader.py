import numpy as np

from trajforge.data.navsim_loader import (
    check_trajectory_box_collision,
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
