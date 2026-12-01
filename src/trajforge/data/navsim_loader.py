from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

from typing import TYPE_CHECKING

import numpy as np

from ..config import TrajForgeConfig

if TYPE_CHECKING:
    import torch


def _quat_to_yaw(quat_wxyz: np.ndarray) -> float:
    """Extract planar yaw (rad) from a [w, x, y, z] quaternion without external deps."""
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def _wrap_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def global_poses_to_ego_frame(
    origin_pose: tuple[float, float, float],
    future_global_poses: np.ndarray,
) -> np.ndarray:
    """Transform global SE(2) poses ``[T, 3]`` into ego frame defined by ``origin_pose``."""
    ox, oy, oyaw = origin_pose
    c, s = float(np.cos(-oyaw)), float(np.sin(-oyaw))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    delta_xy = future_global_poses[:, :2].astype(np.float64) - np.array([ox, oy], dtype=np.float64)
    local_xy = delta_xy @ rot.T
    local_yaw = _wrap_pi(future_global_poses[:, 2].astype(np.float64) - oyaw)
    return np.concatenate([local_xy, local_yaw[:, None]], axis=-1).astype(np.float32)


def preprocess_multiview_frame(
    frame: dict,
    sensor_blobs_dir: Path,
    config: TrajForgeConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[np.ndarray]]:
    """Reproduce SparseDriveV2 test-mode preprocessing without nuplan-devkit or OpenCV.

    Returns:
        - ``imgs``: ``[1, 3, 3, 256, 512]`` float32 normalized RGB tensor.
        - ``status_feature``: ``[1, 8]`` float32 ``[driving_command(4), vx, vy, ax, ay]``.
        - ``projection_mat``: ``[1, 3, 4, 4]`` float32 post-resize/crop lidar2img matrices.
        - ``image_wh``: ``[1, 3, 2]`` float32 ``(width, height)`` per view.
        - ``raw_rgb_resized``: list of 3 uint8 ``[256, 512, 3]`` images for visualization.
    """
    import torch
    from PIL import Image

    cam_keys = ("CAM_L0", "CAM_F0", "CAM_R0")
    f_h, f_w = config.image_height, config.image_width
    img_mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(1, 1, 3)
    img_std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(1, 1, 3)

    norm_imgs: list[np.ndarray] = []
    vis_imgs: list[np.ndarray] = []
    proj_mats: list[np.ndarray] = []
    wh_list: list[list[float]] = []

    for cam_key in cam_keys:
        cam_info = frame["cams"][cam_key]
        img_path = sensor_blobs_dir / cam_info["data_path"]
        pil_img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = pil_img.size

        # Exact SparseDriveFeatureBuilder test-mode resize & bottom-aligned center crop
        resize = max(f_h / float(orig_h), f_w / float(orig_w))
        new_w, new_h = int(orig_w * resize), int(orig_h * resize)
        crop_h = int(new_h) - f_h
        crop_w = int(max(0, new_w - f_w) / 2)
        crop_box = (crop_w, crop_h, crop_w + f_w, crop_h + f_h)

        pil_proc = pil_img.resize((new_w, new_h)).crop(crop_box)
        rgb_u8 = np.asarray(pil_proc, dtype=np.uint8)
        vis_imgs.append(rgb_u8)

        rgb_norm = (rgb_u8.astype(np.float32) - img_mean) / img_std
        norm_imgs.append(np.ascontiguousarray(rgb_norm.transpose(2, 0, 1)))  # [3, fH, fW]

        # Build lidar2img = viewpad @ lidar2cam_rt.T (matches sparsedrive_features.py)
        s2l_r = np.asarray(cam_info["sensor2lidar_rotation"], dtype=np.float64)
        s2l_t = np.asarray(cam_info["sensor2lidar_translation"], dtype=np.float64)
        l2c_r = np.linalg.inv(s2l_r)
        l2c_t = s2l_t @ l2c_r.T
        l2c_rt = np.eye(4, dtype=np.float64)
        l2c_rt[:3, :3] = l2c_r.T
        l2c_rt[3, :3] = -l2c_t

        intrinsic = np.asarray(cam_info["cam_intrinsic"], dtype=np.float64)
        viewpad = np.eye(4, dtype=np.float64)
        viewpad[: intrinsic.shape[0], : intrinsic.shape[1]] = intrinsic
        lidar2img = viewpad @ l2c_rt.T

        # Apply resize & crop affine matrix to lidar2img
        aug_mat = np.eye(4, dtype=np.float64)
        aug_mat[0, 0] = resize
        aug_mat[1, 1] = resize
        aug_mat[0, 2] = -crop_w
        aug_mat[1, 2] = -crop_h
        lidar2img_aug = aug_mat @ lidar2img

        proj_mats.append(lidar2img_aug.astype(np.float32))
        wh_list.append([float(f_w), float(f_h)])

    ego_dyn = np.asarray(frame["ego_dynamic_state"], dtype=np.float32)
    drv_cmd = np.asarray(frame["driving_command"], dtype=np.float32)
    status = np.concatenate([drv_cmd[:4], ego_dyn[:4]], axis=0).astype(np.float32)

    imgs_t = torch.from_numpy(np.stack(norm_imgs, axis=0)).unsqueeze(0)  # [1, 3, 3, H, W]
    status_t = torch.from_numpy(status).unsqueeze(0)  # [1, 8]
    proj_t = torch.from_numpy(np.stack(proj_mats, axis=0)).unsqueeze(0)  # [1, 3, 4, 4]
    wh_t = torch.tensor(wh_list, dtype=torch.float32).unsqueeze(0)  # [1, 3, 2]
    return imgs_t, status_t, proj_t, wh_t, vis_imgs


@dataclass
class NavsimSceneSample:
    """Self-contained real driving scene sample extracted from NAVSIM pickle logs."""

    scene_id: str
    map_location: str
    frame_idx: int
    imgs: torch.Tensor  # [1, 3, 3, 256, 512]
    status_feature: torch.Tensor  # [1, 8]
    projection_mat: torch.Tensor  # [1, 3, 4, 4]
    image_wh: torch.Tensor  # [1, 3, 2]
    ego_speed: float
    gt_boxes: np.ndarray  # [N, 7] (x, y, z, l, w, h, yaw) in ego frame
    gt_names: list[str]
    gt_future_traj: np.ndarray | None  # [T_gt, 3] in ego frame (4 steps @ 0.5s for frame 0)
    gt_velocities: np.ndarray | None = None  # [N, 3] (vx, vy, vz) in ego frame
    gt_future_boxes: list[tuple[np.ndarray, list[str]]] | None = None  # Future GT boxes transformed to frame-0 ego
    vis_rgb_views: list[np.ndarray] | None = None

    @property
    def inputs_tuple(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (self.imgs, self.status_feature, self.projection_mat, self.image_wh)


def transform_boxes_between_ego_frames(
    src_ego_pose: tuple[float, float, float],
    dst_ego_pose: tuple[float, float, float],
    src_boxes: np.ndarray,
) -> np.ndarray:
    """Transform ``[N, 7]`` 3D boxes from ``src_ego_pose`` into ``dst_ego_pose``."""
    if src_boxes.size == 0:
        return np.zeros((0, 7), dtype=np.float32)
    sx, sy, syaw = src_ego_pose
    dx, dy, dyaw = dst_ego_pose
    cs, ss = float(np.cos(syaw)), float(np.sin(syaw))
    rot_s = np.array([[cs, -ss], [ss, cs]], dtype=np.float64)
    cd, sd = float(np.cos(-dyaw)), float(np.sin(-dyaw))
    rot_d_inv = np.array([[cd, -sd], [sd, cd]], dtype=np.float64)

    out = src_boxes.astype(np.float64).copy()
    global_xy = out[:, :2] @ rot_s.T + np.array([sx, sy], dtype=np.float64)
    out[:, :2] = (global_xy - np.array([dx, dy], dtype=np.float64)) @ rot_d_inv.T
    out[:, 6] = _wrap_pi(out[:, 6] + syaw - dyaw)
    return out.astype(np.float32)


def sanitize_box_annotations(
    gt_boxes: np.ndarray,
    gt_names: list[str],
    gt_velocities: np.ndarray | None = None,
    min_dim_m: float = 0.1,
    max_speed_mps: float = 30.0,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Filter degenerate zero-size boxes and zero out non-physical velocity spikes.

    OpenScene / NAVSIM pickle logs occasionally retain ``(0, 0)`` vanished-track
    placeholder boxes whose finite-difference velocity spikes above 35–160 m/s.
    """
    if gt_boxes.size == 0:
        return (
            np.zeros((0, 7), dtype=np.float32),
            [],
            np.zeros((0, 3), dtype=np.float32),
        )
    boxes = np.asarray(gt_boxes, dtype=np.float32)
    vels = (
        np.nan_to_num(np.asarray(gt_velocities, dtype=np.float32), nan=0.0)
        if gt_velocities is not None
        else np.zeros((len(boxes), 3), dtype=np.float32)
    )
    valid = (boxes[:, 3] > min_dim_m) & (boxes[:, 4] > min_dim_m)
    boxes = boxes[valid]
    names = [gt_names[i] if i < len(gt_names) else "vehicle" for i, keep in enumerate(valid) if keep]
    vels = vels[valid] if len(vels) == len(valid) else np.zeros((len(boxes), 3), dtype=np.float32)
    if len(vels) > 0:
        speeds = np.hypot(vels[:, 0], vels[:, 1])
        vels[speeds > float(max_speed_mps)] = 0.0
    return boxes, names, vels


def load_navsim_warmup_dataset(
    dataset_root: str | Path,
    config: TrajForgeConfig | None = None,
    frame_index: int = 0,
    max_scenes: int | None = None,
    keep_vis_images: bool = False,
) -> list[NavsimSceneSample]:
    """Load real scenes from NAVSIM v2 ``warmup_two_stage`` (or OpenScene logs + sensor_blobs).

    Using ``frame_index=0`` provides 4 future ground-truth ego frames (2.0 s @ 0.5 s)
    within each 5-frame scene clip for computing real human-driving ADE/FDE alongside
    3D GT bounding-box collision checks.
    """
    cfg = config or TrajForgeConfig()
    root = Path(dataset_root)
    if (root / "warmup_two_stage").is_dir():
        root = root / "warmup_two_stage"
    meta_dir = root / "openscene_meta_datas"
    sensor_dir = root / "sensor_blobs"
    if not meta_dir.is_dir() or not sensor_dir.is_dir():
        raise FileNotFoundError(f"Expected openscene_meta_datas and sensor_blobs under {root}")

    pkl_files = sorted(meta_dir.glob("*.pkl"))
    if max_scenes is not None:
        pkl_files = pkl_files[:max_scenes]

    samples: list[NavsimSceneSample] = []
    for pkl_path in pkl_files:
        with open(pkl_path, "rb") as f:
            frames = pickle.load(f)
        if not isinstance(frames, list) or len(frames) <= frame_index:
            continue

        curr = frames[frame_index]
        imgs, status, proj, wh, vis_imgs = preprocess_multiview_frame(curr, sensor_dir, cfg)
        ego_speed = float(np.linalg.norm(np.asarray(curr["ego_dynamic_state"][:2], dtype=np.float64)))

        # Extract future GT trajectory from remaining frames in the scene clip
        gt_future: np.ndarray | None = None
        gt_future_boxes: list[tuple[np.ndarray, list[str]]] = []
        if len(frames) > frame_index + 1:
            ox, oy = float(curr["ego2global_translation"][0]), float(curr["ego2global_translation"][1])
            oyaw = _quat_to_yaw(np.asarray(curr["ego2global_rotation"], dtype=np.float64))
            origin_pose = (ox, oy, oyaw)
            fut_list = []
            for fut_fr in frames[frame_index + 1 :]:
                fx, fy = float(fut_fr["ego2global_translation"][0]), float(fut_fr["ego2global_translation"][1])
                fyaw = _quat_to_yaw(np.asarray(fut_fr["ego2global_rotation"], dtype=np.float64))
                fut_list.append([fx, fy, fyaw])
                fut_anns = fut_fr.get("anns", {})
                f_boxes_raw = np.asarray(fut_anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32)
                f_names = [str(n) for n in fut_anns.get("gt_names", [])]
                f_boxes_clean, f_names_clean, _ = sanitize_box_annotations(f_boxes_raw, f_names)
                f_boxes_ego0 = transform_boxes_between_ego_frames((fx, fy, fyaw), origin_pose, f_boxes_clean)
                gt_future_boxes.append((f_boxes_ego0, f_names_clean))
            gt_future = global_poses_to_ego_frame(origin_pose, np.asarray(fut_list, dtype=np.float64))

        anns = curr.get("anns", {})
        gt_boxes, gt_names, gt_velocities = sanitize_box_annotations(
            np.asarray(anns.get("gt_boxes", np.zeros((0, 7))), dtype=np.float32),
            [str(n) for n in anns.get("gt_names", [])],
            anns.get("gt_velocity_3d"),
        )

        samples.append(
            NavsimSceneSample(
                scene_id=pkl_path.stem,
                map_location=str(curr.get("map_location", "unknown")),
                frame_idx=frame_index,
                imgs=imgs,
                status_feature=status,
                projection_mat=proj,
                image_wh=wh,
                ego_speed=ego_speed,
                gt_boxes=gt_boxes,
                gt_names=gt_names,
                gt_future_traj=gt_future,
                gt_velocities=gt_velocities,
                gt_future_boxes=gt_future_boxes if gt_future_boxes else None,
                vis_rgb_views=vis_imgs if keep_vis_images else None,
            )
        )
    return samples


def sample_obstacle_clearance_points(
    gt_boxes: np.ndarray,
    gt_names: list[str],
    max_range_m: float = 45.0,
) -> np.ndarray:
    """Convert 3D GT obstacle boxes into 2D footprint perimeter points for SafetyGuard."""
    if gt_boxes.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts: list[np.ndarray] = []
    for idx, box in enumerate(gt_boxes):
        name = gt_names[idx] if idx < len(gt_names) else "vehicle"
        if name not in ("vehicle", "pedestrian", "bicycle", "generic_object", "traffic_cone", "barrier"):
            continue
        cx, cy, _, length, width, _, yaw = [float(v) for v in box[:7]]
        if cx < -4.0 or cx > max_range_m or abs(cy) > 20.0:
            continue
        hl, hw = 0.5 * length, 0.5 * width
        local_pts = np.array(
            [
                [0.0, 0.0],
                [hl, hw],
                [hl, -hw],
                [-hl, hw],
                [-hl, -hw],
                [hl, 0.0],
                [-hl, 0.0],
            ],
            dtype=np.float64,
        )
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]], dtype=np.float64)
        world_pts = local_pts @ rot.T + np.array([cx, cy], dtype=np.float64)
        pts.append(world_pts.astype(np.float32))
    if not pts:
        return np.zeros((0, 2), dtype=np.float32)
    return np.concatenate(pts, axis=0)


_OBSTACLE_CLASSES = ("vehicle", "pedestrian", "bicycle", "generic_object", "traffic_cone", "barrier")
_COLLISION_CLASSES = ("vehicle", "pedestrian", "bicycle", "barrier", "traffic_cone")


def extract_dynamic_obstacles(
    gt_boxes: np.ndarray,
    gt_velocities: np.ndarray | None,
    gt_names: list[str],
    max_range_m: float = 55.0,
    max_speed_mps: float = 30.0,
) -> np.ndarray:
    """Build ``[M, 7]`` ``(cx, cy, length, width, yaw, vx, vy)`` dynamic obstacle array in ego frame."""
    if gt_boxes.size == 0:
        return np.zeros((0, 7), dtype=np.float32)
    gt_boxes, gt_names, vels = sanitize_box_annotations(gt_boxes, gt_names, gt_velocities, max_speed_mps=max_speed_mps)
    rows: list[list[float]] = []
    for idx, box in enumerate(gt_boxes):
        name = gt_names[idx] if idx < len(gt_names) else "vehicle"
        if name not in _OBSTACLE_CLASSES:
            continue
        cx, cy, _, length, width, _, yaw = [float(v) for v in box[:7]]
        if cx < -10.0 or cx > max_range_m or abs(cy) > 25.0:
            continue
        vx = float(vels[idx, 0]) if idx < len(vels) else 0.0
        vy = float(vels[idx, 1]) if idx < len(vels) else 0.0
        rows.append([cx, cy, length, width, yaw, vx, vy])
    if not rows:
        return np.zeros((0, 7), dtype=np.float32)
    return np.asarray(rows, dtype=np.float32)


def check_trajectory_box_collision(
    trajectory: np.ndarray,
    gt_boxes: np.ndarray,
    gt_names: list[str],
    ego_length: float = 4.6,
    ego_width: float = 1.9,
    horizon_steps: int | None = None,
) -> tuple[bool, float]:
    """Check whether ego poses along ``trajectory [T, 3]`` collide with nearby 3D GT boxes.

    Uses a 3-circle ego vehicle footprint approximation (front, center, rear discs)
    tested against oriented bounding boxes in ego coordinates.
    """
    if gt_boxes.size == 0:
        return False, 99.0

    traj = trajectory[:horizon_steps] if horizon_steps is not None else trajectory
    ego_radius = 0.5 * ego_width
    disc_offsets = (-0.32 * ego_length, 0.0, 0.32 * ego_length)

    min_clearance = 99.0
    collided = False
    for idx, box in enumerate(gt_boxes):
        name = gt_names[idx] if idx < len(gt_names) else "vehicle"
        if name not in _COLLISION_CLASSES:
            continue
        bx, by, _, bl, bw, _, byaw = [float(v) for v in box[:7]]
        if bl <= 0.1 or bw <= 0.1:
            continue
        if bx < -5.0 or bx > 60.0 or abs(by) > 25.0:
            continue
        hl, hw = 0.5 * bl, 0.5 * bw
        cb, sb = float(np.cos(-byaw)), float(np.sin(-byaw))

        for pose in traj:
            px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
            cp, sp = float(np.cos(pyaw)), float(np.sin(pyaw))
            for off in disc_offsets:
                dx = px + off * cp - bx
                dy = py + off * sp - by
                # Transform disc center into obstacle box local frame
                lx = dx * cb - dy * sb
                ly = dx * sb + dy * cb
                qx = max(abs(lx) - hl, 0.0)
                qy = max(abs(ly) - hw, 0.0)
                dist = float(np.hypot(qx, qy)) - ego_radius
                if dist < min_clearance:
                    min_clearance = dist
                if dist <= 0.0:
                    collided = True
    return collided, float(min_clearance)


def _pose_vs_boxes_min_clearance(
    pose: np.ndarray,
    gt_boxes: np.ndarray,
    gt_names: list[str],
    ego_length: float = 4.6,
    ego_width: float = 1.9,
) -> float:
    if gt_boxes.size == 0:
        return 99.0
    ego_radius = 0.5 * ego_width
    disc_offsets = (-0.32 * ego_length, 0.0, 0.32 * ego_length)
    px, py, pyaw = float(pose[0]), float(pose[1]), float(pose[2])
    cp, sp = float(np.cos(pyaw)), float(np.sin(pyaw))
    min_clr = 99.0
    for idx, box in enumerate(gt_boxes):
        name = gt_names[idx] if idx < len(gt_names) else "vehicle"
        if name not in _COLLISION_CLASSES:
            continue
        bx, by, _, bl, bw, _, byaw = [float(v) for v in box[:7]]
        if bl <= 0.1 or bw <= 0.1:
            continue
        if bx < -10.0 or bx > 75.0 or abs(by) > 30.0:
            continue
        hl, hw = 0.5 * bl, 0.5 * bw
        cb, sb = float(np.cos(-byaw)), float(np.sin(-byaw))
        for off in disc_offsets:
            dx = px + off * cp - bx
            dy = py + off * sp - by
            lx = dx * cb - dy * sb
            ly = dx * sb + dy * cb
            qx = max(abs(lx) - hl, 0.0)
            qy = max(abs(ly) - hw, 0.0)
            dist = float(np.hypot(qx, qy)) - ego_radius
            if dist < min_clr:
                min_clr = dist
    return float(min_clr)


def check_trajectory_dynamic_box_collision(
    trajectory: np.ndarray,
    future_boxes_seq: list[tuple[np.ndarray, list[str]]],
    ego_length: float = 4.6,
    ego_width: float = 1.9,
) -> tuple[bool, float]:
    """Evaluate exact time-matched collision against real future GT 3D boxes at each step."""
    steps = min(len(trajectory), len(future_boxes_seq))
    if steps == 0:
        return False, 99.0
    min_clr = 99.0
    for k in range(steps):
        boxes_k, names_k = future_boxes_seq[k]
        clr = _pose_vs_boxes_min_clearance(trajectory[k], boxes_k, names_k, ego_length, ego_width)
        if clr < min_clr:
            min_clr = clr
    return bool(min_clr <= 0.0), float(min_clr)


def check_trajectory_cv_box_collision(
    trajectory: np.ndarray,
    gt_boxes: np.ndarray,
    gt_velocities: np.ndarray | None,
    gt_names: list[str],
    dt: float = 0.5,
    ego_length: float = 4.6,
    ego_width: float = 1.9,
    horizon_steps: int | None = None,
) -> tuple[bool, float]:
    """Evaluate time-matched collision against constant-velocity extrapolated 3D boxes."""
    if gt_boxes.size == 0:
        return False, 99.0
    traj = trajectory[:horizon_steps] if horizon_steps is not None else trajectory
    boxes_clean, names_clean, vels = sanitize_box_annotations(gt_boxes, gt_names, gt_velocities)
    if boxes_clean.size == 0:
        return False, 99.0
    min_clr = 99.0
    for k, pose in enumerate(traj):
        t = (k + 1) * float(dt)
        shifted = boxes_clean.copy()
        shifted[:, 0] = shifted[:, 0] + vels[:, 0] * t
        shifted[:, 1] = shifted[:, 1] + vels[:, 1] * t
        clr = _pose_vs_boxes_min_clearance(pose, shifted, names_clean, ego_length, ego_width)
        if clr < min_clr:
            min_clr = clr
    return bool(min_clr <= 0.0), float(min_clr)
