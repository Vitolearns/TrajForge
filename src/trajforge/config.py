from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass
class TrajForgeConfig:
    """Configuration for the factorized end-to-end trajectory planner.

    Defaults match SparseDriveV2 (ECCV 2026) NAVSIM v2 checkpoint dimensions so
    pretrained weights can be loaded with ``strict=True`` after key remapping.
    """

    # Trajectory horizon: 8 future poses @ 0.5 s = 4.0 s
    num_poses: int = 8
    step_interval_sec: float = 0.5

    # Transformer & embedding dimensions
    d_model: int = 256
    d_ffn: int = 1024
    num_head: int = 8
    dropout: float = 0.0

    # Multi-view backbone & FPN
    image_architecture: str = "resnet34"
    backbone_weights_path: str | None = None
    use_timm_backbone: bool = True
    with_img_neck: bool = True
    num_levels: int = 4

    # Factorized vocabulary dimensions: 1024 paths x 256 velocity profiles
    path_anchor_path: str | None = None
    velocity_anchor_path: str | None = None
    trajectory_anchor_path: str | None = None
    mode_path: int = 1024
    len_path: int = 50
    path_interval: float = 1.0
    mode_vel: int = 256
    len_vel_seq: int = 8

    # Coarse-to-fine decoder
    decoder_num_layers: int = 2
    path_filter_num: Tuple[int, ...] = (128, 20)
    velocity_filter_num: Tuple[int, ...] = (64, 10)

    # 3D keypoint projection & deformable sampling
    fix_height: Tuple[float, ...] = (0.0, -0.25, -0.5, 0.25, 0.5)
    num_learnable_pts: int = 2

    # EPDMS metric heads (NAVSIM v2)
    dataset_version: str = "v2"
    metrics: Tuple[str, ...] = (
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "driving_direction_compliance",
        "traffic_light_compliance",
        "time_to_collision_within_bound",
        "ego_progress",
        "lane_keeping",
        "history_comfort",
    )

    # Camera inputs
    cams: Tuple[str, ...] = ("cam_l0", "cam_f0", "cam_r0")
    image_height: int = 256
    image_width: int = 512

    @property
    def num_cams(self) -> int:
        return len(self.cams)

    @property
    def fine_num_paths(self) -> int:
        return self.path_filter_num[-1]

    @property
    def fine_num_velocities(self) -> int:
        return self.velocity_filter_num[-1]

    @property
    def num_fine_candidates(self) -> int:
        return self.fine_num_paths * self.fine_num_velocities


@dataclass
class SafetyConfig:
    """Thresholds and weights for explicit kinematic & risk safety gating."""

    dt: float = 0.5

    # Learned sub-score probability floors (applied to sigmoid(metric_logits))
    min_no_collision_prob: float = 0.55
    min_drivable_area_prob: float = 0.60
    min_direction_prob: float = 0.50
    min_traffic_light_prob: float = 0.50
    min_ttc_prob: float = 0.40

    # Physical kinematic & comfort bounds
    max_speed_mps: float = 22.0
    max_accel_mps2: float = 4.5
    max_decel_mps2: float = 6.0
    max_lat_accel_mps2: float = 4.5
    max_jerk_mps3: float = 8.0

    # Soft re-ranking penalties & temporal hysteresis
    kinematic_roughness_weight: float = 0.15
    hysteresis_weight: float = 0.20

    # Receding-horizon dynamic constant-velocity 3D obstacle avoidance (ego 3-circle vs. OBB)
    ego_length_m: float = 4.6
    ego_width_m: float = 1.9
    dynamic_obstacle_clearance_m: float = 0.15
    dynamic_horizon_steps: int = 4  # 2.0 s near-horizon hard CV gate
    dynamic_soft_horizon_steps: int = 8  # 4.0 s far-horizon soft CV risk penalty
    dynamic_soft_clearance_margin_m: float = 0.50
    dynamic_soft_penalty_weight: float = 1.5
    dynamic_substeps: int = 2
    max_obstacle_speed_mps: float = 30.0

    # Deterministic emergency fallback parameters
    fallback_decel_mps2: float = 4.5
