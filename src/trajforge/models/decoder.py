from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ..config import TrajForgeConfig
from ..ops.deformable_sampling import deformable_sample_and_aggregate
from .backbone import MultiViewBackbone


def _linear_relu_ln(embed_dims: int, in_loops: int, out_loops: int, input_dims: int | None = None) -> List[nn.Module]:
    if input_dims is None:
        input_dims = embed_dims
    layers: List[nn.Module] = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.append(nn.Linear(input_dims, embed_dims))
            layers.append(nn.ReLU(inplace=True))
            input_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers


class SparsePoint3DKeyPointsGenerator(nn.Module):
    """Generates fixed-height + learnable 3D offset keypoints around candidate trajectories."""

    def __init__(
        self,
        embed_dims: int = 256,
        num_sample: int = 20,
        num_learnable_pts: int = 2,
        fix_height: Tuple[float, ...] = (0.0, -0.25, -0.5, 0.25, 0.5),
        ground_height: float = 0.0,
    ):
        super().__init__()
        self.embed_dims = embed_dims
        self.num_sample = num_sample
        self.num_learnable_pts = num_learnable_pts
        self.fix_height_values = tuple(float(h) for h in fix_height)
        self.ground_height = float(ground_height)

        if self.num_learnable_pts > 0:
            self.num_pts = num_sample * len(self.fix_height_values) * num_learnable_pts
            self.learnable_fc = nn.Linear(self.embed_dims, self.num_pts * 2)
        else:
            self.num_pts = num_sample * len(self.fix_height_values)
            self.learnable_fc = None

        self.register_buffer(
            "_height_offset",
            torch.tensor([[0.0, 0.0, h] for h in self.fix_height_values], dtype=torch.float32),
            persistent=False,
        )
        self.init_weight()

    def init_weight(self) -> None:
        if self.learnable_fc is not None:
            nn.init.xavier_uniform_(self.learnable_fc.weight)
            nn.init.constant_(self.learnable_fc.bias, 0.0)

    def forward(self, anchor: torch.Tensor, instance_feature: torch.Tensor) -> torch.Tensor:
        bs, num_anchor, _ = anchor.shape
        num_h = len(self.fix_height_values)
        key_points = anchor.view(bs, num_anchor, self.num_sample, 2)

        if self.learnable_fc is not None:
            offset = self.learnable_fc(instance_feature).reshape(
                bs, num_anchor, self.num_sample, num_h, self.num_learnable_pts, 2
            )
            key_points = offset + key_points[:, :, :, None, None, :]
        else:
            key_points = key_points[:, :, :, None, None, :]

        z_coord = key_points.new_full(key_points.shape[:-1] + (1,), fill_value=self.ground_height)
        key_points = torch.cat([key_points, z_coord], dim=-1)
        key_points = key_points + self._height_offset[None, None, None, :, None, :].to(dtype=key_points.dtype)
        return key_points.flatten(2, 4)  # [B, num_anchor, num_pts, 3]


class DeformableFeatureAggregation(nn.Module):
    """Projects 3D trajectory keypoints into camera views and aggregates multi-scale features."""

    def __init__(
        self,
        config: TrajForgeConfig,
        embed_dims: int = 256,
        num_groups: int = 8,
        num_levels: int = 4,
        num_cams: int = 3,
        num_pts: int = 50,
        use_camera_embed: bool = True,
        filter_outlier: bool = True,
    ):
        super().__init__()
        if embed_dims % num_groups != 0:
            raise ValueError(f"embed_dims ({embed_dims}) must be divisible by num_groups ({num_groups})")

        self.embed_dims = embed_dims
        self.num_groups = num_groups
        self.group_dims = embed_dims // num_groups
        self.num_levels = num_levels
        self.num_cams = num_cams
        self.filter_outlier = filter_outlier

        self.kps_generator = SparsePoint3DKeyPointsGenerator(
            embed_dims=embed_dims,
            num_sample=num_pts,
            num_learnable_pts=config.num_learnable_pts,
            fix_height=config.fix_height,
            ground_height=0.0,
        )
        self.num_pts = self.kps_generator.num_pts
        self.output_proj = nn.Linear(embed_dims, embed_dims)

        if use_camera_embed:
            self.camera_encoder = nn.Sequential(*_linear_relu_ln(embed_dims, 1, 2, 12))
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_levels * self.num_pts)
        else:
            self.camera_encoder = None
            self.weights_fc = nn.Linear(embed_dims, num_groups * num_cams * num_levels * self.num_pts)

        self.init_weight()

    def init_weight(self) -> None:
        nn.init.constant_(self.weights_fc.weight, 0.0)
        nn.init.constant_(self.weights_fc.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    @staticmethod
    def project_points(
        key_points: torch.Tensor,
        projection_mat: torch.Tensor,
        image_wh: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        ones = torch.ones_like(key_points[..., :1])
        pts_extend = torch.cat([key_points, ones], dim=-1)  # [B, A, P, 4]
        # projection_mat: [B, C, 4, 4] -> [B, C, 1, 1, 4, 4] @ [B, 1, A, P, 4, 1]
        points_2d = torch.matmul(
            projection_mat[:, :, None, None], pts_extend[:, None, ..., None]
        ).squeeze(-1)  # [B, C, A, P, 4]
        depth = points_2d[..., 2:3]
        valid_depth = depth > 1e-4
        safe_depth = torch.where(valid_depth, depth, torch.ones_like(depth))
        points_2d = points_2d[..., :2] / safe_depth
        mask = valid_depth.squeeze(-1) & (points_2d[..., 0] > 0.0) & (points_2d[..., 1] > 0.0)
        if image_wh is not None:
            points_2d = points_2d / image_wh[:, :, None, None]
            mask = mask & (points_2d[..., 0] < 1.0) & (points_2d[..., 1] < 1.0)
        # Sanitize out-of-bounds/behind-camera coordinates so FP16 GridSample never sees +/-Inf
        points_2d = torch.where(mask.unsqueeze(-1), points_2d, torch.zeros_like(points_2d))
        return points_2d, mask

    def _get_weights(
        self,
        instance_feature: torch.Tensor,
        projection_mat: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        bs, num_anchor = instance_feature.shape[:2]
        feature = instance_feature
        if self.camera_encoder is not None:
            cam_embed = self.camera_encoder(projection_mat[:, :, :3].reshape(bs, self.num_cams, -1))
            feature = feature[:, :, None] + cam_embed[:, None]

        weights = self.weights_fc(feature)
        if self.filter_outlier:
            # mask: [B, C, A, P] -> [B, A, C, 1, P, 1]
            mask_expanded = mask.permute(0, 2, 1, 3)[..., None, :, None]
            weights = weights.reshape(
                bs, num_anchor, self.num_cams, self.num_levels, self.num_pts, self.num_groups
            )
            any_valid = mask_expanded.sum(dim=2, keepdim=True) != 0
            weights = weights.masked_fill((~mask_expanded) & any_valid, -1e4)

        weights = (
            weights.reshape(bs, num_anchor, -1, self.num_groups)
            .softmax(dim=-2)
            .reshape(bs, num_anchor, self.num_cams, self.num_levels, self.num_pts, self.num_groups)
        )
        return weights

    def forward(
        self,
        instance_feature: torch.Tensor,
        anchor: torch.Tensor,
        feature_maps: List[torch.Tensor],
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
    ) -> torch.Tensor:
        bs, num_anchor = instance_feature.shape[:2]
        key_points = self.kps_generator(anchor, instance_feature)  # [B, A, P, 3]
        points_2d, mask = self.project_points(key_points, projection_mat, image_wh)
        weights = self._get_weights(instance_feature, projection_mat, mask)

        # Reshape to [B, A * P, C, 2] and [B, A * P, C, L, G]
        pts_flat = points_2d.permute(0, 2, 3, 1, 4).reshape(bs, num_anchor * self.num_pts, self.num_cams, 2)
        weights_flat = (
            weights.permute(0, 1, 4, 2, 3, 5)
            .contiguous()
            .reshape(bs, num_anchor * self.num_pts, self.num_cams, self.num_levels, self.num_groups)
        )

        sampled = deformable_sample_and_aggregate(feature_maps, pts_flat, weights_flat)
        sampled = sampled.reshape(bs, num_anchor, self.num_pts, self.embed_dims).sum(dim=2)
        return self.output_proj(sampled) + instance_feature


class FactorizedDecoderLayer(nn.Module):
    """Single coarse-to-fine factorized path/velocity/trajectory scoring layer."""

    def __init__(self, config: TrajForgeConfig, decoder_idx: int):
        super().__init__()
        self._config = config
        self.decoder_idx = decoder_idx
        d_model = config.d_model
        d_ffn = config.d_ffn

        # Geometric path branch
        self.p_deform_model = DeformableFeatureAggregation(
            config=config,
            embed_dims=d_model,
            num_groups=8,
            num_levels=config.num_levels,
            num_cams=config.num_cams,
            num_pts=config.len_path,
            use_camera_embed=True,
        )
        self.p_attention = nn.MultiheadAttention(d_model, config.num_head, dropout=config.dropout, batch_first=True)
        self.p_ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_model))
        self.p_norm1 = nn.LayerNorm(d_model)
        self.p_dropout1 = nn.Dropout(0.1)
        self.p_norm2 = nn.LayerNorm(d_model)
        self.p_dropout2 = nn.Dropout(0.1)
        self.path_mlp = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1))

        # Velocity profile branch
        self.v_img_attention = nn.MultiheadAttention(d_model, config.num_head, dropout=config.dropout, batch_first=True)
        self.v_attention = nn.MultiheadAttention(d_model, config.num_head, dropout=config.dropout, batch_first=True)
        self.v_ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_model))
        self.v_norm1 = nn.LayerNorm(d_model)
        self.v_dropout1 = nn.Dropout(0.1)
        self.v_norm2 = nn.LayerNorm(d_model)
        self.v_dropout2 = nn.Dropout(0.1)
        self.vel_mlp = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1))

        # Final composed trajectory scoring & EPDMS sub-metric heads
        self.is_last = decoder_idx == config.decoder_num_layers - 1
        if self.is_last:
            self.t_deform_model = DeformableFeatureAggregation(
                config=config,
                embed_dims=d_model,
                num_groups=8,
                num_levels=config.num_levels,
                num_cams=config.num_cams,
                num_pts=config.num_poses,
                use_camera_embed=True,
            )
            self.t_attention = nn.MultiheadAttention(d_model, config.num_head, dropout=config.dropout, batch_first=True)
            self.t_ffn = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, d_model))
            self.t_norm1 = nn.LayerNorm(d_model)
            self.t_dropout1 = nn.Dropout(0.1)
            self.t_norm2 = nn.LayerNorm(d_model)
            self.t_dropout2 = nn.Dropout(0.1)
            self.traj_mlp = nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1))
            self.metric_heads = nn.ModuleDict(
                {
                    metric: nn.Sequential(nn.Linear(d_model, d_ffn), nn.ReLU(), nn.Linear(d_ffn, 1))
                    for metric in config.metrics
                }
            )

    def forward(
        self,
        path_embed: torch.Tensor,
        vel_embed: torch.Tensor,
        path_vocab: torch.Tensor,
        vel_vocab: torch.Tensor,
        traj_vocab: torch.Tensor,
        traj_mask: torch.Tensor,
        feature_maps: List[torch.Tensor],
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
        status_encoding: torch.Tensor,
    ):
        num_path = path_embed.shape[1]
        num_vel = vel_embed.shape[1]

        img_value = feature_maps[-1].permute(0, 1, 3, 4, 2).flatten(1, 3)

        path_embed = path_embed + status_encoding.unsqueeze(1)
        vel_embed = vel_embed + status_encoding.unsqueeze(1)

        # 1. Path scoring & top-k pruning
        path_vocab_flat = path_vocab[..., :2].flatten(-2)
        path_embed = self.p_deform_model(path_embed, path_vocab_flat, feature_maps, projection_mat, image_wh)
        path_embed = self.p_norm1(path_embed + self.p_dropout1(self.p_attention(path_embed, path_embed, path_embed)[0]))
        path_embed = self.p_norm2(path_embed + self.p_dropout2(self.p_ffn(path_embed)))
        path_scores = self.path_mlp(path_embed).squeeze(-1)

        # 2. Velocity scoring & top-k pruning
        vel_embed = vel_embed + self.v_img_attention(vel_embed, img_value, img_value)[0]
        vel_embed = self.v_norm1(vel_embed + self.v_dropout1(self.v_attention(vel_embed, vel_embed, vel_embed)[0]))
        vel_embed = self.v_norm2(vel_embed + self.v_dropout2(self.v_ffn(vel_embed)))
        vel_scores = self.vel_mlp(vel_embed).squeeze(-1)

        filter_traj_vocab = traj_vocab
        filter_traj_mask = traj_mask

        k_path = self._config.path_filter_num[self.decoder_idx]
        if num_path > k_path:
            _, topk_path_idx = torch.topk(path_scores, k_path, dim=1)
            filter_path_embed = torch.gather(
                path_embed, 1, topk_path_idx.unsqueeze(-1).expand(-1, -1, path_embed.shape[-1])
            )
            filter_path_vocab = torch.gather(
                path_vocab,
                1,
                topk_path_idx[:, :, None, None].expand(-1, -1, path_vocab.shape[-2], path_vocab.shape[-1]),
            )
            filter_traj_vocab = torch.gather(
                filter_traj_vocab,
                1,
                topk_path_idx[:, :, None, None, None].expand(
                    -1, -1, filter_traj_vocab.shape[2], filter_traj_vocab.shape[3], filter_traj_vocab.shape[4]
                ),
            )
            filter_traj_mask = torch.gather(
                filter_traj_mask,
                1,
                topk_path_idx[:, :, None, None].expand(-1, -1, filter_traj_mask.shape[2], filter_traj_mask.shape[3]),
            )
        else:
            filter_path_embed = path_embed
            filter_path_vocab = path_vocab

        k_vel = self._config.velocity_filter_num[self.decoder_idx]
        if num_vel > k_vel:
            _, topk_vel_idx = torch.topk(vel_scores, k_vel, dim=1)
            filter_vel_embed = torch.gather(
                vel_embed, 1, topk_vel_idx.unsqueeze(-1).expand(-1, -1, vel_embed.shape[-1])
            )
            filter_vel_vocab = torch.gather(
                vel_vocab, 1, topk_vel_idx.unsqueeze(-1).expand(-1, -1, vel_vocab.shape[-1])
            )
            filter_traj_vocab = torch.gather(
                filter_traj_vocab,
                2,
                topk_vel_idx[:, None, :, None, None].expand(
                    -1, filter_traj_vocab.shape[1], -1, filter_traj_vocab.shape[3], filter_traj_vocab.shape[4]
                ),
            )
            filter_traj_mask = torch.gather(
                filter_traj_mask,
                2,
                topk_vel_idx[:, None, :, None].expand(
                    -1, filter_traj_mask.shape[1], -1, filter_traj_mask.shape[3]
                ),
            )
        else:
            filter_vel_embed = vel_embed
            filter_vel_vocab = vel_vocab

        if not self.is_last:
            return (
                filter_path_embed,
                filter_vel_embed,
                filter_path_vocab,
                filter_vel_vocab,
                filter_traj_vocab,
                filter_traj_mask,
            ), None

        # 3. Fine-grained composed trajectory scoring (K_path x K_vel = 200 candidates)
        traj_embed = (filter_path_embed.unsqueeze(2) + filter_vel_embed.unsqueeze(1)).flatten(1, 2)
        candidate_trajectories = filter_traj_vocab.flatten(1, 2)  # [B, 200, T, 3]
        traj_anchor_flat = candidate_trajectories[..., :2].flatten(-2)

        traj_embed = self.t_deform_model(traj_embed, traj_anchor_flat, feature_maps, projection_mat, image_wh)
        traj_embed = self.t_norm1(traj_embed + self.t_dropout1(self.t_attention(traj_embed, traj_embed, traj_embed)[0]))
        traj_embed = self.t_norm2(traj_embed + self.t_dropout2(self.t_ffn(traj_embed)))

        metric_logits = torch.stack(
            [self.metric_heads[metric](traj_embed).squeeze(-1) for metric in self._config.metrics],
            dim=1,
        )  # [B, 8, 200]

        probs = torch.sigmoid(metric_logits)
        # Multiplicative safety compliance x weighted comfort/progress composite EPDMS score
        safety_gate = probs[:, 0] * probs[:, 1] * probs[:, 2] * probs[:, 3]
        comfort_progress = 5.0 * probs[:, 4] + 5.0 * probs[:, 5] + 2.0 * probs[:, 6] + 2.0 * probs[:, 7]
        traj_scores = safety_gate * comfort_progress  # [B, 200]

        bs_indices = torch.arange(traj_scores.shape[0], device=traj_scores.device)
        best_indices = traj_scores.argmax(dim=1)
        selected_trajectory = candidate_trajectories[bs_indices, best_indices]  # [B, T, 3]

        return (
            filter_path_embed,
            filter_vel_embed,
            filter_path_vocab,
            filter_vel_vocab,
            filter_traj_vocab,
            filter_traj_mask,
        ), (selected_trajectory, candidate_trajectories, metric_logits, traj_scores)


class FactorizedDecoder(nn.Module):
    def __init__(self, config: TrajForgeConfig):
        super().__init__()
        self.layers = nn.ModuleList(
            [FactorizedDecoderLayer(config=config, decoder_idx=i) for i in range(config.decoder_num_layers)]
        )

    def forward(
        self,
        path_embed: torch.Tensor,
        vel_embed: torch.Tensor,
        path_vocab: torch.Tensor,
        vel_vocab: torch.Tensor,
        traj_vocab: torch.Tensor,
        traj_mask: torch.Tensor,
        feature_maps: List[torch.Tensor],
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
        status_encoding: torch.Tensor,
    ):
        state = (path_embed, vel_embed, path_vocab, vel_vocab, traj_vocab, traj_mask)
        final_out = None
        for layer in self.layers:
            state, out = layer(*state, feature_maps, projection_mat, image_wh, status_encoding)
            if out is not None:
                final_out = out
        assert final_out is not None
        return final_out


class TrajectoryHead(nn.Module):
    def __init__(self, config: TrajForgeConfig):
        super().__init__()
        self._config = config
        d_model = config.d_model
        d_ffn = config.d_ffn

        path_arr = np.load(config.path_anchor_path) if config.path_anchor_path else np.zeros(
            (config.mode_path, config.len_path, 3), dtype=np.float32
        )
        vel_arr = np.load(config.velocity_anchor_path) if config.velocity_anchor_path else np.zeros(
            (config.mode_vel, config.len_vel_seq), dtype=np.float32
        )
        if config.trajectory_anchor_path:
            traj_npz = np.load(config.trajectory_anchor_path)
            traj_arr = traj_npz["trajectory"]
            mask_arr = traj_npz["trajectory_mask"]
        else:
            traj_arr = np.zeros((config.mode_path, config.mode_vel, config.num_poses, 3), dtype=np.float32)
            mask_arr = np.ones((config.mode_path, config.mode_vel, config.num_poses), dtype=np.float32)

        self.path_vocab = nn.Parameter(torch.from_numpy(path_arr).float(), requires_grad=False)
        self.vel_vocab = nn.Parameter(torch.from_numpy(vel_arr).float(), requires_grad=False)
        self.traj_vocab = nn.Parameter(torch.from_numpy(traj_arr).float(), requires_grad=False)
        self.traj_mask = nn.Parameter(torch.from_numpy(mask_arr).float(), requires_grad=False)

        self.path_pos_embed = nn.Sequential(
            nn.Linear(config.len_path * 3, d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn, d_model),
        )
        self.vel_pos_embed = nn.Sequential(
            nn.Linear(config.len_vel_seq, d_ffn),
            nn.ReLU(),
            nn.Linear(d_ffn, d_model),
        )
        self.decoder = FactorizedDecoder(config)

    def forward(
        self,
        feature_maps: List[torch.Tensor],
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
        status_encoding: torch.Tensor,
    ):
        bs = status_encoding.shape[0]
        path_vocab = self.path_vocab.unsqueeze(0).expand(bs, -1, -1, -1)
        vel_vocab = self.vel_vocab.unsqueeze(0).expand(bs, -1, -1)
        traj_vocab = self.traj_vocab.unsqueeze(0).expand(bs, -1, -1, -1, -1)
        traj_mask = self.traj_mask.unsqueeze(0).expand(bs, -1, -1, -1)

        path_embed = self.path_pos_embed(path_vocab.flatten(-2, -1))
        vel_embed = self.vel_pos_embed(vel_vocab)

        return self.decoder(
            path_embed,
            vel_embed,
            path_vocab,
            vel_vocab,
            traj_vocab,
            traj_mask,
            feature_maps,
            projection_mat,
            image_wh,
            status_encoding,
        )


class TrajForgePlanner(nn.Module):
    """Tensor-only, ONNX/TensorRT-ready end-to-end factorized trajectory planner.

    Submodule names (``_backbone``, ``_status_encoding``, ``_trajectory_head``) match
    upstream ``SparseDriveModel`` so pretrained checkpoints load with ``strict=True``.
    """

    def __init__(self, config: TrajForgeConfig | None = None):
        super().__init__()
        self.config = config or TrajForgeConfig()
        self._backbone = MultiViewBackbone(self.config)
        self._status_encoding = nn.Linear(8, self.config.d_model)
        self._trajectory_head = TrajectoryHead(self.config)

    def forward(
        self,
        imgs: torch.Tensor,
        status_feature: torch.Tensor,
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run end-to-end multi-view planning inference.

        Args:
            imgs: ``[B, N_cam, 3, H, W]`` normalized camera images.
            status_feature: ``[B, 8]`` concatenation of ``[driving_command(4), vx, vy, ax, ay]``.
            projection_mat: ``[B, N_cam, 4, 4]`` lidar-to-image projection matrices.
            image_wh: ``[B, N_cam, 2]`` image ``(width, height)`` in pixels.

        Returns:
            Tuple of:
            - ``selected_trajectory``: ``[B, T, 3]`` top-1 raw EPDMS trajectory ``(x, y, heading)``.
            - ``candidate_trajectories``: ``[B, K, T, 3]`` fine-grained candidate set (``K=200``).
            - ``metric_logits``: ``[B, 8, K]`` raw logits for all 8 EPDMS sub-metrics.
            - ``traj_scores``: ``[B, K]`` composite learned EPDMS scores.
        """
        status_encoding = self._status_encoding(status_feature)
        feature_maps = self._backbone(imgs)
        return self._trajectory_head(feature_maps, projection_mat, image_wh, status_encoding)
