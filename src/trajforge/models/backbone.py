from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TrajForgeConfig


class _FallbackBasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.downsample(x), inplace=True)


class _PureTorchResNet34Stages(nn.Module):
    """Pure-PyTorch ResNet-34 stage extractor when ``timm`` is unavailable."""

    def __init__(self, out_indices: tuple[int, ...] = (1, 2, 3, 4)):
        super().__init__()
        self.out_indices = out_indices
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_stage(64, 64, blocks=3, stride=1)
        self.layer2 = self._make_stage(64, 128, blocks=4, stride=2)
        self.layer3 = self._make_stage(128, 256, blocks=6, stride=2)
        self.layer4 = self._make_stage(256, 512, blocks=3, stride=2)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_FallbackBasicBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_FallbackBasicBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        c1 = self.stem(x)
        f1 = self.layer1(c1)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        feats = {1: f1, 2: f2, 3: f3, 4: f4}
        return [feats[idx] for idx in self.out_indices]


class _PureTorchFPN(nn.Module):
    """ONNX-friendly FPN matching ``torchvision.ops.FeaturePyramidNetwork`` structure."""

    def __init__(self, in_channels_list: List[int], out_channels: int):
        super().__init__()
        self.inner_blocks = nn.ModuleList(
            [nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_list]
        )
        self.layer_blocks = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1) for _ in in_channels_list]
        )

    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        last_inner = self.inner_blocks[-1](features[-1])
        results = [self.layer_blocks[-1](last_inner)]
        for idx in range(len(features) - 2, -1, -1):
            inner_lateral = self.inner_blocks[idx](features[idx])
            feat_shape = inner_lateral.shape[-2:]
            inner_top_down = F.interpolate(last_inner, size=feat_shape, mode="nearest")
            last_inner = inner_lateral + inner_top_down
            results.insert(0, self.layer_blocks[idx](last_inner))
        return results


class MultiViewBackbone(nn.Module):
    """Multi-view ResNet-34 + FPN visual encoder.

    Preserves ``img_backbone`` and ``img_neck`` submodule naming so upstream
    SparseDriveV2 checkpoints map cleanly with ``strict=True``.
    """

    def __init__(self, config: TrajForgeConfig):
        super().__init__()
        self._config = config
        self.embed_dims = config.d_model
        out_indices = (1, 2, 3, 4)[-config.num_levels :]
        in_channels_list = [64, 128, 256, 512][-config.num_levels :]

        self._using_timm = False
        if config.use_timm_backbone:
            try:
                import timm
                from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork

                overlay = {"file": config.backbone_weights_path} if config.backbone_weights_path else None
                self.img_backbone = timm.create_model(
                    config.image_architecture,
                    pretrained=bool(config.backbone_weights_path),
                    features_only=True,
                    pretrained_cfg_overlay=overlay,
                    out_indices=out_indices,
                )
                if config.with_img_neck:
                    self.img_neck = FeaturePyramidNetwork(
                        in_channels_list=in_channels_list,
                        out_channels=self.embed_dims,
                    )
                else:
                    self.img_neck = nn.Conv2d(512, self.embed_dims, kernel_size=3, padding=1)
                self._using_timm = True
            except ImportError:
                self._using_timm = False

        if not self._using_timm:
            self.img_backbone = _PureTorchResNet34Stages(out_indices=out_indices)
            if config.with_img_neck:
                self.img_neck = _PureTorchFPN(in_channels_list=in_channels_list, out_channels=self.embed_dims)
            else:
                self.img_neck = nn.Conv2d(512, self.embed_dims, kernel_size=3, padding=1)

    def forward(self, imgs: torch.Tensor) -> List[torch.Tensor]:
        """Extract multi-scale multi-view feature maps.

        Args:
            imgs: ``[B, N_cam, 3, H, W]`` normalized RGB tensor.

        Returns:
            List of ``L`` tensors, each shaped ``[B, N_cam, C, H_l, W_l]``.
        """
        bs, num_cams = imgs.shape[:2]
        flat_imgs = imgs.flatten(0, 1)
        raw_feats = self.img_backbone(flat_imgs)

        if self._config.with_img_neck:
            if self._using_timm:
                feat_dict = {f"feat_{i}": raw_feats[i] for i in range(len(raw_feats))}
                fpn_feats = list(self.img_neck(feat_dict).values())
            else:
                fpn_feats = self.img_neck(raw_feats)
        else:
            fpn_feats = [self.img_neck(raw_feats[-1])]

        return [
            feat.reshape(bs, num_cams, feat.shape[1], feat.shape[2], feat.shape[3])
            for feat in fpn_feats
        ]
