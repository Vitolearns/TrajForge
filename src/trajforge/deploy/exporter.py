from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from ..config import TrajForgeConfig
from ..models.decoder import TrajForgePlanner


@dataclass
class ExportReport:
    onnx_path: str
    opset_version: int
    input_shapes: Dict[str, Tuple[int, ...]]
    output_shapes: Dict[str, Tuple[int, ...]]
    max_abs_diff_traj: float
    max_abs_diff_scores: float
    top1_agreement: bool


def build_dummy_inputs(
    config: TrajForgeConfig,
    batch_size: int = 1,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create deterministic dummy inputs matching static ONNX/TensorRT tensor signatures."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    imgs = torch.randn(
        batch_size, config.num_cams, 3, config.image_height, config.image_width, generator=gen
    ).to(device=device, dtype=dtype)
    status = torch.randn(batch_size, 8, generator=gen).to(device=device, dtype=dtype)

    # Realistic pinhole-like projection matrices so 3D keypoints project inside image bounds
    proj = torch.zeros(batch_size, config.num_cams, 4, 4, dtype=torch.float32)
    fx, fy = 260.0, 260.0
    cx, cy = config.image_width * 0.5, config.image_height * 0.5
    for c in range(config.num_cams):
        yaw = (c - 1) * 0.55  # left, front, right
        cos_y, sin_y = float(np.cos(yaw)), float(np.sin(yaw))
        # Map ego (x forward, y left, z up) -> camera (x right, y down, z forward)
        r_cam = torch.tensor(
            [
                [-sin_y, -cos_y, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.5],
                [cos_y, -sin_y, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        k_mat = torch.tensor(
            [
                [fx, 0.0, cx, 0.0],
                [0.0, fy, cy, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
        )
        proj[:, c] = k_mat @ r_cam

    proj = proj.to(device=device, dtype=dtype)
    image_wh = torch.tensor(
        [[[float(config.image_width), float(config.image_height)]] * config.num_cams] * batch_size,
        device=device,
        dtype=dtype,
    )
    return imgs, status, proj, image_wh


def export_planner_onnx(
    planner: TrajForgePlanner,
    onnx_path: str | Path,
    batch_size: int = 1,
    opset_version: int = 17,
    verify_ort: bool = True,
) -> ExportReport:
    """Export ``TrajForgePlanner`` to static-shape ONNX and verify numerical parity via ORT."""
    out_path = Path(onnx_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    planner_cpu = planner.eval().to("cpu", dtype=torch.float32)
    inputs = build_dummy_inputs(planner_cpu.config, batch_size=batch_size, device="cpu", dtype=torch.float32)

    with torch.no_grad():
        pt_outs = planner_cpu(*inputs)

    input_names = ["imgs", "status_feature", "projection_mat", "image_wh"]
    output_names = ["selected_trajectory", "candidate_trajectories", "metric_logits", "traj_scores"]

    torch.onnx.export(
        planner_cpu,
        inputs,
        str(out_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamo=False,
    )

    max_diff_traj = 0.0
    max_diff_scores = 0.0
    top1_agree = True

    if verify_ort:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_feed = {name: tensor.numpy() for name, tensor in zip(input_names, inputs)}
        ort_outs = sess.run(output_names, ort_feed)

        pt_traj = pt_outs[0].numpy()
        pt_scores = pt_outs[3].numpy()
        ort_traj = ort_outs[0]
        ort_scores = ort_outs[3]

        max_diff_traj = float(np.max(np.abs(pt_traj - ort_traj)))
        max_diff_scores = float(np.max(np.abs(pt_scores - ort_scores)))
        top1_agree = bool(np.array_equal(np.argmax(pt_scores, axis=-1), np.argmax(ort_scores, axis=-1)))

    return ExportReport(
        onnx_path=str(out_path),
        opset_version=opset_version,
        input_shapes={n: tuple(t.shape) for n, t in zip(input_names, inputs)},
        output_shapes={n: tuple(t.shape) for n, t in zip(output_names, pt_outs)},
        max_abs_diff_traj=max_diff_traj,
        max_abs_diff_scores=max_diff_scores,
        top1_agreement=top1_agree,
    )
