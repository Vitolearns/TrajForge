from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from trajforge.config import SafetyConfig, TrajForgeConfig
from trajforge.deploy.exporter import build_dummy_inputs, export_planner_onnx
from trajforge.deploy.trt_runner import (
    TensorRTPlannerEngine,
    benchmark_cuda_callable,
    build_trt_engine,
)
from trajforge.models.checkpoint import load_upstream_sparsedrive_v2
from trajforge.models.decoder import TrajForgePlanner
from trajforge.safety.guard import SafetyGuard
from trajforge.sim.latency_loop import (
    KinematicCutInEnv,
    LatencyClosedLoopWrapper,
    LatencyProfile,
)


def resolve_anchor_files(asset_dir: Path) -> Dict[str, str]:
    found: Dict[str, str] = {}
    for target, key in [
        ("path_1024.npy", "path_anchor_path"),
        ("velocity_256.npy", "velocity_anchor_path"),
        ("trajectory_1024_256.npz", "trajectory_anchor_path"),
    ]:
        matches = list(asset_dir.rglob(target))
        if matches:
            found[key] = str(matches[0])
    return found


def profile_pytorch_stages(planner: TrajForgePlanner, inputs, iters: int = 100) -> Dict[str, float]:
    imgs, status, proj, image_wh = inputs
    planner.eval()

    with torch.no_grad():
        for _ in range(20):
            _ = planner(imgs, status, proj, image_wh)
    torch.cuda.synchronize()

    bkb_ms, dec_ms = [], []
    with torch.no_grad():
        for _ in range(iters):
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e2 = torch.cuda.Event(enable_timing=True)

            e0.record()
            status_enc = planner._status_encoding(status)
            fmaps = planner._backbone(imgs)
            e1.record()
            _ = planner._trajectory_head(fmaps, proj, image_wh, status_enc)
            e2.record()
            torch.cuda.synchronize()

            bkb_ms.append(float(e0.elapsed_time(e1)))
            dec_ms.append(float(e1.elapsed_time(e2)))

    return {
        "backbone_fpn_mean_ms": float(np.mean(bkb_ms)),
        "factorized_decoder_mean_ms": float(np.mean(dec_ms)),
    }


def evaluate_multi_seed_parity(
    ref_outputs: List[tuple[torch.Tensor, torch.Tensor]],
    eval_fn,
    eval_inputs: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    sync_fn,
) -> Dict[str, float | int]:
    nan_count = 0
    top1_matches = 0
    l2_drifts: List[float] = []
    max_score_diffs: List[float] = []

    for (ref_traj, ref_scores), inp in zip(ref_outputs, eval_inputs):
        out_traj, _, _, out_scores = eval_fn(*inp)
        sync_fn()
        out_traj_f = out_traj.float()
        out_scores_f = out_scores.float()
        nan_count += int(torch.isnan(out_traj_f).sum().item() + torch.isnan(out_scores_f).sum().item())
        if int(ref_scores.argmax(dim=1).item()) == int(out_scores_f.argmax(dim=1).item()):
            top1_matches += 1
        # Mean L2 displacement (meters) across 8 future (x, y) waypoints
        l2_m = float(torch.linalg.norm(ref_traj[0, :, :2] - out_traj_f[0, :, :2], dim=-1).mean().item())
        l2_drifts.append(l2_m)
        max_score_diffs.append(float(torch.max(torch.abs(ref_scores - out_scores_f)).item()))

    n = len(ref_outputs)
    return {
        "num_samples": n,
        "nan_count": nan_count,
        "top1_match_count": top1_matches,
        "top1_match_rate": round(top1_matches / max(n, 1), 4),
        "mean_l2_drift_m": float(np.mean(l2_drifts)),
        "max_l2_drift_m": float(np.max(l2_drifts)),
        "max_abs_score_diff": float(np.max(max_score_diffs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TrajForge PyTorch vs TensorRT on GPU.")
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path.home() / "e2e_assets" / "checkpoints" / "sparsedrive_v2",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=Path.home() / "e2e_assets" / "engines",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/runtime_benchmark.json"),
    )
    parser.add_argument("--iters", type=int, default=150)
    parser.add_argument("--parity-samples", type=int, default=20)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU is required for runtime benchmark."
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Running TrajForge GPU Benchmark on: {gpu_name}")

    anchors = resolve_anchor_files(args.asset_dir)
    cfg = TrajForgeConfig(
        use_timm_backbone=True,
        path_anchor_path=anchors.get("path_anchor_path"),
        velocity_anchor_path=anchors.get("velocity_anchor_path"),
        trajectory_anchor_path=anchors.get("trajectory_anchor_path"),
    )
    planner = TrajForgePlanner(cfg).eval()

    ckpt_matches = list(args.asset_dir.rglob("sparsedrive_navsimv2*.ckpt"))
    ckpt_loaded = None
    if ckpt_matches:
        ckpt_path = ckpt_matches[0]
        missing, unexpected = load_upstream_sparsedrive_v2(planner, ckpt_path, strict=True, map_location="cpu")
        assert len(missing) == 0 and len(unexpected) == 0
        ckpt_loaded = str(ckpt_path.name)
        print(f"Loaded upstream checkpoint strictly: {ckpt_loaded} (0 missing, 0 unexpected)")

    param_count_m = sum(p.numel() for p in planner.parameters()) / 1e6
    print(f"Total parameters: {param_count_m:.2f}M")

    # 1. Export static-shape ONNX & verify ORT parity
    onnx_path = args.build_dir / "trajforge_planner_b1.onnx"
    export_report = export_planner_onnx(planner, onnx_path, batch_size=1, opset_version=17, verify_ort=True)
    print(
        f"ONNX exported ({onnx_path.stat().st_size / (1024**2):.1f} MB) | "
        f"ORT max_traj_diff={export_report.max_abs_diff_traj:.2e}, top1_agree={export_report.top1_agreement}"
    )

    # 2. PyTorch FP32 & AMP FP16 benchmarks + multi-seed reference outputs
    planner_gpu = planner.to("cuda", dtype=torch.float32)
    parity_inputs = [
        build_dummy_inputs(cfg, batch_size=1, device="cuda", dtype=torch.float32, seed=100 + s)
        for s in range(args.parity_samples)
    ]
    inputs_fp32 = parity_inputs[0]

    ref_outputs: List[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for inp in parity_inputs:
            r_traj, _, _, r_scores = planner_gpu(*inp)
            ref_outputs.append((r_traj.clone(), r_scores.clone()))
        ref_traj, ref_cands, ref_logits, ref_scores = planner_gpu(*inputs_fp32)
    torch.cuda.synchronize()

    pt_fp32_sum = benchmark_cuda_callable(
        lambda: planner_gpu(*inputs_fp32),
        backend="PyTorch",
        precision="FP32",
        benchmark_iters=args.iters,
    )
    stage_breakdown = profile_pytorch_stages(planner_gpu, inputs_fp32, iters=min(args.iters, 100))

    def _pt_amp_fp16(*inp):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            return planner_gpu(*inp)

    pt_amp_sum = benchmark_cuda_callable(
        lambda: _pt_amp_fp16(*inputs_fp32),
        backend="PyTorch-AMP",
        precision="FP16",
        benchmark_iters=args.iters,
    )
    pt_amp_parity = evaluate_multi_seed_parity(ref_outputs, _pt_amp_fp16, parity_inputs, torch.cuda.synchronize)
    print(
        f"PyTorch FP32: mean={pt_fp32_sum.mean_ms:.2f} ms ({pt_fp32_sum.throughput_hz:.1f} Hz) | "
        f"AMP FP16: mean={pt_amp_sum.mean_ms:.2f} ms ({pt_amp_sum.throughput_hz:.1f} Hz), "
        f"top1={pt_amp_parity['top1_match_count']}/{args.parity_samples}, nan={pt_amp_parity['nan_count']}"
    )

    # 3. Build & benchmark TensorRT FP32, Pure FP16, and Mixed-Precision FP16 engines
    trt_configs = [
        ("FP32", False, False),
        ("FP16_pure", True, False),
        ("FP16_mixed", True, True),
    ]
    trt_results = {}
    parity_results = {"PyTorch_AMP_FP16": pt_amp_parity}

    for label, use_fp16, keep_fp32 in trt_configs:
        eng_path = args.build_dir / f"trajforge_planner_b1_{label.lower()}.engine"
        print(f"Building TensorRT {label} engine -> {eng_path} ...")
        build_trt_engine(
            onnx_path,
            eng_path,
            fp16=use_fp16,
            fp16_keep_sensitive_fp32=keep_fp32,
            workspace_mb=4096,
        )
        trt_runner = TensorRTPlannerEngine(eng_path, device="cuda:0")

        trt_sum = benchmark_cuda_callable(
            lambda: trt_runner.infer(*inputs_fp32),
            backend="TensorRT",
            precision=label,
            benchmark_iters=args.iters,
            stream=trt_runner.stream,
        )
        trt_results[label] = asdict(trt_sum)

        parity = evaluate_multi_seed_parity(ref_outputs, trt_runner.infer, parity_inputs, trt_runner.synchronize)
        parity["engine_size_mb"] = round(eng_path.stat().st_size / (1024**2), 2)
        parity_results[label] = parity
        print(
            f"TensorRT {label}: mean={trt_sum.mean_ms:.2f} ms ({trt_sum.throughput_hz:.1f} Hz), "
            f"p95={trt_sum.p95_ms:.2f} ms, nan={parity['nan_count']}, "
            f"top1={parity['top1_match_count']}/{args.parity_samples}, "
            f"mean_l2={parity['mean_l2_drift_m']:.4f} m"
        )

    # 4. Closed-loop Latency-in-the-Loop validation using measured PyTorch vs TensorRT FP16 latencies
    guard = SafetyGuard(SafetyConfig(max_decel_mps2=7.0, fallback_decel_mps2=6.0))
    t = np.arange(1, cfg.num_poses + 1, dtype=np.float32) * cfg.step_interval_sec
    speeds = np.array([0.0, 3.0, 6.0, 9.0, 12.0], dtype=np.float32)
    cand_bank = np.zeros((len(speeds), cfg.num_poses, 3), dtype=np.float32)
    cand_bank[:, :, 0] = speeds[:, None] * t[None, :]
    base_logits = np.full((8, len(speeds)), 3.5, dtype=np.float32)
    base_logits[5] = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)

    def cut_in_policy(obs):
        obs_xy = obs["obstacle_ego_xy"]
        active_obs = obs_xy[None, :] if abs(float(obs_xy[1])) < 2.6 else None
        verdict = guard.select(
            cand_bank,
            base_logits,
            ego_speed=float(obs["ego_speed"]),
            obstacle_points=active_obs,
            min_obstacle_clearance_m=4.5,
        )
        return verdict.trajectory

    litl_summary = {}
    for prof_name, lat_ms, drop_p in [
        ("pytorch_fp32_measured", pt_fp32_sum.mean_ms, 0.0),
        ("tensorrt_fp32_measured", trt_results["FP32"]["mean_ms"], 0.0),
        ("tensorrt_fp16_pure_measured", trt_results["FP16_pure"]["mean_ms"], 0.0),
        ("tensorrt_fp16_mixed_measured", trt_results["FP16_mixed"]["mean_ms"], 0.0),
    ]:
        runner = LatencyClosedLoopWrapper(LatencyProfile(name=prof_name, latency_ms=lat_ms, drop_prob=drop_p, seed=7))
        ep = runner.run_episode(KinematicCutInEnv(obs_init_x=12.5), cut_in_policy, duration_s=2.4, control_dt=0.05)
        litl_summary[prof_name] = asdict(ep)

    import tensorrt as trt

    report = {
        "hardware": {
            "gpu": gpu_name,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "tensorrt": trt.__version__,
        },
        "model": {
            "parameters_millions": round(param_count_m, 2),
            "checkpoint": ckpt_loaded,
            "anchors_loaded": sorted(anchors.keys()),
        },
        "onnx_export": asdict(export_report),
        "pytorch_fp32": asdict(pt_fp32_sum),
        "pytorch_amp_fp16": asdict(pt_amp_sum),
        "pytorch_stage_breakdown": stage_breakdown,
        "tensorrt": trt_results,
        "quantization_parity": parity_results,
        "latency_in_the_loop_cut_in": litl_summary,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Benchmark report saved to {args.out_json}")


if __name__ == "__main__":
    main()
