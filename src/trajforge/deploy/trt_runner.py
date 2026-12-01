from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class LatencySummary:
    backend: str
    precision: str
    batch_size: int
    warmup_iters: int
    benchmark_iters: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    throughput_hz: float


def build_trt_engine(
    onnx_path: str | Path,
    engine_path: str | Path,
    fp16: bool = True,
    int8: bool = False,
    calibrator=None,
    fp16_keep_sensitive_fp32: bool = False,
    int8_keep_decoder_fp16: bool = False,
    workspace_mb: int = 4096,
) -> Path:
    """Compile an ONNX model into a serialized TensorRT 10 engine.

    Supported precision strategies:
    - FP32: ``fp16=False, int8=False``
    - FP16 (pure): ``fp16=True, int8=False``
    - FP16 (sensitive FP32-guarded): ``fp16=True, fp16_keep_sensitive_fp32=True``
    - INT8 PTQ (pure): ``fp16=True, int8=True, calibrator=..., int8_keep_decoder_fp16=False``
    - INT8 PTQ (mixed sensitivity fallback): ``fp16=True, int8=True, calibrator=..., int8_keep_decoder_fp16=True``
      Quantizes ResNet-34 + FPN visual backbone & coarse projections in INT8 while keeping
      geometry-sensitive deformable sampling, attention normalization, and EPDMS metric heads in FP16/FP32.
    """
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    onnx_bytes = Path(onnx_path).read_bytes()
    if not parser.parse(onnx_bytes):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"ONNX parse failed: {errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    if int8:
        if not builder.platform_has_fast_int8:
            raise RuntimeError("INT8 is not supported on this GPU platform.")
        if calibrator is None:
            raise ValueError("INT8 engine build requires a calibrator instance.")
        config.set_flag(trt.BuilderFlag.INT8)
        config.int8_calibrator = calibrator

    if (fp16 and fp16_keep_sensitive_fp32) or (int8 and int8_keep_decoder_fp16):
        config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)

    if fp16 and fp16_keep_sensitive_fp32 and not int8:
        sensitive_types = {
            trt.LayerType.SOFTMAX,
            trt.LayerType.REDUCE,
            trt.LayerType.NORMALIZATION,
            trt.LayerType.GRID_SAMPLE,
            trt.LayerType.TOPK,
        }
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            lname = (layer.name or "").lower()
            is_div = (
                layer.type == trt.LayerType.ELEMENTWISE
                and getattr(layer, "op", None) == trt.ElementWiseOperation.DIV
            )
            has_float_in = any(
                layer.get_input(k) is not None and layer.get_input(k).dtype in (trt.float32, trt.float16)
                for k in range(layer.num_inputs)
            )
            if has_float_in and (layer.type in sensitive_types or is_div or "metric_heads" in lname):
                layer.precision = trt.float32
                for out_idx in range(layer.num_outputs):
                    out_tensor = layer.get_output(out_idx)
                    if out_tensor is not None and out_tensor.dtype == trt.float32:
                        layer.set_output_type(out_idx, trt.float32)

    if int8 and int8_keep_decoder_fp16:
        # Keep ResNet-34 + FPN backbone in INT8; protect geometric projection, deformable sampling,
        # fine trajectory attention, and EPDMS metric heads in FP16/FP32 to preserve Top-1 ranking.
        protected_substrings = (
            "p_deform_model",
            "t_deform_model",
            "metric_heads",
            "path_mlp",
            "vel_mlp",
            "traj_mlp",
            "path_pos_embed",
            "vel_pos_embed",
            "_status_encoding",
        )
        protected_types = {
            trt.LayerType.SOFTMAX,
            trt.LayerType.NORMALIZATION,
            trt.LayerType.GRID_SAMPLE,
            trt.LayerType.TOPK,
        }
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.SHAPE:
                continue
            lname = (layer.name or "").lower()
            has_float_in = any(
                layer.get_input(k) is not None and layer.get_input(k).dtype in (trt.float32, trt.float16)
                for k in range(layer.num_inputs)
            )
            has_float_out = any(
                layer.get_output(k) is not None and layer.get_output(k).dtype in (trt.float32, trt.float16)
                for k in range(layer.num_outputs)
            )
            if not (has_float_in and has_float_out):
                continue
            if "metric_heads" in lname:
                layer.precision = trt.float32
                for out_idx in range(layer.num_outputs):
                    out_tensor = layer.get_output(out_idx)
                    if out_tensor is not None and out_tensor.dtype == trt.float32:
                        layer.set_output_type(out_idx, trt.float32)
            elif layer.type in protected_types or any(sub in lname for sub in protected_substrings):
                layer.precision = trt.float16

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT build_serialized_network returned None")

    out = Path(engine_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(serialized))
    return out


class TensorRTPlannerEngine:
    """Zero-copy PyTorch CUDA tensor execution wrapper for a serialized TensorRT 10 engine."""

    def __init__(self, engine_path: str | Path, device: str = "cuda:0"):
        import tensorrt as trt

        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device)
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self.context = self.engine.create_execution_context()

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self.output_buffers: dict[str, torch.Tensor] = {}

        for idx in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(idx)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))
            trt_dtype = self.engine.get_tensor_dtype(name)
            pt_dtype = self._trt_to_torch_dtype(trt_dtype)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)
                self.output_buffers[name] = torch.empty(shape, dtype=pt_dtype, device=self.device)

    @staticmethod
    def _trt_to_torch_dtype(trt_dtype) -> torch.dtype:
        import tensorrt as trt

        mapping = {
            trt.float32: torch.float32,
            trt.float16: torch.float16,
            trt.int32: torch.int32,
            trt.int64: torch.int64,
            trt.bool: torch.bool,
        }
        return mapping.get(trt_dtype, torch.float32)

    def infer(
        self,
        imgs: torch.Tensor,
        status_feature: torch.Tensor,
        projection_mat: torch.Tensor,
        image_wh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feed = {
            "imgs": imgs.contiguous(),
            "status_feature": status_feature.contiguous(),
            "projection_mat": projection_mat.contiguous(),
            "image_wh": image_wh.contiguous(),
        }
        for name in self.input_names:
            self.context.set_tensor_address(name, int(feed[name].data_ptr()))
        for name in self.output_names:
            self.context.set_tensor_address(name, int(self.output_buffers[name].data_ptr()))

        ok = self.context.execute_async_v3(self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 failed")

        return (
            self.output_buffers["selected_trajectory"],
            self.output_buffers["candidate_trajectories"],
            self.output_buffers["metric_logits"],
            self.output_buffers["traj_scores"],
        )

    def synchronize(self) -> None:
        self.stream.synchronize()


def benchmark_cuda_callable(
    fn,
    backend: str,
    precision: str,
    batch_size: int = 1,
    warmup_iters: int = 30,
    benchmark_iters: int = 200,
    stream: torch.cuda.Stream | None = None,
) -> LatencySummary:
    """Measure accurate CUDA event latency percentiles for a GPU callable."""
    for _ in range(warmup_iters):
        fn()
    if stream is not None:
        stream.synchronize()
    else:
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    for _ in range(benchmark_iters):
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        if stream is not None:
            start_ev.record(stream)
            fn()
            end_ev.record(stream)
            stream.synchronize()
        else:
            start_ev.record()
            fn()
            end_ev.record()
            torch.cuda.synchronize()
        latencies_ms.append(float(start_ev.elapsed_time(end_ev)))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return LatencySummary(
        backend=backend,
        precision=precision,
        batch_size=batch_size,
        warmup_iters=warmup_iters,
        benchmark_iters=benchmark_iters,
        mean_ms=mean_ms,
        p50_ms=float(np.percentile(arr, 50)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        throughput_hz=float(1000.0 / max(mean_ms, 1e-6)),
    )
