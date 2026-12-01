from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch


def _create_calibrator_class(algorithm: str):
    import tensorrt as trt

    base_cls = (
        trt.IInt8MinMaxCalibrator
        if algorithm.lower() == "minmax"
        else trt.IInt8EntropyCalibrator2
    )

    class _PyTorchTensorInt8Calibrator(base_cls):
        """Zero-pycuda TensorRT INT8 calibrator backed directly by PyTorch CUDA tensors."""

        def __init__(
            self,
            samples: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
            cache_file: str | Path | None = None,
            device: str = "cuda:0",
        ):
            super().__init__()
            if len(samples) == 0:
                raise ValueError("INT8 calibration requires at least one input sample.")
            self.samples = list(samples)
            self.cache_file = Path(cache_file) if cache_file is not None else None
            self.device = torch.device(device)
            self.batch_size = int(self.samples[0][0].shape[0])
            self.index = 0
            self._input_names = ("imgs", "status_feature", "projection_mat", "image_wh")
            # Pre-allocate persistent CUDA device buffers so pointers stay valid during calibration
            self._buffers = {
                name: tensor.detach().to(device=self.device, dtype=torch.float32).contiguous().clone()
                for name, tensor in zip(self._input_names, self.samples[0])
            }

        def get_batch_size(self) -> int:
            return self.batch_size

        def get_batch(self, names: list[str]) -> list[int] | None:
            if self.index >= len(self.samples):
                return None
            sample = self.samples[self.index]
            self.index += 1
            for name, tensor in zip(self._input_names, sample):
                self._buffers[name].copy_(tensor.detach().to(device=self.device, dtype=torch.float32).contiguous())
            torch.cuda.synchronize(self.device)
            return [int(self._buffers[name].data_ptr()) for name in names]

        def read_calibration_cache(self):
            if self.cache_file is not None and self.cache_file.exists():
                return self.cache_file.read_bytes()
            return None

        def write_calibration_cache(self, cache) -> None:
            if self.cache_file is not None:
                self.cache_file.parent.mkdir(parents=True, exist_ok=True)
                self.cache_file.write_bytes(bytes(cache))

    return _PyTorchTensorInt8Calibrator


def make_int8_calibrator(
    samples: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    cache_file: str | Path | None = None,
    algorithm: str = "entropy",
    device: str = "cuda:0",
):
    """Create a PyTorch-backed TensorRT INT8 calibrator (``entropy`` or ``minmax``)."""
    cls = _create_calibrator_class(algorithm)
    return cls(samples=samples, cache_file=cache_file, device=device)
