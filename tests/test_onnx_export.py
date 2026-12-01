import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from trajforge.config import TrajForgeConfig  # noqa: E402
from trajforge.deploy.exporter import export_planner_onnx  # noqa: E402
from trajforge.models.decoder import TrajForgePlanner  # noqa: E402


def test_static_onnx_export_and_ort_parity(tmp_path):
    cfg = TrajForgeConfig(
        use_timm_backbone=False,
        mode_path=32,
        mode_vel=16,
        path_filter_num=(16, 8),
        velocity_filter_num=(8, 4),
    )
    planner = TrajForgePlanner(cfg).eval()
    onnx_file = tmp_path / "trajforge_planner.onnx"

    report = export_planner_onnx(planner, onnx_file, batch_size=1, opset_version=17, verify_ort=True)
    assert onnx_file.exists()
    assert report.top1_agreement is True
    assert report.max_abs_diff_traj < 1e-4
    assert report.max_abs_diff_scores < 1e-4
