import pytest

torch = pytest.importorskip("torch")

from trajforge.config import TrajForgeConfig  # noqa: E402
from trajforge.models.checkpoint import remap_upstream_state_dict  # noqa: E402
from trajforge.models.decoder import TrajForgePlanner  # noqa: E402


def test_planner_forward_shapes_and_checkpoint_remap():
    cfg = TrajForgeConfig(
        use_timm_backbone=False,
        mode_path=32,
        mode_vel=16,
        path_filter_num=(16, 8),
        velocity_filter_num=(8, 4),
    )
    planner = TrajForgePlanner(cfg).eval()

    bs = 2
    imgs = torch.randn(bs, 3, 3, 256, 512)
    status = torch.randn(bs, 8)
    proj = torch.eye(4).view(1, 1, 4, 4).repeat(bs, 3, 1, 1)
    image_wh = torch.tensor([[[512.0, 256.0]] * 3] * bs)

    with torch.no_grad():
        sel_traj, cand_trajs, metric_logits, traj_scores = planner(imgs, status, proj, image_wh)

    assert sel_traj.shape == (bs, 8, 3)
    assert cand_trajs.shape == (bs, 32, 8, 3)
    assert metric_logits.shape == (bs, 8, 32)
    assert traj_scores.shape == (bs, 32)

    # Verify upstream Lightning prefix remapping enables strict=True loading
    prefixed_sd = {f"agent._sparsedrive_model.{k}": v.clone() for k, v in planner.state_dict().items()}
    remapped = remap_upstream_state_dict(prefixed_sd)
    incompatible = planner.load_state_dict(remapped, strict=True)
    assert len(incompatible.missing_keys) == 0
    assert len(incompatible.unexpected_keys) == 0
