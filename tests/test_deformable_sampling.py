import pytest

torch = pytest.importorskip("torch")

from trajforge.ops.deformable_sampling import (  # noqa: E402
    deformable_aggregation_reference,
    deformable_sample_and_aggregate,
)


def test_deformable_sample_parity_with_cuda_reference():
    torch.manual_seed(7)
    bs, num_cams, embed_dims, num_levels, num_pts, num_groups = 2, 3, 32, 4, 15, 4
    shapes = [(32, 64), (16, 32), (8, 16), (4, 8)]
    feature_maps = [
        torch.randn(bs, num_cams, embed_dims, h, w, dtype=torch.float32) for h, w in shapes
    ]

    # Include interior points, exact 0.0 / 1.0 boundary points, and out-of-bounds coordinates
    points_2d = torch.rand(bs, num_pts, num_cams, 2, dtype=torch.float32) * 1.2 - 0.1
    points_2d[0, 0, 0] = torch.tensor([0.0, 0.5])
    points_2d[0, 1, 1] = torch.tensor([0.5, 1.0])
    points_2d[1, 2, 2] = torch.tensor([0.25, 0.75])

    weights = torch.softmax(
        torch.randn(bs, num_pts, num_cams, num_levels, num_groups, dtype=torch.float32),
        dim=2,
    )

    actual = deformable_sample_and_aggregate(feature_maps, points_2d, weights)
    expected = deformable_aggregation_reference(feature_maps, points_2d, weights)

    assert actual.shape == (bs, num_pts, embed_dims)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
