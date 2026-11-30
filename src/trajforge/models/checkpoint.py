from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .decoder import TrajForgePlanner


def remap_upstream_state_dict(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Strip PyTorch Lightning ``agent._sparsedrive_model.`` prefixes from SparseDriveV2 checkpoints."""
    remapped: Dict[str, torch.Tensor] = {}
    prefixes = ("agent._sparsedrive_model.", "_sparsedrive_model.", "agent.")
    for key, val in raw_state_dict.items():
        clean_key = key
        for prefix in prefixes:
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix) :]
                break
        remapped[clean_key] = val
    return remapped


def load_upstream_sparsedrive_v2(
    planner: TrajForgePlanner,
    ckpt_path: str | Path,
    vocab_dir: str | Path | None = None,
    strict: bool = True,
    map_location: str = "cpu",
) -> Tuple[list[str], list[str]]:
    """Load a public SparseDriveV2 checkpoint (and optional k-means anchors) into ``TrajForgePlanner``."""
    payload = torch.load(str(ckpt_path), map_location=map_location)
    raw_sd = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    clean_sd = remap_upstream_state_dict(raw_sd)

    if vocab_dir is not None:
        vdir = Path(vocab_dir)
        path_file = vdir / "path_1024.npy"
        vel_file = vdir / "velocity_256.npy"
        traj_file = vdir / "trajectory_1024_256.npz"
        if path_file.exists():
            clean_sd["_trajectory_head.path_vocab"] = torch.from_numpy(np.load(path_file)).float()
        if vel_file.exists():
            clean_sd["_trajectory_head.vel_vocab"] = torch.from_numpy(np.load(vel_file)).float()
        if traj_file.exists():
            npz = np.load(traj_file)
            clean_sd["_trajectory_head.traj_vocab"] = torch.from_numpy(npz["trajectory"]).float()
            clean_sd["_trajectory_head.traj_mask"] = torch.from_numpy(npz["trajectory_mask"]).float()

    incompatible = planner.load_state_dict(clean_sd, strict=strict)
    return list(incompatible.missing_keys), list(incompatible.unexpected_keys)
