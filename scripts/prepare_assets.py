from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SparseDriveV2 weights and anchors.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "e2e_assets" / "checkpoints" / "sparsedrive_v2",
        help="Destination directory for downloaded artifacts.",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        default="wenchaosun/SparseDriveV2",
        help="Hugging Face repository ID.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    files = api.list_repo_files(repo_id=args.repo_id, repo_type="model")
    print(f"Found {len(files)} files in {args.repo_id}:")
    for f in files:
        print(" -", f)

    # Download NAVSIM v2 checkpoint and all anchor files
    wanted = [
        f
        for f in files
        if "navsimv2" in f
        or f.endswith(".npy")
        or f.endswith(".npz")
        or "kmeans" in f
    ]
    for rel in wanted:
        print(f"Downloading {rel} ...")
        local_path = hf_hub_download(
            repo_id=args.repo_id,
            filename=rel,
            local_dir=str(args.out_dir),
        )
        print("  Saved to:", local_path)


if __name__ == "__main__":
    main()
