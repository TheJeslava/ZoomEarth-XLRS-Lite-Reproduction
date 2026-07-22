#!/usr/bin/env python3
"""Download the exact public XLRS-Bench-lite files used by this reproduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPOSITORY = "initiacms/XLRS-Bench-lite"
REVISION = "e540ee2aa745ce9a83784ae76541ddb7f79f03ac"
FILES = [
    "dataset_dict.json",
    "train/dataset_info.json",
    "train/state.json",
    *[f"train/data-{index:05d}-of-00074.arrow" for index in range(74)],
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    output_dir = args.output_dir or root / "data" / "XLRS-Bench-lite"
    output_dir = output_dir if output_dir.is_absolute() else root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPOSITORY,
        repo_type="dataset",
        revision=REVISION,
        local_dir=output_dir,
        allow_patterns=FILES,
        max_workers=args.workers,
        endpoint=args.endpoint,
        local_files_only=args.local_files_only,
        local_dir_use_symlinks=False,
    )
    missing = [name for name in FILES if not (output_dir / name).is_file()]
    if missing:
        raise RuntimeError(f"download incomplete; missing {len(missing)} files: {missing[:3]}")
    print(f"Downloaded {REPOSITORY}@{REVISION} to {output_dir.relative_to(root)}")
    print("Run bash run_scripts/verify_assets.sh for the repository-pinned SHA256 check.")


if __name__ == "__main__":
    main()
