#!/usr/bin/env python3
"""Download the public ZoomEarth-3B files at the exact tested revision."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


REPOSITORY = "HappyBug/ZoomEarth-3B"
REVISION = "5fea01439638d26a33f5e7c038739a74196264a4"
FILES = [
    "added_tokens.json",
    "chat_template.json",
    "config.json",
    "generation_config.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    target = args.output_dir or root / "checkpoints" / "ZoomEarth-3B"
    target = target if target.is_absolute() else root / target
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPOSITORY,
        revision=REVISION,
        local_dir=target,
        allow_patterns=FILES,
        max_workers=args.workers,
        endpoint=args.endpoint,
        local_files_only=args.local_files_only,
        local_dir_use_symlinks=False,
    )
    print(f"Downloaded {REPOSITORY}@{REVISION} to {target.relative_to(root)}")


if __name__ == "__main__":
    main()
