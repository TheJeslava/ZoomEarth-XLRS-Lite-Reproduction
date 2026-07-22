#!/usr/bin/env python3
"""Audit completeness and crop-coordinate invariants of the final JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re


AFFECTED = {
    "Object properties/Object classification",
    "Object properties/Object color",
    "Object properties/Object motion state",
}
EXPECTED_COUNTS = {
    "Complex reasoning/Anomaly Detection and Interpretation": 100,
    "Complex reasoning/Environmental condition reasoning": 100,
    "Complex reasoning/Route planning": 100,
    "Counting/Counting with changing detection": 60,
    "Counting/Counting with complex reasoning": 100,
    "Counting/Overall counting": 60,
    "Counting/Regional counting": 100,
    "Land use classification/Overall Land use classification": 100,
    "Land use classification/Regional Land use classification": 200,
    "Object properties/Object classification": 800,
    "Object properties/Object color": 800,
    "Object properties/Object motion state": 60,
    "Object spatial relationship/Object spatial relationship": 500,
}
REFERENCE = re.compile(
    r"Image resolution:\s*(\d+(?:\.\d+)?)\s*x\s*(\d+(?:\.\d+)?).*?"
    r"Bounding box:\s*\[\s*([\d.+-]+)\s*,\s*([\d.+-]+)\s*,\s*"
    r"([\d.+-]+)\s*,\s*([\d.+-]+)\s*\]",
    re.DOTALL,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=Path("results/zoomearth-xlrs-lite-final.jsonl"),
    )
    args = parser.parse_args()
    with args.path.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    errors: list[str] = []
    positions = [record["dataset_position"] for record in records]
    if sorted(positions) != list(range(3080)):
        errors.append("dataset_position set is not exactly 0..3079")
    counts = {category: 0 for category in EXPECTED_COUNTS}
    affected = 0
    for record in records:
        category = record["category"]
        if category not in counts:
            errors.append(f"unknown category at {record['dataset_position']}: {category}")
            continue
        counts[category] += 1
        if record["status"] != "ok" or record.get("error") is not None:
            errors.append(f"runtime failure at {record['dataset_position']}")
        if category not in AFFECTED:
            continue
        affected += 1
        position = record["dataset_position"]
        if record.get("bbox_source") != "question":
            errors.append(f"non-question bbox at {position}")
        if not record.get("stage2_used"):
            errors.append(f"stage 2 unused at {position}")
        if record.get("stage2_prompt_style") != "reference_crop_local":
            errors.append(f"wrong stage-2 prompt style at {position}")
        if record.get("stage2_bbox_coordinate_space") != "crop_image":
            errors.append(f"wrong stage-2 coordinate space at {position}")
        match = REFERENCE.search(record.get("stage2_question") or "")
        if not match:
            errors.append(f"stage-2 question has no local geometry at {position}")
            continue
        width, height, x1, y1, x2, y2 = map(float, match.groups())
        crop_width, crop_height = record["crop_image_sizes"][0]
        if (width, height) != (crop_width, crop_height):
            errors.append(f"question resolution != crop size at {position}")
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            errors.append(f"local bbox outside crop at {position}")
        original_width, original_height = record["original_image_sizes"][0]
        cx1, cy1, cx2, cy2 = record["crop_boxes_original"][0]
        if not (
            0 <= cx1 < cx2 <= original_width
            and 0 <= cy1 < cy2 <= original_height
        ):
            errors.append(f"original crop outside image at {position}")
    if counts != EXPECTED_COUNTS:
        errors.append(f"category counts differ: {counts}")
    if affected != 1660:
        errors.append(f"expected 1660 affected records, found {affected}")
    summary = {
        "records": len(records),
        "unique_positions": len(set(positions)),
        "categories": len([count for count in counts.values() if count]),
        "affected_records": affected,
        "errors": len(errors),
        "first_errors": errors[:20],
    }
    print(json.dumps(summary, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
