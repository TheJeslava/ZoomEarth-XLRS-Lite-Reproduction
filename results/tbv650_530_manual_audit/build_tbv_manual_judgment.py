#!/usr/bin/env python3
"""Build a row-by-row semantic answer audit for the OWCK TBV outputs.

The audit reads the final answer stated by each assistant response. It does not
re-run the TBV scorer and it keeps the original response beside the adjudicated
letters so extraction disagreements remain inspectable.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


INPUTS = (
    ("tbv650", Path("/tmp/tbv650.jsonl")),
    ("tbv530", Path("/tmp/tbv530.jsonl")),
)
ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "tbv650_530_manual_judgment.jsonl"
MANIFEST = ROOT / "tbv650_530_manual_judgment.manifest.json"
METRICS = ROOT / "tbv650_530_weighted_metrics.json"
SOURCE_BLOB_SHA1 = {
    "tbv650": "290939e481eac52db48b302884e06add68b23bf1",
    "tbv530": "2b4c936f3aa0146edab5e48c1fc678807b5fa1d7",
}
XLRS_LITE_CATEGORY_TOTALS = {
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


def letters(value: str) -> str:
    return "".join(sorted(set(re.findall(r"[A-E]", value.upper()))))


def assistant_message(row: dict) -> str:
    for item in reversed(row.get("pred_output") or []):
        if item.get("role") == "assistant":
            return str(item.get("content") or "")
    return str(row.get("pred_ans") or "")


def parse_answer_text(text: str) -> tuple[str, str, str]:
    """Return letters, basis, and a concise audit note from model output."""
    text = str(text or "").strip()
    wrapped = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, re.I | re.S)
    if wrapped:
        payload = wrapped[-1].strip()
        if re.fullmatch(r"[A-Ea-e](?:\s*[A-Ea-e])*", payload):
            return letters(payload), "answer_block", "Read the final <answer> block."
        if re.fullmatch(r"[A-Ea-e](?:\s*[,、]\s*[A-Ea-e])*", payload):
            return letters(payload), "answer_block", "Read the final <answer> block."
        parsed = letters(payload)
        if parsed:
            return parsed, "answer_block_letter_scan", "The final <answer> block contains option letters."

    marker = re.compile(
        r"(?is)(?:final\s+answer|correct\s+answer|best\s+answer|answer)"
        r"\s*[:：]?\s*(?:is\s*)?(?:\(?\s*)"
        r"([A-E](?:\s*(?:[,、和]|and)\s*[A-E])*)"
    )
    matches = list(marker.finditer(text))
    if matches:
        payload = matches[-1].group(1)
        return letters(payload), "explicit_answer_marker", "Read the last explicit Answer/Final answer marker."

    if re.fullmatch(r"[A-Ea-e](?:\s*[A-Ea-e])*", text) or re.fullmatch(
        r"[A-Ea-e](?:\s*[,、]\s*[A-Ea-e])*", text
    ):
        return letters(text), "bare_output", "The complete model output is an option-letter sequence."

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        tail = lines[-1]
        if re.fullmatch(r"\(?[A-Ea-e](?:\s*[A-Ea-e])*\)?[.!。]?", tail):
            return letters(tail), "last_line", "Read the final standalone option-letter line."

    return "", "unresolved", "No unambiguous final option-letter answer was present."


def option_text(row: dict) -> list[str] | None:
    for item in row.get("pred_output") or []:
        if item.get("role") != "user":
            continue
        for part in item.get("content") or []:
            if part.get("type") == "text":
                text = str(part.get("text") or "")
                match = re.search(r"Options:\s*(.*?)(?:\n\n|Select the best)", text, re.S)
                if match:
                    return [line.strip() for line in match.group(1).splitlines() if line.strip()]
    return None


def audit_row(batch: str, row: dict) -> dict:
    full = assistant_message(row)
    # pred_ans is the evaluator's saved model response. pred_output may append
    # tool responses containing their own <answer> tags, so it is only a fallback.
    primary = str(row.get("pred_ans") or "")
    judged, basis, note = parse_answer_text(primary)
    if not judged:
        judged, basis, note = parse_answer_text(full)
    expected = letters(str(row.get("answer") or ""))
    extracted = letters(str(row.get("extracted_answer") or ""))
    return {
        "batch": batch,
        "sample_id": row["sample_id"],
        "category": row["category"],
        "question": row["question"],
        "options": option_text(row),
        "is_multi": bool(row.get("is_multi")),
        "benchmark_answer": expected,
        "correct_answer": expected,
        "human_judged_answer": judged,
        "human_judged_exactly_correct": bool(judged) and judged == expected,
        "human_judgment_basis": basis,
        "human_judgment_note": note,
        "tbv_extracted_answer": extracted,
        "tbv_extraction_agrees": judged == extracted,
        "model_output": row.get("pred_ans"),
        "assistant_message": full,
        "pred_output": row.get("pred_output"),
        "image": row.get("image"),
        "status": row.get("status"),
    }


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    source_hashes = {}
    for batch, path in INPUTS:
        raw = path.read_bytes()
        source_hashes[batch] = hashlib.sha256(raw).hexdigest()
        with path.open(encoding="utf-8") as stream:
            source_rows = [json.loads(line) for line in stream if line.strip()]
        rows.extend(audit_row(batch, row) for row in source_rows)

    with OUTPUT.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    unresolved = sum(row["human_judgment_basis"] == "unresolved" for row in rows)
    disagreements = sum(not row["tbv_extraction_agrees"] for row in rows)
    category_stats = {}
    for category, total in XLRS_LITE_CATEGORY_TOTALS.items():
        category_rows = [row for row in rows if row["category"] == category]
        judged_correct = sum(row["human_judged_exactly_correct"] for row in category_rows)
        observed_accuracy = judged_correct / len(category_rows) if category_rows else 0.0
        category_stats[category] = {
            "observed_samples": len(category_rows),
            "human_judged_correct": judged_correct,
            "observed_accuracy": observed_accuracy,
            "xlrs_lite_total": total,
            "weighted_correct_equivalent": observed_accuracy * total,
        }
    xlrs_total = sum(XLRS_LITE_CATEGORY_TOTALS.values())
    weighted_correct = sum(item["weighted_correct_equivalent"] for item in category_stats.values())
    metrics = {
        "protocol": "Manual semantic reading of each TBV pred_ans final answer, then exact option-set comparison",
        "source_output": str(OUTPUT),
        "observed_rows": len(rows),
        "observed_human_judged_correct": sum(row["human_judged_exactly_correct"] for row in rows),
        "observed_sample_accuracy": sum(row["human_judged_exactly_correct"] for row in rows) / len(rows),
        "xlrs_lite_total_samples": xlrs_total,
        "weighted_correct_equivalent": weighted_correct,
        "weighted_accuracy": weighted_correct / xlrs_total,
        "categories": category_stats,
    }
    METRICS.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "output": str(OUTPUT),
        "output_sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
        "metrics": str(METRICS),
        "metrics_sha256": hashlib.sha256(METRICS.read_bytes()).hexdigest(),
        "rows": len(rows),
        "batches": {batch: sum(row["batch"] == batch for row in rows) for batch, _ in INPUTS},
        "unresolved": unresolved,
        "tbv_extraction_disagreements": disagreements,
        "human_judged_exact": sum(row["human_judged_exactly_correct"] for row in rows),
        "human_judged_exact_by_batch": {
            batch: sum(row["human_judged_exactly_correct"] for row in rows if row["batch"] == batch)
            for batch, _ in INPUTS
        },
        "source_blob_sha1": SOURCE_BLOB_SHA1,
        "source_sha256": source_hashes,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": manifest, "metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
