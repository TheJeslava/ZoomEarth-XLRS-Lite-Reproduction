#!/usr/bin/env python3
"""Run counterfactual controls for label leakage in XLRS crop-local prompts."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import re

from accelerate import Accelerator
from datasets import load_from_disk
from PIL import Image
import torch
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from infer_xlrs_lite import (
    clip_bbox_to_image,
    crop_box_for_image,
    extract_answer_payload,
    extract_characters_regex,
    generate,
    make_reference_stage2_prompt,
    map_bbox_between_images,
    normalize_images,
    parse_positions,
    question_with_reference_bbox,
    resize_image,
    xlrs_doc_to_text,
)


def prepare_crop(record: dict, doc: dict) -> tuple[Image.Image, str]:
    image = normalize_images(doc["image"])[0]
    original_bbox = record["bboxes_original"][0]
    crop_box = crop_box_for_image(image, original_bbox, min_size=512)
    raw_crop = image.crop(tuple(crop_box))
    crop = resize_image(raw_crop, max_size=512)[0]
    local_raw_bbox = [
        original_bbox[0] - crop_box[0],
        original_bbox[1] - crop_box[1],
        original_bbox[2] - crop_box[0],
        original_bbox[3] - crop_box[1],
    ]
    local_bbox = map_bbox_between_images(local_raw_bbox, raw_crop, crop)
    local_bbox = clip_bbox_to_image(local_bbox, crop)
    question = question_with_reference_bbox(record["question"], crop, local_bbox)
    return crop, question


def rotate_options(doc: dict, answer: str, shift: int) -> tuple[dict, str]:
    texts = [
        re.sub(r"^\([A-D]\)\s*", "", option)
        for option in doc["multi-choice options"]
    ]
    correct_text = texts[ord(answer) - ord("A")]
    rotated = texts[shift:] + texts[:shift]
    rotated_doc = dict(doc)
    rotated_doc["multi-choice options"] = [
        f"({chr(ord('A') + index)}) {text}"
        for index, text in enumerate(rotated)
    ]
    expected = chr(ord("A") + rotated.index(correct_text))
    return rotated_doc, expected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", required=True)
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()

    dataset = load_from_disk(str(args.data_path))["train"]
    records = {
        record["dataset_position"]: record
        for record in (
            json.loads(line) for line in args.records.open(encoding="utf-8") if line.strip()
        )
    }
    positions = parse_positions(args.positions, len(dataset))
    prepared = {}
    for position in positions:
        doc = dataset[position]
        crop, question = prepare_crop(records[position], doc)
        prepared[position] = (doc, crop, question)

    accelerator = Accelerator(mixed_precision="bf16", project_dir="checkpoints", log_with=[])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(args.model_path), torch_dtype=torch.float16
    )
    model.eval()
    processor = Qwen2_5_VLProcessor.from_pretrained(
        str(args.model_path), trust_remote_code=True, max_pixels=128 * 128 * 28 * 28
    )
    processor.tokenizer.padding_side = "left"
    model.generation_config.temperature = 0.01
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model = accelerator.prepare(model)

    conditions = ["control", "rotated_options", "next_crop", "blank_crop"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", buffering=1) as handle:
        for index, position in enumerate(tqdm(positions, desc="Auditing leakage")):
            record = records[position]
            doc, crop, question = prepared[position]
            for condition in conditions:
                prompt_doc = doc
                prompt_crop = crop
                expected_answer = record["answer"]
                if condition == "rotated_options":
                    shift = position % 3 + 1
                    prompt_doc, expected_answer = rotate_options(
                        doc, record["answer"], shift
                    )
                elif condition == "next_crop":
                    next_position = positions[(index + 1) % len(positions)]
                    wrong_crop = prepared[next_position][1]
                    prompt_crop = wrong_crop.resize(crop.size, Image.BICUBIC)
                elif condition == "blank_crop":
                    prompt_crop = Image.new("RGB", crop.size, (127, 127, 127))

                question_prompt = xlrs_doc_to_text(prompt_doc, question=question)
                prompt = make_reference_stage2_prompt(
                    question_prompt, record["category"]
                )
                generation_seed = args.seed + position
                torch.manual_seed(generation_seed)
                torch.cuda.manual_seed_all(generation_seed)
                output = generate(
                    prompt, [prompt_crop], processor, accelerator, model
                )
                payload = extract_answer_payload(output)
                prediction = extract_characters_regex(
                    payload if payload is not None else output
                )
                result = {
                    "dataset_position": position,
                    "condition": condition,
                    "generation_seed": generation_seed,
                    "original_answer": record["answer"],
                    "expected_answer": expected_answer,
                    "prediction": prediction,
                    "correct": prediction == expected_answer,
                    "prompt": prompt,
                    "output": output,
                }
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
