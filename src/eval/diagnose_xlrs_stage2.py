#!/usr/bin/env python3
"""Compare stage-2 prompt structures on existing XLRS inference records."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

from accelerate import Accelerator
from datasets import load_from_disk
import torch
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from infer_xlrs_lite import (
    DATASET_REVISION,
    IMAGE_TOKEN,
    clip_bbox_to_image,
    crop_box_for_image,
    cut_image,
    extract_answer,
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


CROP_CUE = (
    "\nThe following image is a high-resolution crop centered on the exact "
    "reference bounding box. Inspect the object at the center of this crop "
    "and use its visible properties to answer the original question.\n"
)

USER_CROP_CUE = (
    "The image above is a high-resolution crop centered on the exact reference "
    "bounding box. Inspect the object at the center of this crop, then answer "
    "the original multiple-choice question using the required <answer> format."
)


def make_candidate_prompt(record: dict, style: str) -> str:
    reasoning_prefix = record["stage1_output"].split("<answer>")[0]
    if style == "released":
        return record["stage1_prompt"] + reasoning_prefix + IMAGE_TOKEN
    if style == "inline_cue":
        return record["stage1_prompt"] + reasoning_prefix + CROP_CUE + IMAGE_TOKEN
    if style == "user_turn":
        return (
            record["stage1_prompt"]
            + reasoning_prefix
            + "<|im_end|>\n<|im_start|>user\n"
            + IMAGE_TOKEN
            + "\n"
            + USER_CROP_CUE
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
    raise ValueError(f"unknown prompt style: {style}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--positions", required=True)
    parser.add_argument(
        "--styles", default="released,inline_cue,user_turn,crop_local"
    )
    parser.add_argument("--seed", type=int, default=20260721)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset = load_from_disk(str(args.data_path))["train"]
    records = {
        record["dataset_position"]: record
        for record in (
            json.loads(line) for line in args.records.open(encoding="utf-8") if line.strip()
        )
    }
    positions = parse_positions(args.positions, len(dataset))
    styles = [style.strip() for style in args.styles.split(",") if style.strip()]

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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", buffering=1) as handle:
        for position in tqdm(positions, desc="Comparing stage-2 prompts"):
            record = records[position]
            images = normalize_images(dataset[position]["image"])
            global_images = [resize_image(image, max_size=1024)[0] for image in images]
            raw_crop_boxes = [
                crop_box_for_image(image, bbox, min_size=512)
                for image, bbox in zip(images, record["bboxes_original"])
            ]
            raw_crop_images = [
                image.crop(tuple(crop_box))
                for image, crop_box in zip(images, raw_crop_boxes)
            ]
            crop_images = [
                resize_image(image, max_size=512)[0] for image in raw_crop_images
            ]
            for style in styles:
                generation_seed = args.seed + position
                torch.manual_seed(generation_seed)
                torch.cuda.manual_seed_all(generation_seed)
                candidate_images = global_images + crop_images
                if style == "crop_local":
                    if len(crop_images) != 1:
                        raise ValueError("crop-local diagnostic expects one image")
                    crop_box = raw_crop_boxes[0]
                    original_bbox = record["bboxes_original"][0]
                    local_raw_bbox = [
                        original_bbox[0] - crop_box[0],
                        original_bbox[1] - crop_box[1],
                        original_bbox[2] - crop_box[0],
                        original_bbox[3] - crop_box[1],
                    ]
                    local_bbox = map_bbox_between_images(
                        local_raw_bbox, raw_crop_images[0], crop_images[0]
                    )
                    local_bbox = clip_bbox_to_image(local_bbox, crop_images[0])
                    stage2_question = question_with_reference_bbox(
                        record["question"], crop_images[0], local_bbox
                    )
                    question_prompt = xlrs_doc_to_text(
                        dataset[position], question=stage2_question
                    )
                    prompt = make_reference_stage2_prompt(
                        question_prompt, record["category"]
                    )
                    candidate_images = crop_images
                else:
                    prompt = make_candidate_prompt(record, style)
                output = generate(
                    prompt, candidate_images, processor, accelerator, model
                )
                answer = extract_answer(output)
                prediction = extract_characters_regex(
                    answer if answer is not None else output
                )
                result = {
                    "dataset_position": position,
                    "dataset_revision": DATASET_REVISION,
                    "style": style,
                    "generation_seed": generation_seed,
                    "answer": record["answer"],
                    "stage1_prediction": record["stage1_prediction"],
                    "old_stage2_prediction": record["prediction"],
                    "prompt": prompt,
                    "output": output,
                    "prediction": prediction,
                    "correct": set(prediction) == set(str(record["answer"])),
                }
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
