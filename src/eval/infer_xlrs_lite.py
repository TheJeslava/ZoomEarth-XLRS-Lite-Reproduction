#!/usr/bin/env python3
"""Run released ZoomEarth weights on the official XLRS-Bench-lite split."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import re
import time
import traceback

from accelerate import Accelerator
from datasets import load_from_disk
from PIL import Image
import torch
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor


Image.MAX_IMAGE_PIXELS = None

DATASET_ID = "initiacms/XLRS-Bench-lite"
DATASET_REVISION = "e540ee2aa745ce9a83784ae76541ddb7f79f03ac"
TASK_PAIRS = [
    "Complex reasoning/Anomaly Detection and Interpretation",
    "Complex reasoning/Environmental condition reasoning",
    "Complex reasoning/Route planning",
    "Counting/Counting with changing detection",
    "Counting/Counting with complex reasoning",
    "Counting/Overall counting",
    "Counting/Regional counting",
    "Land use classification/Overall Land use classification",
    "Land use classification/Regional Land use classification",
    "Object properties/Object classification",
    "Object properties/Object color",
    "Object properties/Object motion state",
    "Object spatial relationship/Object spatial relationship",
]

SYSTEM_PREFIX = """
<|im_start|>system
You are a helpful assistant. <|im_end|>
<|im_start|>user
"""
IMAGE_TOKEN = "<|vision_start|><|image_pad|><|vision_end|>"

# Kept verbatim from the released src/eval/infer.py, including its spelling.
ZOOMEARTH_INSTRUCTION = """
You are an intelligent remote sensing analyst.
Given a natural language question about a satellite image, generate a structured reasoning answer as follows:
1. <think> ... </think>
    - Provide a neutral one-sentence description of the whole image scene.
    - Cropping task: "This question is asking about <short intent>, therefore I need to crop the image to examine the surroundings of the mentioned target."
    - Non-cropping task: "This question is asking about <short intent>, therefore I need to analyze the entire image without cropping."
    - Include:
        * Question Intent: describe the type of question (object category, spatial relation, count, etc.) and needed visual info.
        * Localization Strategy:
            - Cropping: approximate referent object location in natural language (no coordinates).
            - Non-cropping: strategy to detect all relevant objects.      * Reasoning Result:
    - Cropping: output exactly one JSON-formatted bbox for the referent:          [{"bbox_2d": [x_min,y_min,x_max,y_max], "label": "<short description>"}]
    - Non-cropping: summarize how detected objects will be used to produce the count.
2. <think> ... </think> (only when saw the cropped image)
    - Explain how to reason step by step from the referent (or detected objects) to the final answer. 
3. <answer> ... </answer>
    - Your final answer, use a single word or phrase.
Rules: 
    - Always return exactly one <answer> block, for tasks that need cropping, you can provide the bounding box of the object you are intrested, after given the cropped image, you can generate another <think> block to find the answer. 
    - For cropping tasks, also include a bounidng box in <stage_2_reasoning> block 
    - If unsure about localization, make a best guess—never say uncertain.
<|im_end|><|im_start|>assistant
"""


def xlrs_doc_to_text(doc: dict) -> str:
    """Exact prompt construction from lmms-eval's XLRS mcq_utils.py."""
    question = doc["question"]
    option_prompt = "The choices are listed below:\n" + "\n".join(
        doc["multi-choice options"]
    ) + "\n"
    if doc["category"] not in TASK_PAIRS:
        raise ValueError(f"unknown XLRS category: {doc['category']}")
    if doc["category"] == "Land use classification/Overall Land use classification":
        post_prompt = (
            "\nSelect the best answer(s) for the multiple-choice question based on the image. "
            "There may be more than one correct option. Only respond with the letter(s) "
            "corresponding to the correct answer(s) (A, B, C, D), with multiple choices "
            "separated by spaces.The answer(s) is(are):"
        )
    else:
        post_prompt = (
            "\nSelect the best answer for the multiple-choice question based on the image. "
            "Only respond with the letter corresponding to the correct answer (A, B, C, D).\n"
            "The answer is:"
        )
    return question + option_prompt + post_prompt


def extract_characters_regex(text: object) -> str:
    """Official XLRS answer extraction, normalized only for stable JSON output."""
    if isinstance(text, dict) or text is None:
        text = ""
    text = str(text).strip()
    answer_prefixes = [
        "The best answer is",
        "The correct answer is",
        "The answer is",
        "The answer",
        "The best option isThe correct option is",
        "Best answer:Best option:",
    ]
    for answer_prefix in answer_prefixes:
        text = text.replace(answer_prefix, "")
    if not re.search("[ABCDE]", text):
        return ""
    matches = re.findall(r"\(([a-eA-E])\)", text)
    if not matches:
        matches = re.findall(r"(?:^|\s)?([a-eA-E])(?:$|[\s,.])?", text)
    if not matches:
        matches = re.findall(r"[a-eA-E]", text)
    return "" if not matches else "".join(sorted({match.upper() for match in matches}))


def extract_answer(text: str) -> str | None:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, re.DOTALL)
    return match.group(1) if match else None


def extract_bboxes(text: str, scale: float = 1.0) -> list[list[float]]:
    matches = re.findall(r'"bbox_2d"\s*:\s*\[(.*?)\]', text, re.DOTALL)
    bboxes = []
    for match in matches:
        try:
            numbers = [float(value.strip()) * scale for value in match.split(",")]
        except ValueError:
            continue
        if len(numbers) == 4:
            bboxes.append(numbers)
    return bboxes


def resize_image(image: Image.Image, max_size: int) -> tuple[Image.Image, float]:
    """Resize and coordinate-scale logic from the released infer.py."""
    width, height = image.size
    scale = max_size / max(width, height)
    if scale < 1:
        resized = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))), Image.BICUBIC
        )
        image = resized
    return image, 1 / scale


def cut_image(image: Image.Image, bbox: list[float], min_size: int = 512) -> Image.Image:
    """Verbatim geometry of the cropping helper in released infer.py."""
    x1, y1, x2, y2 = map(int, bbox)
    width, height = x2 - x1, y2 - y1
    if width < min_size or height < min_size:
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        new_x1 = center_x - min_size // 2
        new_y1 = center_y - min_size // 2
        new_x2 = new_x1 + min_size
        new_y2 = new_y1 + min_size
        if new_x1 < 0:
            new_x2 += -new_x1
            new_x1 = 0
        if new_y1 < 0:
            new_y2 += -new_y1
            new_y1 = 0
        if new_x2 > image.width:
            new_x1 -= new_x2 - image.width
            new_x2 = image.width
        if new_y2 > image.height:
            new_y1 -= new_y2 - image.height
            new_y2 = image.height
        new_x1 = max(0, new_x1)
        new_y1 = max(0, new_y1)
        new_x2 = min(image.width, new_x1 + min_size)
        new_y2 = min(image.height, new_y1 + min_size)
        return image.crop((int(new_x1), int(new_y1), int(new_x2), int(new_y2)))
    return image.crop((x1, y1, x2, y2))


def make_stage1_prompt(question_prompt: str, image_count: int) -> str:
    return SYSTEM_PREFIX + IMAGE_TOKEN * image_count + question_prompt + ZOOMEARTH_INSTRUCTION


def make_stage2_prompt(stage1_prompt: str, stage1_output: str, crop_count: int) -> str:
    reasoning_prefix = stage1_output.split("<answer>")[0]
    return stage1_prompt + reasoning_prefix + IMAGE_TOKEN * crop_count


def normalize_images(value: object) -> list[Image.Image]:
    images = value if isinstance(value, (list, tuple)) else [value]
    normalized = []
    for image in images:
        if not isinstance(image, Image.Image):
            raise TypeError(f"dataset image decoded as {type(image)!r}, expected PIL.Image")
        normalized.append(image.convert("RGB"))
    if not normalized:
        raise ValueError("sample contains no images")
    return normalized


def generate(
    prompt: str,
    images: list[Image.Image],
    processor: Qwen2_5_VLProcessor,
    accelerator: Accelerator,
    model: torch.nn.Module,
) -> str:
    processor_images: object = images if len(images) == 1 else [images]
    inputs = processor(
        text=[prompt], images=processor_images, return_tensors="pt", padding="longest"
    ).to(accelerator.device)
    with torch.inference_mode():
        generated = accelerator.unwrap_model(model).generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            num_beams=1,
            temperature=0.01,
        )
    input_length = inputs["input_ids"].shape[1]
    return processor.tokenizer.decode(
        generated[0, input_length:], skip_special_tokens=True
    ).strip()


def load_previous(path: Path) -> dict[int, dict]:
    records: dict[int, dict] = {}
    if not path.exists():
        return records
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                records[int(record["dataset_position"])] = record
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {error}") from error
    return records


def score_records(records: list[dict]) -> dict:
    latest = {int(record["dataset_position"]): record for record in records}
    category_stats = {
        category: {"correct": 0, "total": 0, "accuracy": 0.0}
        for category in TASK_PAIRS
    }
    stage1_bbox_failures = 0
    stage2_attempted_samples = 0
    stage2_samples = 0
    error_samples = 0
    multi_image_samples = 0
    correct = 0
    stage1_correct = 0
    fixed_by_stage2 = 0
    harmed_by_stage2 = 0
    for record in latest.values():
        category = record["category"]
        if category not in category_stats:
            raise ValueError(f"unknown category in output: {category}")
        is_correct = set(record.get("prediction", "")) == set(str(record["answer"]))
        category_stats[category]["correct"] += int(is_correct)
        category_stats[category]["total"] += 1
        correct += int(is_correct)
        stage1_is_correct = set(record.get("stage1_prediction", "")) == set(
            str(record["answer"])
        )
        stage1_correct += int(stage1_is_correct)
        fixed_by_stage2 += int(not stage1_is_correct and is_correct)
        harmed_by_stage2 += int(stage1_is_correct and not is_correct)
        stage1_bbox_failures += int(not record.get("bbox_resized"))
        stage2_attempted_samples += int(bool(record.get("stage2_prompt")))
        stage2_samples += int(record.get("stage2_used", False))
        error_samples += int(record.get("status") != "ok")
        multi_image_samples += int(record.get("image_count", 0) > 1)
    for stats in category_stats.values():
        stats["accuracy"] = stats["correct"] / stats["total"] if stats["total"] else 0.0
    total = len(latest)
    macro = sum(stats["accuracy"] for stats in category_stats.values()) / len(TASK_PAIRS)
    return {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "jsonl_record_lines": len(records),
        "duplicate_record_lines": len(records) - len(latest),
        "samples": total,
        "missing_from_full_split": 3080 - total,
        "correct": correct,
        "micro_accuracy": correct / total if total else 0.0,
        "macro_accuracy": macro,
        "stage1_correct": stage1_correct,
        "stage1_micro_accuracy": stage1_correct / total if total else 0.0,
        "fixed_by_stage2": fixed_by_stage2,
        "harmed_by_stage2": harmed_by_stage2,
        "stage1_bbox_failures": stage1_bbox_failures,
        "stage2_attempted_samples": stage2_attempted_samples,
        "stage2_samples": stage2_samples,
        "stage2_empty_output_fallbacks": stage2_attempted_samples - stage2_samples,
        "error_samples": error_samples,
        "multi_image_samples": multi_image_samples,
        "categories": category_stats,
    }


def read_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_metrics(output_path: Path, metrics_path: Path) -> dict:
    metrics = score_records(read_records(output_path))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n")
    return metrics


def run(args: argparse.Namespace) -> None:
    dataset = load_from_disk(str(args.data_path))["train"]
    if len(dataset) != 3080:
        raise RuntimeError(f"expected 3,080 XLRS-lite rows, loaded {len(dataset)}")
    stop = len(dataset) if args.limit is None else min(len(dataset), args.start + args.limit)
    positions = range(args.start, stop)

    previous = load_previous(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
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
    torch_initial_seed = torch.initial_seed()
    torch_cuda_initial_seed = torch.cuda.initial_seed()

    mode = "a" if args.resume and args.output.exists() else "w"
    with args.output.open(mode, encoding="utf-8", buffering=1) as output_handle:
        for position in tqdm(positions, desc="Evaluating XLRS-lite"):
            old_record = previous.get(position)
            if args.resume and old_record and old_record.get("status") == "ok":
                continue
            started = time.monotonic()
            doc = dataset[position]
            base_record = {
                "dataset_position": position,
                "index": doc["index"],
                "path": doc["path"],
                "question": doc["question"],
                "multi_choice_options": doc["multi-choice options"],
                "answer": doc["answer"],
                "category": doc["category"],
                "l2_category": doc["l2-category"],
                "dataset_id": DATASET_ID,
                "dataset_revision": DATASET_REVISION,
                "model_path": str(args.model_path),
                "torch_initial_seed": torch_initial_seed,
                "torch_cuda_initial_seed": torch_cuda_initial_seed,
            }
            try:
                original_images = normalize_images(doc["image"])
                global_images = []
                scales = []
                for image in original_images:
                    resized, scale = resize_image(image, max_size=1024)
                    global_images.append(resized)
                    scales.append(scale)
                question_prompt = xlrs_doc_to_text(doc)
                stage1_prompt = make_stage1_prompt(question_prompt, len(global_images))
                stage1_started = time.monotonic()
                stage1_output = generate(
                    stage1_prompt, global_images, processor, accelerator, model
                )
                stage1_seconds = time.monotonic() - stage1_started
                resized_bboxes = extract_bboxes(stage1_output)
                bbox_resized = resized_bboxes[0] if resized_bboxes else None
                original_bboxes = []
                crop_images = []
                stage2_output = ""
                stage2_seconds = 0.0
                if bbox_resized is not None:
                    for image, scale in zip(original_images, scales):
                        original_bbox = [coordinate * scale for coordinate in bbox_resized]
                        original_bboxes.append(original_bbox)
                        cropped = cut_image(image, original_bbox, min_size=512)
                        cropped, _ = resize_image(cropped, max_size=512)
                        crop_images.append(cropped)
                    stage2_prompt = make_stage2_prompt(
                        stage1_prompt, stage1_output, len(crop_images)
                    )
                    stage2_started = time.monotonic()
                    stage2_output = generate(
                        stage2_prompt,
                        global_images + crop_images,
                        processor,
                        accelerator,
                        model,
                    )
                    stage2_seconds = time.monotonic() - stage2_started
                else:
                    stage2_prompt = ""

                final_output = stage2_output if stage2_output else stage1_output
                stage1_answer = extract_answer(stage1_output)
                stage1_prediction = extract_characters_regex(
                    stage1_answer if stage1_answer is not None else stage1_output
                )
                final_answer = extract_answer(final_output)
                prediction = extract_characters_regex(
                    final_answer if final_answer is not None else final_output
                )
                record = {
                    **base_record,
                    "status": "ok",
                    "error": None,
                    "image_count": len(original_images),
                    "original_image_sizes": [list(image.size) for image in original_images],
                    "global_image_sizes": [list(image.size) for image in global_images],
                    "global_to_original_scales": scales,
                    "question_prompt": question_prompt,
                    "stage1_prompt": stage1_prompt,
                    "stage1_output": stage1_output,
                    "stage1_answer": stage1_answer,
                    "stage1_prediction": stage1_prediction,
                    "stage1_correct": set(stage1_prediction) == set(str(doc["answer"])),
                    "bbox_resized": bbox_resized,
                    "bboxes_original": original_bboxes,
                    "stage2_used": bool(stage2_output),
                    "stage2_prompt": stage2_prompt,
                    "stage2_output": stage2_output,
                    "stage2_answer": extract_answer(stage2_output),
                    "final_answer": final_answer,
                    "prediction": prediction,
                    "correct": set(prediction) == set(str(doc["answer"])),
                    "stage1_seconds": stage1_seconds,
                    "stage2_seconds": stage2_seconds,
                    "total_seconds": time.monotonic() - started,
                }
            except Exception as error:
                record = {
                    **base_record,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(),
                    "image_count": 0,
                    "bbox_resized": None,
                    "stage2_used": False,
                    "prediction": "",
                    "stage1_prediction": "",
                    "correct": False,
                    "total_seconds": time.monotonic() - started,
                }
            output_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            output_handle.flush()
            del doc
            gc.collect()

    metrics = write_metrics(args.output, args.metrics_output)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-path", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics-output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    if not args.score_only and (args.model_path is None or args.data_path is None):
        parser.error("--model-path and --data-path are required unless --score-only is used")
    return args


def main() -> None:
    args = parse_args()
    if args.score_only:
        metrics = write_metrics(args.output, args.metrics_output)
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        run(args)


if __name__ == "__main__":
    main()
