import unittest

from PIL import Image

from infer_xlrs_lite import (
    ANSWER_FORMAT_BY_CATEGORY,
    ANSWER_FORMAT_MULTI_4,
    ANSWER_FORMAT_SINGLE_2,
    ANSWER_FORMAT_SINGLE_4,
    IMAGE_TOKEN,
    TASK_PAIRS,
    answer_format_for_category,
    answer_instruction_for_category,
    answer_format,
    answer_obeys_protocol,
    clip_bbox_to_image,
    crop_box_for_image,
    extract_reference_bbox,
    extract_answer_payload,
    make_reference_stage2_prompt,
    make_stage1_prompt,
    map_bbox_between_images,
    parse_positions,
    question_for_global_image,
    question_with_reference_bbox,
    reference_bbox_for_image,
    xlrs_doc_to_text,
)


class InferXLRSAdapterTests(unittest.TestCase):
    FOUR_CHOICE_CATEGORY = "Object properties/Object color"
    TWO_CHOICE_CATEGORY = "Object properties/Object motion state"
    MULTI_CHOICE_CATEGORY = (
        "Land use classification/Overall Land use classification"
    )

    def test_xlrs_answer_constraint_is_last_user_instruction(self):
        prompt = make_stage1_prompt("question", 2, self.FOUR_CHOICE_CATEGORY)

        self.assertEqual(prompt.count(IMAGE_TOKEN), 2)
        self.assertTrue(prompt.endswith("<|im_end|><|im_start|>assistant\n"))
        self.assertIn("output exactly one uppercase letter: A, B, C, or D", prompt)
        self.assertGreater(
            prompt.rfind("Inside <answer>"), prompt.rfind("single word or phrase")
        )

    def test_every_category_has_exactly_one_output_protocol(self):
        self.assertEqual(set(ANSWER_FORMAT_BY_CATEGORY), set(TASK_PAIRS))
        self.assertEqual(
            answer_format_for_category(self.FOUR_CHOICE_CATEGORY),
            ANSWER_FORMAT_SINGLE_4,
        )
        self.assertEqual(
            answer_format_for_category(self.TWO_CHOICE_CATEGORY),
            ANSWER_FORMAT_SINGLE_2,
        )
        self.assertEqual(
            answer_format_for_category(self.MULTI_CHOICE_CATEGORY),
            ANSWER_FORMAT_MULTI_4,
        )

    def test_prompt_contains_only_the_active_answer_protocol(self):
        binary_prompt = make_stage1_prompt("question", 1, self.TWO_CHOICE_CATEGORY)
        self.assertIn("output exactly one uppercase letter: A or B", binary_prompt)
        self.assertNotIn("A, B, C, or D", binary_prompt)
        self.assertNotIn("one or more distinct uppercase letters", binary_prompt)

        multi_prompt = make_stage1_prompt("question", 1, self.MULTI_CHOICE_CATEGORY)
        self.assertIn("one or more distinct uppercase letters", multi_prompt)
        self.assertIn("with no spaces", multi_prompt)
        self.assertNotIn("output exactly one uppercase letter", multi_prompt)

    def test_question_prompt_has_no_generic_answer_format(self):
        doc = {
            "question": "Is the object moving?",
            "multi-choice options": ["(A) Yes", "(B) No"],
            "category": self.TWO_CHOICE_CATEGORY,
        }
        prompt = xlrs_doc_to_text(doc)

        self.assertEqual(
            prompt,
            "Is the object moving?\n\nThe choices are listed below:\n"
            "(A) Yes\n(B) No",
        )
        self.assertNotIn("Only respond", prompt)
        self.assertNotIn("Select exactly one", prompt)

    def test_unknown_category_has_no_fallback_protocol(self):
        with self.assertRaises(ValueError):
            answer_instruction_for_category("unknown/category")

    def test_answer_format(self):
        cases = [
            ("A", "letters"),
            ("A C", "letters"),
            ("White", "semantic"),
            ("2", "semantic"),
            (None, "missing"),
        ]
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(answer_format(answer), expected)

    def test_extract_answer_payload_accepts_wrapped_or_bare_letters_only(self):
        self.assertEqual(extract_answer_payload("<answer>A</answer>"), "A")
        self.assertEqual(extract_answer_payload("BC"), "BC")
        self.assertIsNone(extract_answer_payload("The answer is A"))

    def test_answer_protocol_compliance_is_category_specific(self):
        cases = [
            ("A", self.FOUR_CHOICE_CATEGORY, True),
            ("AB", self.FOUR_CHOICE_CATEGORY, False),
            ("B", self.TWO_CHOICE_CATEGORY, True),
            ("C", self.TWO_CHOICE_CATEGORY, False),
            ("ACD", self.MULTI_CHOICE_CATEGORY, True),
            ("DCA", self.MULTI_CHOICE_CATEGORY, False),
            ("A C", self.MULTI_CHOICE_CATEGORY, False),
            ("AA", self.MULTI_CHOICE_CATEGORY, False),
            (None, self.FOUR_CHOICE_CATEGORY, False),
        ]
        for answer, category, expected in cases:
            with self.subTest(answer=answer, category=category):
                self.assertEqual(
                    answer_obeys_protocol(answer, category), expected
                )

    def test_parse_positions_supports_ranges_and_deduplicates(self):
        self.assertEqual(parse_positions("3-5,4,8", 10), [3, 4, 5, 8])

    def test_parse_positions_rejects_invalid_ranges(self):
        with self.assertRaises(ValueError):
            parse_positions("5-3", 10)
        with self.assertRaises(ValueError):
            parse_positions("10", 10)

    def test_reference_bbox_is_mapped_from_question_resolution(self):
        question = (
            "Image resolution: 7360 x 4912. "
            "Bounding box: [894, 2080, 935, 2137]."
        )
        reference = extract_reference_bbox(question)

        self.assertEqual(reference, (7360.0, 4912.0, [894.0, 2080.0, 935.0, 2137.0]))
        mapped = reference_bbox_for_image(reference, Image.new("RGB", (3680, 2456)))
        self.assertEqual(mapped, [447.0, 1040.0, 467.5, 1068.5])

    def test_reference_question_uses_stage1_global_image_coordinates(self):
        question = (
            "Determine the color. Image resolution: 7360 x 4912. "
            "Bounding box: [894, 2080, 935, 2137]."
        )
        global_image = Image.new("RGB", (1024, 683))

        rewritten = question_for_global_image(question, global_image)
        rewritten_reference = extract_reference_bbox(rewritten)

        self.assertNotIn("7360 x 4912", rewritten)
        self.assertIn("Image resolution: 1024 x 683. Bounding box:", rewritten)
        self.assertEqual(rewritten_reference[:2], (1024.0, 683.0))
        expected = reference_bbox_for_image(
            extract_reference_bbox(question), global_image
        )
        for actual, target in zip(rewritten_reference[2], expected):
            self.assertAlmostEqual(actual, target, places=5)

    def test_global_model_bbox_maps_back_with_exact_axis_scales(self):
        global_image = Image.new("RGB", (1024, 683))
        original_image = Image.new("RGB", (7360, 4912))
        reference = (7360.0, 4912.0, [894.0, 2080.0, 935.0, 2137.0])
        bbox = reference_bbox_for_image(reference, global_image)

        mapped = map_bbox_between_images(bbox, global_image, original_image)

        expected = reference[2]
        for actual, target in zip(mapped, expected):
            self.assertAlmostEqual(actual, target, places=3)

    def test_crop_box_and_local_reference_coordinates_are_consistent(self):
        original = Image.new("RGB", (10000, 10000))
        reference_bbox = [3373.0, 4097.0, 3429.0, 4146.0]

        crop_box = crop_box_for_image(original, reference_bbox, min_size=512)
        crop = original.crop(tuple(crop_box))
        local_bbox = [
            reference_bbox[0] - crop_box[0],
            reference_bbox[1] - crop_box[1],
            reference_bbox[2] - crop_box[0],
            reference_bbox[3] - crop_box[1],
        ]
        rewritten = question_with_reference_bbox(
            "Image resolution: 10000 x 10000. "
            "Bounding box: [3373, 4097, 3429, 4146].",
            crop,
            local_bbox,
        )

        self.assertEqual(crop_box, [3145, 3865, 3657, 4377])
        self.assertEqual(
            extract_reference_bbox(rewritten),
            (512.0, 512.0, [228.0, 232.0, 284.0, 281.0]),
        )

    def test_crop_local_bbox_is_clipped_for_anisotropic_reference(self):
        crop = Image.new("RGB", (512, 512))

        clipped = clip_bbox_to_image([36.0, -105.0, 476.0, 617.0], crop)

        self.assertEqual(clipped, [36.0, 0.0, 476.0, 512.0])

    def test_reference_stage2_prompt_has_one_crop_and_active_protocol(self):
        prompt = make_reference_stage2_prompt(
            "question with crop-local coordinates", self.FOUR_CHOICE_CATEGORY
        )

        self.assertEqual(prompt.count(IMAGE_TOKEN), 1)
        self.assertIn("crop's local coordinates", prompt)
        self.assertIn("exactly one <answer>...</answer> block", prompt)
        self.assertIn("output exactly one uppercase letter: A, B, C, or D", prompt)
        self.assertTrue(prompt.endswith("<|im_end|><|im_start|>assistant\n"))

    def test_reference_bbox_is_absent_for_non_reference_questions(self):
        self.assertIsNone(extract_reference_bbox("How many buildings are visible?"))


if __name__ == "__main__":
    unittest.main()
