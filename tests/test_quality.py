import unittest
from unittest.mock import patch

import cv2
import numpy as np

import ocr_handler as ocr


class QualityTests(unittest.TestCase):
    def test_blue_thresholds_affect_pixels(self):
        hsv = np.full((50, 80, 3), (110, 150, 100), np.uint8)
        with patch.object(ocr, "_read_region", return_value=cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)):
            self.assertEqual(ocr.preprocess2("blue").min(), 0)
            for key, value in (("blue_h_low", 115), ("blue_h_high", 105),
                               ("blue_s_min", 170), ("blue_v_min", 120)):
                self.assertEqual(ocr.preprocess2("blue", **{key: value}).min(), 255)

    def test_scale_in_all_modes(self):
        with patch.object(ocr, "_read_region", return_value=np.zeros((64, 90, 3), np.uint8)):
            for fn in (ocr.preprocess, ocr.preprocess2, ocr.preprocess3):
                for scale in range(5):
                    factor = scale or 2
                    self.assertEqual(fn("test", scale=scale).shape, (64 * factor, 90 * factor))

    def test_confidence_ignores_layout_empty_and_invalid_words(self):
        header = "level\tconf\ttext\n"
        rows = ["4\t90\tlayout", "5\t-1\tbad", "5\tNaN\tbad", "5\t88\t "]
        self.assertIsNone(ocr._word_confidence([header, *rows]))
        self.assertEqual(ocr._word_confidence([header, *rows, '5\t80.5\t"hi', "5\t0\tok"]), 40.25)

    def test_no_crop_on_noise_or_rule(self):
        img = np.zeros((300, 500, 3), np.uint8)
        img[220:224] = 255
        img[150, 30] = 255
        self.assertIsNone(ocr.detect_subtitle_roi(img))
        noise = np.random.default_rng(4).integers(0, 256, img.shape, np.uint8)
        self.assertIsNone(ocr.detect_subtitle_roi(noise))

    def test_subtitle_padding_clamped(self):
        img = np.zeros((300, 500, 3), np.uint8)
        cv2.putText(img, "Hello world", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,)*3, 2)
        x, y, width, height = ocr.detect_subtitle_roi(img)
        self.assertLessEqual(y, 186)
        self.assertGreaterEqual(y + height, 211)
        self.assertEqual(ocr.detect_subtitle_roi(img, padding=9), (x, y-9, width, height+18))
        self.assertEqual(ocr.detect_subtitle_roi(img, padding=300), (0, 0, 500, 300))

    def test_game_strokes_and_period_survive_large_frame(self):
        frame = np.zeros((700, 1200, 3), np.uint8)
        frame[60:85, 100:103] = 218
        frame[81:85, 111:115] = 218
        frame[80, 125] = 218
        with patch.object(ocr, "_read_region", return_value=frame):
            for fn in (ocr.preprocess2, ocr.preprocess3):
                result = fn("subtitle", scale=1)
                self.assertEqual(result[66, 101], 0)
                self.assertEqual(result[82, 112], 0)
                self.assertEqual(result[80, 125], 255)

    def test_coloured_choices_and_dark_keywords(self):
        frame = np.zeros((100, 350, 3), np.uint8)
        frame[20:40, 20:26] = (0, 0, 255)
        frame[20:40, 65:75] = (13, 109, 218)
        frame[20:40, 140:145] = (109, 81, 54)
        frame[20:40, 145:147] = (94, 70, 47)
        frame[20:40, 260:270] = (94, 70, 47)
        with patch.object(ocr, "_read_region", return_value=frame):
            for fn in (ocr.preprocess2, ocr.preprocess3):
                result = fn("choices", scale=1)
                for x in (22, 70, 142, 145):
                    self.assertEqual(result[30, x], 0)
                self.assertEqual(result[30, 265], 255)
