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
