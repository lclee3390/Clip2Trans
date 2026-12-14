import unittest
from unittest.mock import patch

import cv2
import numpy as np

import ocr_handler as ocr


class BookIconTests(unittest.TestCase):
    def test_icons_removed_without_changing_subtitles(self):
        for path, box in (("test4.png", (990, 330, 1052, 396)),
                          ("test2.png", (908, 560, 960, 616))):
            x, y, right, bottom = box
            for fn in (ocr.preprocess, ocr.preprocess2, ocr.preprocess3):
                with self.subTest(path=path, mode=fn.__name__):
                    with patch.object(ocr, "_suppress_game_icons"):
                        before = fn(path, scale=1)
                    self.assertTrue(np.any(before[y:bottom, x:right] == 0))
                    before[y:bottom, x:right] = 255
                    np.testing.assert_array_equal(fn(path, scale=1), before)

    def test_moved_scaled_book_keeps_real_ms(self):
        book = cv2.imread("test4.png")[330:396, 990:1052]
        for scale in (.5, .75, 1, 1.5, 2):
            icon = cv2.resize(book, None, fx=scale, fy=scale)
            canvas = np.zeros((180, 420, 3), np.uint8)
            h, w = icon.shape[:2]
            canvas[10:10+h, 10:10+w] = icon
            cv2.putText(canvas, "MS", (170, 110), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,)*3, 4)
            with patch.object(ocr, "_read_region", return_value=canvas):
                with patch.object(ocr, "_suppress_game_icons"):
                    original = ocr.preprocess2("synthetic", scale=1)
                result = ocr.preprocess2("synthetic", scale=1)
            self.assertTrue(np.all(result[:, :150] == 255))
            self.assertTrue(np.any(result[:, 150:] == 0))
            np.testing.assert_array_equal(original[:, 150:], result[:, 150:])

    def test_solid_pair_is_not_a_book(self):
        image = np.full((70, 100, 3), 125, np.uint8)
        image[10:50, 10:26] = 230
        image[10:50, 34:50] = 230
        mask = np.full(image.shape[:2], 255, np.uint8)
        ocr._suppress_game_icons(mask, cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        self.assertTrue(np.all(mask == 255))

    def test_tesseract_reads_subtitle_without_extra_word(self):
        if "eng" not in ocr.installed_languages():
            self.skipTest("English Tesseract data unavailable")
        for auto_roi in (False, True):
            image = ocr.preprocess2("test4.png", auto_roi=auto_roi)
            text, confidence = ocr.ocr_image(image, with_confidence=True)
            self.assertRegex(text.lower(), r"marital discourse[^a-z]*$")
            self.assertIsNotNone(confidence)
