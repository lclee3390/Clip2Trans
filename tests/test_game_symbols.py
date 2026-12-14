import unittest

import cv2
import numpy as np

import ocr_handler as ocr


class GameSymbolTests(unittest.TestCase):
    def test_tapered_markers_and_greater_than(self):
        for height in (24, 35, 52):
            mask = np.zeros((80, 180), np.uint8)
            mid = height // 2
            points = np.array([(5, 5), (31, mid), (31, mid+10), (5, height+5)])
            cv2.fillConvexPoly(mask, points, 255)
            cv2.putText(mask, "> A", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 3)
            original = mask.copy()
            stats = cv2.connectedComponentsWithStats(mask)[2][1:]
            ocr._suppress_advance_arrows(mask, original, stats)
            self.assertFalse(mask[:, :40].any())
            np.testing.assert_array_equal(mask[:, 40:], original[:, 40:])

    def test_turning_page_and_solid_square(self):
        # A joined silhouette with a central notch and a shaded fold.
        paper = np.zeros((80, 140), np.uint8)
        outline = np.array([(12, 15), (30, 24), (50, 15), (50, 46),
                            (31, 56), (12, 46)])
        cv2.fillConvexPoly(paper, outline, 255)
        paper[15:24, 23:39] = 0
        paper[15:57, 88:127] = 255
        hsv = np.zeros((*paper.shape, 3), np.uint8)
        light = np.minimum(235, 173 + 4 * np.abs(np.arange(140) - 31))
        hsv[:, :, 2] = np.where(paper, light, 0)
        ocr._suppress_game_icons(paper, hsv)
        self.assertFalse(paper[:, :70].any())
        self.assertTrue(paper[15:57, 88:127].all())

    def test_cropped_autoplay_panel_keeps_outside_text(self):
        hsv = np.zeros((200, 400, 3), np.uint8)
        cv2.rectangle(hsv, (244, 179), (390, 205), (19, 255, 255), 2)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        cv2.putText(mask, "A", (260, 198), 0, .6, 255, 2)
        cv2.putText(mask, "A", (40, 198), 0, .6, 255, 2)
        ocr._suppress_autoplay(mask, hsv)
        self.assertFalse(mask[:, 240:].any())
        self.assertTrue(mask[:, :240].any())
