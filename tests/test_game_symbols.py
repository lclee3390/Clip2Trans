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
