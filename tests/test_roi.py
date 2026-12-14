import unittest
from unittest.mock import patch

import numpy as np

import ocr_handler as ocr
from capture_area_gui import _prepare


class RegionTests(unittest.TestCase):
    def test_blank_image_keeps_full_frame(self):
        self.assertIsNone(ocr.detect_subtitle_roi(np.zeros((120, 200, 3), np.uint8)))

    def test_custom_crop_is_used_once(self):
        path = "test2.png"
        roi = ocr.detect_subtitle_roi_path(path, 0, .3, .5)
        self.assertIsNotNone(roi)
        with patch.object(ocr, "detect_subtitle_roi", side_effect=AssertionError):
            for fn in (ocr.preprocess, ocr.preprocess2, ocr.preprocess3):
                for region in (roi, None):
                    result = _prepare(fn, path, {"auto_roi": True}, region)
                    self.assertTrue(np.array_equal(result, fn(path, roi=region)))
                    if region:
                        self.assertIn(result.shape[0], (roi[3], 2 * roi[3]))
