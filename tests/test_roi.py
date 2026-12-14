import unittest
from unittest.mock import Mock, patch

import numpy as np

import ocr_handler as ocr
from ocr_workers import prepare_image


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
                    detect = Mock(return_value=region)
                    result, shown = prepare_image(fn, path, {"auto_roi": True}, detect, {"band_ratio": .5})
                    detect.assert_called_once_with(path, band_ratio=.5)
                    self.assertEqual(shown, region)
                    self.assertTrue(np.array_equal(result, fn(path, roi=region)))
                    if region:
                        self.assertIn(result.shape[0], (roi[3], 2 * roi[3]))
