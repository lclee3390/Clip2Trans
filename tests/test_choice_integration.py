import io
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import ocr_handler


class TestChoiceIntegration(unittest.TestCase):
    def setUp(self):
        self.white_image = np.full((64, 256), 255, dtype=np.uint8)

    def _run_mocked_ocr(self, raw_text: str) -> str:
        fake_save = MagicMock()
        fake_save.return_value.__enter__.return_value = ("mock_base", "mock_base.png")
        fake_save.return_value.__exit__.return_value = False

        fake_path = MagicMock()
        fake_path.return_value.read_text.return_value = raw_text

        def fake_open(*_args, **_kwargs):
            return io.StringIO("level\ttext\tconf\n")

        with patch.object(ocr_handler.pytesseract.pytesseract, "save", fake_save), \
             patch.object(ocr_handler.pytesseract.pytesseract, "run_tesseract") as mock_run, \
             patch.object(ocr_handler, "Path", fake_path), \
             patch("ocr_handler.open", fake_open, create=True):
            result = ocr_handler.ocr_image(self.white_image)

        mock_run.assert_called_once()
        return result

    def test_format_ocr_preserves_article_a_before_8_hours_later(self):
        text = "A quiet rain began.\n8 hours later the path cleared."
        result = ocr_handler._format_ocr(text, self.white_image, [])
        self.assertEqual(result, "A quiet rain began.\n8 hours later the path cleared.")

    def test_format_ocr_preserves_separate_a_and_b_options_after_comma_narration(self):
        text = (
            "Stopping beside the wooden gate,\n"
            'A "Follow the north trail."\n'
            'B "Wait until sunrise."'
        )
        result = ocr_handler._format_ocr(text, self.white_image, [])
        self.assertEqual(
            result,
            "Stopping beside the wooden gate,\n"
            'A "Follow the north trail."\n'
            'B "Wait until sunrise."',
        )

    def test_mocked_ocr_pipeline_preserves_article_and_option_lines(self):
        article_text = "A quiet rain began.\n8 hours later the path cleared."
        self.assertEqual(
            self._run_mocked_ocr(article_text),
            "A quiet rain began.\n8 hours later the path cleared.",
        )

        choice_text = (
            "Stopping beside the wooden gate,\n"
            'A "Follow the north trail."\n'
            'B "Wait until sunrise."'
        )
        self.assertEqual(
            self._run_mocked_ocr(choice_text),
            "Stopping beside the wooden gate,\n"
            'A "Follow the north trail."\n'
            'B "Wait until sunrise."',
        )


if __name__ == "__main__":
    unittest.main()
