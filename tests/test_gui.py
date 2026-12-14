import os
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest

import capture_area_gui as gui
import ocr_handler as ocr


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        for name in ("add_hotkey", "remove_hotkey"):
            stub = patch.object(gui.keyboard, name)
            stub.start()
            self.addCleanup(stub.stop)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cwd = patch.object(Path, "cwd", return_value=Path(temp.name))
        cwd.start()
        self.addCleanup(cwd.stop)
        self.win = gui.MainWindow({"standard": ocr.preprocess, "subtitle": ocr.preprocess2, "game": ocr.preprocess3}, lambda img: "")
        self.win._last_capture_path = Path("test2.png")
        self.addCleanup(self.close_window)

    def close_window(self):
        self.win.close()
        self.wait_until(lambda: self.win._worker_thread is None and self.win._preview_thread is None)
        self.app.processEvents()

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            QTest.qWait(10)
        self.assertTrue(condition())

    def test_preview_recovery(self):
        w = self.win
        def fail(path):
            raise ValueError("bad image")
        w._start_preview_worker(fail, w._last_capture_path, {}, {})
        self.wait_until(lambda: w._preview_thread is None)
        self.assertIn("bad image", w.txt_trans.toPlainText())
        w._run_preview_update()
        self.wait_until(lambda: w._preview_thread is None)
        self.assertIsNotNone(w._processed_pixmap)

    def test_close_during_work(self):
        w = self.win
        w.show()
        w._run_preview_update()
        w.reocr()
        w.close()
        self.wait_until(lambda: not w.isVisible())
        self.assertIsNone(w._worker_thread)
        self.assertIsNone(w._preview_thread)
        self.assertFalse(w.selector.isVisible())

    def test_translation_error_releases_worker(self):
        w = self.win
        w.txt_ocr.setPlainText("hello")
        with patch("ocr_workers.translate_text", side_effect=RuntimeError("offline")):
            w.retranslate()
            self.wait_until(lambda: not w._busy)
        self.assertIn("offline", w.txt_trans.toPlainText())
        self.assertIsNone(w._worker_thread)

    def test_debug_never_translates(self):
        w = self.win
        w.ocr_fn = lambda img: "hello"
        with patch("ocr_workers.translate_text", return_value="translated") as translate, \
                patch("builtins.open", unittest.mock.mock_open()):
            w.chk_debug.setChecked(True)
            self.wait_until(lambda: w.txt_ocr.toPlainText() == "hello" and not w._busy)
            translate.assert_not_called()
            self.assertFalse(w.chk_only_ocr.isChecked())
            w.btn_reocr.click()
            self.wait_until(lambda: not w._busy)
            translate.assert_called_once()

    def test_latest_preview_wins(self):
        w = self.win
        values = []

        def record(path, val_min):
            values.append(val_min)
            return ocr.preprocess(path, val_min=val_min)

        w._preprocess_fns["standard"] = record
        w._run_preview_update()
        for value in (140, 180):
            w.spin_val_min.setValue(value)
            w._preview_timer.stop()
            w._dispatch_update()
        self.wait_until(lambda: w._preview_thread is None)
        self.assertEqual(values, [120, 180])

    def test_mode_controls_and_white_thresholds(self):
        w = self.win
        w.cbo_preprocess.setCurrentText("subtitle")
        self.assertEqual(w.spin_val_min.value(), 160)
        w.spin_val_min.setValue(175)
        params = w._filter_preprocess_params(ocr.preprocess2, w._collect_preprocess_params())
        self.assertEqual(params["val_min_white"], 175)
        self.assertEqual(params["sat_max_white"], 70)
        self.assertEqual(params["blue_h_high"], 130)
        self.assertTrue(w.spin_clahe_clip.isHidden())
        w.cbo_preprocess.setCurrentText("game")
        self.assertTrue(w.spin_sat_max.isHidden())
        self.assertFalse(w.spin_clahe_clip.isHidden())
        w.cbo_preprocess.setCurrentText("standard")
        self.assertEqual(w.spin_val_min.value(), 120)

    def test_bad_presets_and_round_trip(self):
        w = self.win
        path = w._presets_path
        for text in ("{", "[]", '{"presets": {"bad": []}, "last": {}}'):
            path.write_text(text)
            self.assertEqual(gui.load_presets(path, w._preprocess_fns)["last"], "default")
        gui.save_presets(path, {"last": "custom", "presets": {"custom": {
            "preprocess_key": "subtitle", "val_min": "bad", "blue_h_low": 87,
            "roi_start": 80, "roi_end": 10, "psm": None,
        }}})
        data = gui.load_presets(path, w._preprocess_fns)
        self.assertIn("default", data["presets"])
        w._load_controls(data["presets"][data["last"]])
        self.assertEqual(w.spin_val_min.value(), 160)
        self.assertEqual(w.spin_roi_start.value(), 35)
        self.assertEqual(w._collect_preset_params()["blue_h_low"], 87)

    def test_language_combo_allows_multiple_languages(self):
        with patch.object(ocr.pytesseract, "get_languages", return_value=["osd", "eng", "chi_tra"]):
            self.assertEqual(ocr.installed_languages(), ["chi_tra", "eng"])
        self.win.cbo_lang.setEditText("eng+chi_tra")
        self.assertEqual(self.win._collect_ocr_params()["lang"], "eng+chi_tra")
        self.assertEqual(self.win._collect_preset_params()["lang"], "eng+chi_tra")
        with patch.object(ocr.pytesseract, "get_languages", side_effect=OSError):
            self.assertEqual(ocr.installed_languages(), [])

    def test_cache_retries_failures_and_manual_refresh(self):
        w = self.win
        w.ocr_fn = lambda img, with_confidence=False: ("hello", 87.5)
        with patch("ocr_workers.translate_text", side_effect=["[翻譯失敗] offline", "one", "two", "three"]) as api:
            for expected in ("[翻譯失敗] offline", "one", "one"):
                w.reocr()
                self.wait_until(lambda: not w._busy)
                self.assertEqual(w.txt_trans.toPlainText(), expected)
            self.assertEqual(api.call_count, 2)
            w.retranslate()
            self.wait_until(lambda: not w._busy)
            self.assertIn("87.5", w.lbl_confidence.text())
            w.reocr()
            self.wait_until(lambda: not w._busy)
            self.assertEqual(w.txt_trans.toPlainText(), "two")
            w.cbo_engine.addItem("other", "other")
            w.cbo_engine.setCurrentIndex(w.cbo_engine.count() - 1)
            w.reocr()
            self.wait_until(lambda: not w._busy)
            self.assertEqual(w.txt_trans.toPlainText(), "three")
            self.assertEqual(api.call_count, 4)

    def test_side_by_side_preview(self):
        w = self.win
        w.show()
        w._last_capture_pixmap = gui.QPixmap("test4.png")
        w._last_capture_size = (1132, 662)
        w._set_processed_preview(ocr.preprocess2("test4.png"), (0, 250, 1132, 180))
        w.chk_preview.setChecked(True)
        w.chk_processed_preview.setChecked(True)
        self.app.processEvents()
        self.assertTrue(w.original_preview.isVisible())
        self.assertTrue(w.processed_preview.isVisible())
        self.assertLess(w.original_preview.geometry().right(), w.processed_preview.x())
        w.chk_preview.setChecked(False)
        self.assertTrue(w.original_preview.isHidden())
        self.assertTrue(w.processed_preview.isVisible())
        w.chk_processed_preview.setChecked(False)
        self.assertTrue(w.preview_card.isHidden())

    def test_repeated_thread_shutdown(self):
        w = self.win
        w._preprocess_fns["standard"] = lambda path: None
        w.chk_only_ocr.setChecked(True)
        for _ in range(20):
            w._run_preview_update()
            w.reocr()
            self.wait_until(lambda: w._preview_thread is None and w._worker_thread is None)
            self.assertFalse(w._busy)
        self.wait_until(lambda: not w.findChildren(gui.QThread))
