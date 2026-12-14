from pathlib import Path

from PyQt5.QtCore import QObject, pyqtSignal

from translators import translate_text


def prepare_image(fn, path, params, detect_roi_fn=None, roi_params=None):
    """Share a single detection result between the preview and the OCR crop."""
    options = dict(params)
    roi = None
    if options.get("auto_roi") and detect_roi_fn:
        roi = detect_roi_fn(str(path), **(roi_params or {}))
        options["auto_roi"] = False
        options["roi"] = roi
    return fn(str(path), **options), roi


class OcrTranslateWorker(QObject):
    done = pyqtSignal()
    finished = pyqtSignal(str, str, object)
    error = pyqtSignal(str)
    preview = pyqtSignal(object, object)

    def __init__(self, preprocess_fn, ocr_fn, engine_key: str, img_path: Path = None, ocr_text: str = None, cache: dict = None, registry: dict = None, preprocess_params: dict = None, ocr_params: dict = None, detect_roi_fn=None, roi_params: dict = None, only_ocr: bool = False, results=None):
        super().__init__()
        self.preprocess_fn = preprocess_fn
        self.ocr_fn = ocr_fn
        self.engine_key = engine_key
        self.img_path = img_path
        self.ocr_text = ocr_text
        self.results = results
        self.cache = cache
        self.registry = registry
        self.preprocess_params = preprocess_params or {}
        self.ocr_params = ocr_params or {}
        self.detect_roi_fn = detect_roi_fn
        self.roi_params = roi_params or {}
        self.only_ocr = only_ocr
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        confidence = None
        try:
            if self.ocr_text is None:
                try:
                    processed, roi = prepare_image(
                        self.preprocess_fn, self.img_path, self.preprocess_params,
                        self.detect_roi_fn, self.roi_params,
                    )
                    if self._cancelled:
                        return
                    self.preview.emit(processed, roi)
                    result = self.ocr_fn(processed, **self.ocr_params)
                    if isinstance(result, tuple):
                        result, confidence = result
                    ocr_text = result.strip()
                except Exception as e:
                    ocr_text = f"[OCR 錯誤] {e}"
            else:
                ocr_text = (self.ocr_text or "").strip()

            if self._cancelled:
                return

            if not ocr_text.strip() or ocr_text.startswith("[OCR 錯誤]") or self.only_ocr:
                trans_text = ""
            else:
                target = "zh-TW"
                key = (self.engine_key, target, ocr_text)
                # Explicit retranslation always refreshes the cached result.
                if self.ocr_text is None and self.results is not None and key in self.results:
                    trans_text = self.results[key]
                    self.results.move_to_end(key)
                else:
                    trans_text = translate_text(
                        self.engine_key, ocr_text, target=target,
                        cache=self.cache, registry=self.registry,
                    ) or ""
                    if (self.results is not None and not self._cancelled
                            and trans_text.strip() and not trans_text.startswith("[翻譯失敗")):
                        self.results[key] = trans_text
                        self.results.move_to_end(key)
                        if len(self.results) > 128:
                            self.results.popitem(last=False)
            if self._cancelled:
                return
            self.finished.emit(ocr_text, trans_text, confidence)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.done.emit()


# ------------------ 預處理預覽 worker ------------------
class PreprocessPreviewWorker(QObject):
    preview = pyqtSignal(object, object)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, preprocess_fn, img_path: Path, preprocess_params: dict, detect_roi_fn=None, roi_params: dict = None):
        super().__init__()
        self.preprocess_fn = preprocess_fn
        self.img_path = img_path
        self.preprocess_params = preprocess_params or {}
        self.detect_roi_fn = detect_roi_fn
        self.roi_params = roi_params or {}

    def run(self):
        try:
            processed, roi = prepare_image(
                self.preprocess_fn, self.img_path, self.preprocess_params,
                self.detect_roi_fn, self.roi_params,
            )
            self.preview.emit(processed, roi)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()
