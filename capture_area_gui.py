import inspect
import json
import time
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QLabel, QTextEdit, QSplitter, QComboBox, QCheckBox, QHBoxLayout, QFrame,
    QSpinBox, QDoubleSpinBox, QFormLayout, QInputDialog, QLineEdit
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QThread
from PyQt5.QtGui import QFont, QPainter, QPen, QColor, QPalette, QImage, QPixmap

import keyboard                               
from PyQt5.QtCore import QTimer 

from translators import build_registry, translate_text


# ------------------ OCR+翻譯 worker ------------------
def _prepare(fn, path, params, roi):
    options = dict(params)
    if options.get("auto_roi") and "roi" in inspect.signature(fn).parameters:
        options["auto_roi"] = False
        options["roi"] = roi
    return fn(str(path), **options)


class OcrTranslateWorker(QObject):
    done = pyqtSignal()
    finished = pyqtSignal(str, str)
    error = pyqtSignal(str)
    preview = pyqtSignal(object, object)

    def __init__(self, preprocess_fn, ocr_fn, engine_key: str, img_path: Path = None, ocr_text: str = None, cache: dict = None, registry: dict = None, preprocess_params: dict = None, ocr_params: dict = None, detect_roi_fn=None, roi_params: dict = None, auto_roi_enabled: bool = False, only_ocr: bool = False):
        super().__init__()
        self.preprocess_fn = preprocess_fn
        self.ocr_fn = ocr_fn
        self.engine_key = engine_key
        self.img_path = img_path
        self.ocr_text = ocr_text
        self.cache = cache
        self.registry = registry
        self.preprocess_params = preprocess_params or {}
        self.ocr_params = ocr_params or {}
        self.detect_roi_fn = detect_roi_fn
        self.roi_params = roi_params or {}
        self.auto_roi_enabled = auto_roi_enabled
        self.only_ocr = only_ocr
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            if self.ocr_text is None:
                try:
                    roi = None
                    if self.auto_roi_enabled and self.detect_roi_fn:
                        roi = self.detect_roi_fn(str(self.img_path), **self.roi_params)
                    processed = _prepare(self.preprocess_fn, self.img_path, self.preprocess_params, roi)
                    if self._cancelled:
                        return
                    self.preview.emit(processed, roi)
                    ocr_text = self.ocr_fn(processed, **self.ocr_params).strip()
                except Exception as e:
                    ocr_text = f"[OCR 錯誤] {e}"
            else:
                ocr_text = (self.ocr_text or "").strip()
                roi = None

            if self._cancelled:
                return

            if not ocr_text.strip() or ocr_text.startswith("[OCR 錯誤]") or self.only_ocr:
                trans_text = ""
            else:
                trans_text = translate_text(
                    self.engine_key,
                    ocr_text,
                    target="zh-TW",
                    cache=self.cache,
                    registry=self.registry,
                )
            if self._cancelled:
                return
            self.finished.emit(ocr_text, trans_text)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.done.emit()


# ------------------ 預處理預覽 worker ------------------
class PreprocessPreviewWorker(QObject):
    preview = pyqtSignal(object, object)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, preprocess_fn, img_path: Path, preprocess_params: dict, detect_roi_fn=None, roi_params: dict = None, auto_roi_enabled: bool = False):
        super().__init__()
        self.preprocess_fn = preprocess_fn
        self.img_path = img_path
        self.preprocess_params = preprocess_params or {}
        self.detect_roi_fn = detect_roi_fn
        self.roi_params = roi_params or {}
        self.auto_roi_enabled = auto_roi_enabled

    def run(self):
        try:
            roi = None
            if self.auto_roi_enabled and self.detect_roi_fn:
                roi = self.detect_roi_fn(str(self.img_path), **self.roi_params)
            processed = _prepare(self.preprocess_fn, self.img_path, self.preprocess_params, roi)
            self.preview.emit(processed, roi)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.finished.emit()


# ------------------ 半透明選取框 ------------------
class TransparentSelector(QWidget):
    def __init__(self):
        super().__init__(flags=Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("選取區")
        self.setWindowOpacity(0.25)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setStyleSheet("background:rgba(0,0,0,80); border:2px dashed red;")
        # self.setGeometry(200, 150, 400, 300)
        self.setGeometry(200, 200, 1200, 700)

    def paintEvent(self, event):
        painter = QPainter(self)
        pen = QPen(QColor("red"))
        pen.setWidth(10)
        painter.setPen(pen)

        # L 角的長度
        corner_len = 20

        w = self.width()
        h = self.height()

        # 左上角
        painter.drawLine(0, 0, corner_len, 0)
        painter.drawLine(0, 0, 0, corner_len)

        # 右上角
        painter.drawLine(w, 0, w - corner_len, 0)
        painter.drawLine(w - 1, 0, w - 1, corner_len)

        # 左下角
        painter.drawLine(0, h - 1, corner_len, h - 1)
        painter.drawLine(0, h, 0, h - corner_len)

        # 右下角
        painter.drawLine(w - 1, h - 1, w - corner_len, h - 1)
        painter.drawLine(w - 1, h - 1, w - 1, h - corner_len)


# ------------------ 主視窗 A ------------------
class MainWindow(QWidget):
    def __init__(self, preprocess_fns, ocr_fn, detect_roi_fn=None):
        super().__init__()
        self.setWindowTitle("Clip2Trans")
        self.resize(620, 720)
        QApplication.setStyle("Fusion")

        # ---- 熱鍵 ----
        hotkey_cut = 'alt+.'
        self._closing = False
        self._hotkey = keyboard.add_hotkey(hotkey_cut, lambda: QTimer.singleShot(0, self.capture_and_translate))
        print(f"[Hotkey] 按 {hotkey_cut} 來截圖+OCR+翻譯")

        # ---- 子選取框 ----
        self.selector = TransparentSelector()
        self.selector.show()

        # ---- 控制列(上方Bar) ----
        self.btn = QPushButton("擷取選區並翻譯" + f" ( {hotkey_cut} )")
        self.btn.clicked.connect(self.capture_and_translate)

        self.cbo_engine = QComboBox()
        self._translator_registry = build_registry()
        for key, plugin_cls in self._translator_registry.items():
            self.cbo_engine.addItem(plugin_cls.label, key)

        self.chk_dark = QCheckBox("深色模式")
        self.chk_dark.stateChanged.connect(
            lambda _: self.apply_theme("dark" if self.chk_dark.isChecked() else "light")
        )

        self.chk_dark.setChecked(True)  # 預設深色模式

        self.btn_retranslate = QPushButton("重新翻譯")
        self.btn_retranslate.clicked.connect(self.retranslate)

        self.btn_reocr = QPushButton("重新 OCR")
        self.btn_reocr.setEnabled(False)
        self.btn_reocr.clicked.connect(self.reocr)

        self.chk_only_ocr = QCheckBox("只做 OCR")

        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_work)

        # 第一行
        top_row1 = QHBoxLayout()
        top_row1.setSpacing(8)
        top_row1.addWidget(self.btn)
        top_row1.addStretch(1)
        top_row1.addWidget(QLabel("翻譯引擎："))
        top_row1.addWidget(self.cbo_engine)

        # 第二行
        top_row2 = QHBoxLayout()
        top_row2.setSpacing(8)
        top_row2.addWidget(self.chk_dark)
        top_row2.addSpacing(8)
        top_row2.addWidget(self.btn_retranslate)
        top_row2.addWidget(self.btn_reocr)
        top_row2.addWidget(self.chk_only_ocr)
        top_row2.addWidget(self.btn_cancel)
        top_row2.addStretch(1)

        # 垂直排列兩行
        top_bar = QVBoxLayout()
        top_bar.setContentsMargins(4, 4, 4, 4)
        top_bar.setSpacing(4)
        top_bar.addLayout(top_row1)
        top_bar.addLayout(top_row2)

        # ---- 函式注入 ----
        self._preprocess_fns = self._normalize_preprocess_fns(preprocess_fns)
        self._detect_roi_fn = detect_roi_fn
        self.ocr_fn = ocr_fn


        # ---- 左側：控制＋預覽 ----
        self.chk_preview = QCheckBox("顯示截圖預覽")
        self.chk_preview.setChecked(False)

        self.chk_processed_preview = QCheckBox("顯示處理預覽")
        self.chk_processed_preview.setChecked(False)
        self.chk_roi_preview = QCheckBox("顯示 ROI 預覽")
        self.chk_roi_preview.setChecked(True)

        self.preview = QLabel("(擷取結果縮圖)")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(220)
        self.preview.setVisible(False)
        self.chk_preview.toggled.connect(self._update_preview)
        self.chk_processed_preview.toggled.connect(self._update_preview)
        self.chk_roi_preview.toggled.connect(self._update_preview)

        self._last_capture_pixmap = None
        self._last_capture_size = None
        self._processed_pixmap = None
        self._last_roi = None
        self._presets_path = Path.cwd() / "ocr_presets.json"
        default_preprocess_key = next(iter(self._preprocess_fns.keys()))
        self._presets = self._load_presets(default_preprocess_key)
        self._update_pending = False
        self._revision = 0
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.timeout.connect(self._dispatch_update)
        self._preview_thread = None
        self._preview_worker = None

        # 卡片框
        self.preview_card = QFrame()
        self.preview_card.setObjectName("previewCard")
        pv_lay = QVBoxLayout(self.preview_card)
        pv_lay.setContentsMargins(12, 12, 12, 12)
        pv_lay.addWidget(self.preview)
        


        # 左欄布局
        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(8, 8, 8, 8)
        left_lay.setSpacing(10)
        left_lay.addWidget(self.chk_preview)
        left_lay.addWidget(self.chk_processed_preview)
        left_lay.addWidget(self.chk_roi_preview)
        left_lay.addWidget(self.preview_card)
        left_lay.addWidget(self._build_params_card())
        left_lay.addStretch(1)
        

        # ---- 右側：OCR / 翻譯（垂直分割）----
        self.txt_ocr = QTextEdit()
        self.txt_ocr.setFont(QFont("Arial", 16))
        self.txt_ocr.setPlaceholderText("這裡會顯示 OCR 結果...")

        self.txt_trans = QTextEdit()
        self.txt_trans.setFont(QFont("Arial", 16))
        self.txt_trans.setPlaceholderText("這裡會顯示翻譯結果...")

        right_split = QSplitter(Qt.Vertical)
        right_split.addWidget(self.txt_ocr)
        right_split.addWidget(self.txt_trans)
        right_split.setStretchFactor(0, 1)
        right_split.setStretchFactor(1, 1)

        # ---- 外層：左右分割 ----
        outer_split = QSplitter(Qt.Horizontal)
        outer_split.addWidget(left)
        outer_split.addWidget(right_split)
        outer_split.setStretchFactor(0, 0)
        outer_split.setStretchFactor(1, 1)
        # left.setMinimumWidth(260)  # 左欄固定比較窄

                
        # 允許左欄可被完全收合（保險起見）
        outer_split.setCollapsible(0, True)
        outer_split.setCollapsible(1, False)

        # 確保左欄沒有最小寬度束縛
        left.setMinimumWidth(0)

        # ---- Loading 標示 ----
        self.lbl_loading = QLabel("處理中，請稍候...")
        self.lbl_loading.setAlignment(Qt.AlignCenter)
        self.lbl_loading.setStyleSheet("color: red; font-size: 16px;")
        self.lbl_loading.hide()

        # ---- 版面總佈局 ----
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        # root.setSpacing(6)
        root.addLayout(top_bar)
        root.addWidget(outer_split, stretch=1)
        root.addWidget(self.lbl_loading)

        # ---- 函式注入 ----
        self._preprocess_fns = self._normalize_preprocess_fns(preprocess_fns)
        self._detect_roi_fn = detect_roi_fn
        self.ocr_fn = ocr_fn

        # ---- 主題＋Gemini ----
        # self.apply_theme("dark")

        # ---- 背景工作 ----
        self._busy = False
        self._worker_thread = None
        self._worker = None
        self._translator_cache = {}
        self._last_capture_path = None

        # ======
        QTimer.singleShot(0, lambda: outer_split.setSizes([260, max(100, self.width() - 260)]))

    def _normalize_preprocess_fns(self, preprocess_fns):
        if isinstance(preprocess_fns, dict):
            return preprocess_fns
        return {"default": preprocess_fns}

    def _filter_fn_params(self, fn, params: dict) -> dict:
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return params
        for param in sig.parameters.values():
            if param.kind == param.VAR_KEYWORD:
                return params
        return {k: v for k, v in params.items() if k in sig.parameters}

    def _load_presets(self, default_preprocess_key: str) -> dict:
        default = {
            "presets": {
                "default": {
                    "sat_max": 70,
                    "val_min": 120,
                    "min_area": 30,
                    "auto_roi": False,
                    "preprocess_key": default_preprocess_key,
                    "psm": 6,
                    "oem": 3,
                    "lang": "eng",
                    "roi_start": 35,
                    "roi_end": 95,
                    "roi_band": 22,
                    "clahe_clip": 3.0,
                    "clahe_grid": 8,
                    "morph_kernel": 3,
                    "morph_close_iter": 2,
                    "morph_dilate_iter": 1,
                }
            },
            "last": "default",
        }
        if not self._presets_path.exists():
            return default
        try:
            with self._presets_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return default
        presets = data.get("presets", {})
        if not isinstance(presets, dict) or not presets:
            return default
        data.setdefault("last", "default")
        data.setdefault("presets", default["presets"])
        return data

    def _save_presets(self):
        with self._presets_path.open("w", encoding="utf-8") as f:
            json.dump(self._presets, f, ensure_ascii=False, indent=2)

    def _build_params_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("paramsCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(6)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)

        self.cbo_preprocess = QComboBox()
        for key in self._preprocess_fns.keys():
            self.cbo_preprocess.addItem(key, key)

        self.spin_sat_max = QSpinBox()
        self.spin_sat_max.setRange(0, 255)
        self.spin_sat_max.setSingleStep(5)

        self.spin_val_min = QSpinBox()
        self.spin_val_min.setRange(0, 255)
        self.spin_val_min.setSingleStep(5)

        self.spin_min_area = QSpinBox()
        self.spin_min_area.setRange(0, 2000)
        self.spin_min_area.setSingleStep(5)

        self.chk_auto_roi = QCheckBox("自動偵測字幕區域")
        self.chk_debug = QCheckBox("Debug 模式")
        self.chk_debug.toggled.connect(self._on_debug_toggled)

        self.spin_psm = QSpinBox()
        self.spin_psm.setRange(0, 13)
        self.spin_psm.setValue(6)

        self.spin_oem = QSpinBox()
        self.spin_oem.setRange(0, 3)
        self.spin_oem.setValue(3)

        self.txt_lang = QLineEdit()
        self.txt_lang.setPlaceholderText("eng+chi_tra")

        self.spin_roi_start = QSpinBox()
        self.spin_roi_start.setRange(0, 100)
        self.spin_roi_start.setValue(35)

        self.spin_roi_end = QSpinBox()
        self.spin_roi_end.setRange(0, 100)
        self.spin_roi_end.setValue(95)

        self.spin_roi_band = QSpinBox()
        self.spin_roi_band.setRange(5, 60)
        self.spin_roi_band.setValue(22)

        self.spin_clahe_clip = QDoubleSpinBox()
        self.spin_clahe_clip.setRange(1.0, 10.0)
        self.spin_clahe_clip.setSingleStep(0.5)
        self.spin_clahe_clip.setValue(3.0)

        self.spin_clahe_grid = QSpinBox()
        self.spin_clahe_grid.setRange(4, 32)
        self.spin_clahe_grid.setSingleStep(2)
        self.spin_clahe_grid.setValue(8)

        self.spin_morph_kernel = QSpinBox()
        self.spin_morph_kernel.setRange(1, 9)
        self.spin_morph_kernel.setSingleStep(2)
        self.spin_morph_kernel.setValue(3)

        self.spin_morph_close_iter = QSpinBox()
        self.spin_morph_close_iter.setRange(1, 6)
        self.spin_morph_close_iter.setValue(2)

        self.spin_morph_dilate_iter = QSpinBox()
        self.spin_morph_dilate_iter.setRange(0, 6)
        self.spin_morph_dilate_iter.setValue(1)

        last_name = self._presets.get("last", "default")
        preset = self._presets["presets"].get(last_name, self._presets["presets"]["default"])
        self.spin_sat_max.setValue(int(preset.get("sat_max", 70)))
        self.spin_val_min.setValue(int(preset.get("val_min", 120)))
        self.spin_min_area.setValue(int(preset.get("min_area", 30)))
        self.chk_auto_roi.setChecked(bool(preset.get("auto_roi", False)))
        preset_preprocess = preset.get("preprocess_key")
        if preset_preprocess in self._preprocess_fns:
            self.cbo_preprocess.setCurrentText(preset_preprocess)
        self.spin_psm.setValue(int(preset.get("psm", 6)))
        self.spin_oem.setValue(int(preset.get("oem", 3)))
        self.txt_lang.setText(str(preset.get("lang", "eng")))
        self.spin_roi_start.setValue(int(preset.get("roi_start", 35)))
        self.spin_roi_end.setValue(int(preset.get("roi_end", 95)))
        self.spin_roi_band.setValue(int(preset.get("roi_band", 22)))
        self.spin_clahe_clip.setValue(float(preset.get("clahe_clip", 3.0)))
        self.spin_clahe_grid.setValue(int(preset.get("clahe_grid", 8)))
        self.spin_morph_kernel.setValue(int(preset.get("morph_kernel", 3)))
        self.spin_morph_close_iter.setValue(int(preset.get("morph_close_iter", 2)))
        self.spin_morph_dilate_iter.setValue(int(preset.get("morph_dilate_iter", 1)))

        form.addRow("預處理模式", self.cbo_preprocess)
        form.addRow("飽和度上限", self.spin_sat_max)
        form.addRow("亮度下限", self.spin_val_min)
        form.addRow("最小面積", self.spin_min_area)
        form.addRow("PSM", self.spin_psm)
        form.addRow("OEM", self.spin_oem)
        form.addRow("OCR 語言", self.txt_lang)
        form.addRow("ROI 起始(%)", self.spin_roi_start)
        form.addRow("ROI 結束(%)", self.spin_roi_end)
        form.addRow("ROI 高度(%)", self.spin_roi_band)
        form.addRow("CLAHE Clip", self.spin_clahe_clip)
        form.addRow("CLAHE Grid", self.spin_clahe_grid)
        form.addRow("Morph Kernel", self.spin_morph_kernel)
        form.addRow("Close Iter", self.spin_morph_close_iter)
        form.addRow("Dilate Iter", self.spin_morph_dilate_iter)

        preset_row = QHBoxLayout()
        self.cbo_preset = QComboBox()
        for name in sorted(self._presets["presets"].keys()):
            self.cbo_preset.addItem(name)
        if last_name in self._presets["presets"]:
            self.cbo_preset.setCurrentText(last_name)
        self.cbo_preset.currentTextChanged.connect(self._apply_preset)

        btn_save_preset = QPushButton("儲存預設")
        btn_save_preset.clicked.connect(self._save_preset_dialog)

        preset_row.addWidget(self.cbo_preset, stretch=1)
        preset_row.addWidget(btn_save_preset)

        self.cbo_preprocess.currentIndexChanged.connect(self._on_params_changed)
        self.spin_sat_max.valueChanged.connect(self._on_params_changed)
        self.spin_val_min.valueChanged.connect(self._on_params_changed)
        self.spin_min_area.valueChanged.connect(self._on_params_changed)
        self.spin_psm.valueChanged.connect(self._on_params_changed)
        self.spin_oem.valueChanged.connect(self._on_params_changed)
        self.txt_lang.textChanged.connect(self._on_params_changed)
        self.spin_roi_start.valueChanged.connect(self._on_params_changed)
        self.spin_roi_end.valueChanged.connect(self._on_params_changed)
        self.spin_roi_band.valueChanged.connect(self._on_params_changed)
        self.spin_clahe_clip.valueChanged.connect(self._on_params_changed)
        self.spin_clahe_grid.valueChanged.connect(self._on_params_changed)
        self.spin_morph_kernel.valueChanged.connect(self._on_params_changed)
        self.spin_morph_close_iter.valueChanged.connect(self._on_params_changed)
        self.spin_morph_dilate_iter.valueChanged.connect(self._on_params_changed)
        self.chk_auto_roi.stateChanged.connect(self._on_params_changed)

        lay.addLayout(form)
        lay.addWidget(self.chk_auto_roi)
        lay.addWidget(self.chk_debug)
        lay.addLayout(preset_row)
        return card

    def _apply_preset(self, name: str):
        preset = self._presets["presets"].get(name)
        if not preset:
            return
        preset_preprocess = preset.get("preprocess_key")
        if preset_preprocess in self._preprocess_fns:
            self.cbo_preprocess.setCurrentText(preset_preprocess)
        self.spin_sat_max.setValue(int(preset.get("sat_max", 70)))
        self.spin_val_min.setValue(int(preset.get("val_min", 120)))
        self.spin_min_area.setValue(int(preset.get("min_area", 30)))
        self.chk_auto_roi.setChecked(bool(preset.get("auto_roi", False)))
        self.spin_psm.setValue(int(preset.get("psm", 6)))
        self.spin_oem.setValue(int(preset.get("oem", 3)))
        self.txt_lang.setText(str(preset.get("lang", "eng")))
        self.spin_roi_start.setValue(int(preset.get("roi_start", 35)))
        self.spin_roi_end.setValue(int(preset.get("roi_end", 95)))
        self.spin_roi_band.setValue(int(preset.get("roi_band", 22)))
        self.spin_clahe_clip.setValue(float(preset.get("clahe_clip", 3.0)))
        self.spin_clahe_grid.setValue(int(preset.get("clahe_grid", 8)))
        self.spin_morph_kernel.setValue(int(preset.get("morph_kernel", 3)))
        self.spin_morph_close_iter.setValue(int(preset.get("morph_close_iter", 2)))
        self.spin_morph_dilate_iter.setValue(int(preset.get("morph_dilate_iter", 1)))
        self._presets["last"] = name
        self._save_presets()
        self._on_params_changed()

    def _save_preset_dialog(self):
        name, ok = QInputDialog.getText(self, "儲存預設", "請輸入預設名稱：")
        if not ok or not name.strip():
            return
        name = name.strip()
        self._presets["presets"][name] = self._collect_preset_params()
        self._presets["last"] = name
        if self.cbo_preset.findText(name) == -1:
            self.cbo_preset.addItem(name)
        self.cbo_preset.setCurrentText(name)
        self._save_presets()

    def _on_params_changed(self):
        self._revision += 1
        self._preview_timer.start(250)

    def _on_debug_toggled(self, enabled: bool):
        if enabled:
            self.chk_processed_preview.setChecked(True)
        self._revision += 1
        self._preview_timer.start(0)

    def _dispatch_update(self):
        if self._closing or not self._last_capture_path:
            return
        self._update_pending = self._busy or self._preview_thread is not None
        if self._update_pending:
            return
        if self.chk_debug.isChecked():
            self.reocr(force_only_ocr=True)
        else:
            self._run_preview_update()

    def _resume_updates(self):
        if self._closing:
            self.close()
        elif self._update_pending and not self._preview_timer.isActive():
            self._dispatch_update()

    def _run_preview_update(self):
        if self._closing or self._busy or not self._last_capture_path:
            return
        preprocess_fn = self._get_current_preprocess_fn()
        params = self._collect_preprocess_params()
        preprocess_params = self._filter_preprocess_params(preprocess_fn, params)
        roi_params = self._filter_fn_params(self._detect_roi_fn, self._collect_roi_params()) if self._detect_roi_fn else {}
        self._start_preview_worker(
            preprocess_fn=preprocess_fn,
            img_path=self._last_capture_path,
            preprocess_params=preprocess_params,
            roi_params=roi_params,
            auto_roi_enabled=bool(params.get("auto_roi")),
        )

    def _start_preview_worker(self, preprocess_fn, img_path: Path, preprocess_params: dict, roi_params: dict, auto_roi_enabled: bool):
        if self._preview_thread is not None:
            return
        self._preview_revision = self._revision
        self._preview_thread = QThread()
        self._preview_worker = PreprocessPreviewWorker(
            preprocess_fn=preprocess_fn,
            img_path=img_path,
            preprocess_params=preprocess_params,
            detect_roi_fn=self._detect_roi_fn,
            roi_params=roi_params,
            auto_roi_enabled=auto_roi_enabled,
        )
        self._preview_worker.moveToThread(self._preview_thread)
        self._preview_thread.started.connect(self._preview_worker.run)
        self._preview_worker.preview.connect(self._accept_preview)
        self._preview_worker.finished.connect(self._preview_thread.quit)
        self._preview_worker.finished.connect(self._preview_worker.deleteLater)
        self._preview_thread.finished.connect(self._preview_thread.deleteLater)
        self._preview_thread.finished.connect(self._clear_preview_thread)
        self._preview_worker.error.connect(self._preview_failed)
        self._preview_thread.start()

    def _accept_preview(self, image, roi):
        if self._preview_revision == self._revision:
            self._set_processed_preview(image, roi)

    def _preview_failed(self, msg):
        if self._preview_revision == self._revision:
            self.txt_trans.setPlainText(f"[預覽失敗] {msg}")

    def _clear_preview_thread(self):
        self._preview_thread = None
        self._preview_worker = None
        self._resume_updates()

    def _get_current_preprocess_fn(self):
        key = self.cbo_preprocess.currentData() or self.cbo_preprocess.currentText()
        return self._preprocess_fns.get(key, next(iter(self._preprocess_fns.values())))

    def _filter_preprocess_params(self, preprocess_fn, params: dict) -> dict:
        return self._filter_fn_params(preprocess_fn, params)

    def _collect_preprocess_params(self) -> dict:
        return {
            "sat_max": int(self.spin_sat_max.value()),
            "val_min": int(self.spin_val_min.value()),
            "min_area": int(self.spin_min_area.value()),
            "auto_roi": bool(self.chk_auto_roi.isChecked()),
            "preprocess_key": self.cbo_preprocess.currentData() or self.cbo_preprocess.currentText(),
            "clahe_clip": float(self.spin_clahe_clip.value()),
            "clahe_grid": int(self.spin_clahe_grid.value()),
            "morph_kernel": int(self.spin_morph_kernel.value()),
            "morph_close_iter": int(self.spin_morph_close_iter.value()),
            "morph_dilate_iter": int(self.spin_morph_dilate_iter.value()),
        }

    def _collect_preset_params(self) -> dict:
        params = {}
        params.update(self._collect_preprocess_params())
        params.update({
            "psm": int(self.spin_psm.value()),
            "oem": int(self.spin_oem.value()),
            "lang": (self.txt_lang.text() or "eng").strip(),
            "roi_start": int(self.spin_roi_start.value()),
            "roi_end": int(self.spin_roi_end.value()),
            "roi_band": int(self.spin_roi_band.value()),
        })
        return params

    def _collect_ocr_params(self) -> dict:
        lang = (self.txt_lang.text() or "eng").strip()
        return {
            "psm": int(self.spin_psm.value()),
            "oem": int(self.spin_oem.value()),
            "lang": lang,
        }

    def _collect_roi_params(self) -> dict:
        return {
            "search_start_ratio": float(self.spin_roi_start.value()) / 100.0,
            "search_end_ratio": float(self.spin_roi_end.value()) / 100.0,
            "band_ratio": float(self.spin_roi_band.value()) / 100.0,
        }

    def _update_preview(self):
        show_processed = self.chk_processed_preview.isChecked() and self._processed_pixmap is not None
        show_capture = self.chk_preview.isChecked() and self._last_capture_pixmap is not None
        if show_processed:
            self.preview.setPixmap(self._processed_pixmap)
            self.preview.setVisible(True)
        elif show_capture:
            self.preview.setPixmap(self._build_capture_preview())
            self.preview.setVisible(True)
        else:
            self.preview.setVisible(False)

    def _build_capture_preview(self):
        if self._last_capture_pixmap is None:
            return None
        if not self.chk_roi_preview.isChecked():
            return self._last_capture_pixmap
        if not self._last_roi or not self._last_capture_size:
            return self._last_capture_pixmap
        pix = QPixmap(self._last_capture_pixmap)
        orig_w, orig_h = self._last_capture_size
        if orig_w <= 0 or orig_h <= 0:
            return pix
        scale = min(pix.width() / orig_w, pix.height() / orig_h)
        x, y, w, h = self._last_roi
        painter = QPainter(pix)
        pen = QPen(QColor("#ff4444"))
        pen.setWidth(3)
        painter.setPen(pen)
        painter.drawRect(int(x * scale), int(y * scale), int(w * scale), int(h * scale))
        painter.end()
        return pix

    def _set_processed_preview(self, processed, roi):
        if processed is None:
            self._processed_pixmap = None
            self._update_preview()
            return
        self._last_roi = roi
        if len(processed.shape) == 2:
            h, w = processed.shape
            qimg = QImage(processed.data, w, h, processed.strides[0], QImage.Format_Grayscale8).copy()
        else:
            h, w, _ = processed.shape
            rgb = processed[:, :, ::-1]
            qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(520, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self._processed_pixmap = pix
        self._update_preview()

    # -------- 核心流程：截圖 → OCR → 翻譯 --------
    def capture_and_translate(self):
        if self._closing or self._busy:
            return
        self._set_busy(True)
        self.lbl_loading.show()
        QApplication.processEvents()
        try:
            geom = self.selector.geometry()
            screen = QApplication.screenAt(geom.center()) or QApplication.primaryScreen()

            # 避免截到紅框
            self.selector.hide(); QApplication.processEvents()
            screen_geom = screen.geometry()
            ratio = screen.devicePixelRatio()
            local_x = geom.x() - screen_geom.x()
            local_y = geom.y() - screen_geom.y()
            pix = screen.grabWindow(
                0,
                int(local_x * ratio),
                int(local_y * ratio),
                int(geom.width() * ratio),
                int(geom.height() * ratio),
            )
            self.selector.show()

            # 存檔
            out_dir = Path.cwd() / "captures"; out_dir.mkdir(exist_ok=True)
            filename = out_dir / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
            pix.save(str(filename))
            print(f"Saved → {filename}")
            self._last_capture_path = filename
            self.btn_reocr.setEnabled(True)

            # 縮圖（無論是否顯示，都先更新資料）
            self._last_capture_size = (pix.width(), pix.height())
            self._last_roi = None
            self._last_capture_pixmap = pix.scaled(520, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self._processed_pixmap = None
            self._update_preview()

            # 背景 OCR+翻譯
            self._start_worker(img_path=filename)
        finally:
            if not self._busy:
                self.lbl_loading.hide()

    # ----------- OCR 工具函式 -----------
    def do_ocr(self, img_path: Path) -> str:
        try:
            preprocess_fn = self._get_current_preprocess_fn()
            params = self._collect_preprocess_params()
            preprocess_params = self._filter_preprocess_params(preprocess_fn, params)
            roi = None
            if params["auto_roi"] and self._detect_roi_fn:
                options = self._filter_fn_params(self._detect_roi_fn, self._collect_roi_params())
                roi = self._detect_roi_fn(str(img_path), **options)
            processed = _prepare(preprocess_fn, img_path, preprocess_params, roi)
            ocr_params = self._filter_fn_params(self.ocr_fn, self._collect_ocr_params())
            text = self.ocr_fn(processed, **ocr_params)
            return text.strip()
        except Exception as e:
            return f"[OCR 錯誤] {e}"

    def retranslate(self):
        if self._closing or self._busy:
            return
        if self.chk_only_ocr.isChecked():
            self.txt_trans.setPlainText("（已啟用只做 OCR）")
            return
        self._set_busy(True)
        self.lbl_loading.show()
        QApplication.processEvents()
        try:
            ocr_text = self.txt_ocr.toPlainText()
            self._start_worker(ocr_text=ocr_text)
        finally:
            if not self._busy:
                self.lbl_loading.hide()

    def reocr(self, *, force_only_ocr=False):
        if self._closing or self._busy or not self._last_capture_path:
            return
        self._set_busy(True)
        self.lbl_loading.show()
        QApplication.processEvents()
        try:
            self._start_worker(img_path=self._last_capture_path, force_only_ocr=force_only_ocr)
        finally:
            if not self._busy:
                self.lbl_loading.hide()

    def _set_busy(self, busy: bool):
        self._busy = busy
        self.btn.setEnabled(not busy)
        self.btn_retranslate.setEnabled(not busy)
        self.cbo_engine.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self.btn_reocr.setEnabled((not busy) and self._last_capture_path is not None)
        self.chk_only_ocr.setEnabled(not busy)

    def _start_worker(self, img_path: Path = None, ocr_text: str = None, *, force_only_ocr=False):
        if img_path is not None:
            self._revision += 1
            self._update_pending = False
            self._preview_timer.stop()
        engine_key = self.cbo_engine.currentData()
        preprocess_fn = self._get_current_preprocess_fn()
        params = self._collect_preprocess_params()
        preprocess_params = self._filter_preprocess_params(preprocess_fn, params)
        ocr_params = self._filter_fn_params(self.ocr_fn, self._collect_ocr_params())
        roi_params = self._filter_fn_params(self._detect_roi_fn, self._collect_roi_params()) if self._detect_roi_fn else {}
        self._only_ocr_active = force_only_ocr or self.chk_only_ocr.isChecked()
        self._worker_thread = QThread()
        self._worker = OcrTranslateWorker(
            preprocess_fn=preprocess_fn,
            ocr_fn=self.ocr_fn,
            engine_key=engine_key,
            img_path=img_path,
            ocr_text=ocr_text,
            cache=self._translator_cache,
            registry=self._translator_registry,
            preprocess_params=preprocess_params,
            ocr_params=ocr_params,
            detect_roi_fn=self._detect_roi_fn,
            roi_params=roi_params,
            auto_roi_enabled=bool(params.get("auto_roi")),
            only_ocr=self._only_ocr_active,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.error.connect(self._on_worker_error)
        self._worker.preview.connect(self._set_processed_preview)
        self._worker.done.connect(self._worker_thread.quit)
        self._worker_thread.finished.connect(self._worker.deleteLater)
        self._worker_thread.finished.connect(self._finish_worker)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)
        self._worker_thread.start()

    def cancel_work(self):
        if not self._busy or not self._worker:
            return
        self._worker.cancel()
        self.lbl_loading.setText("已取消，正在收尾...")

    def _on_worker_finished(self, ocr_text: str, trans_text: str):
        self.txt_ocr.setPlainText(ocr_text)
        if ocr_text.startswith("[OCR 錯誤]"):
            self.txt_trans.setPlainText("OCR 失敗，請按「重新 OCR」再試一次。")
        elif getattr(self, "_only_ocr_active", False):
            self.txt_trans.setPlainText("（已略過翻譯）")
        else:
            self.txt_trans.setPlainText(trans_text)
        if ocr_text.strip() or trans_text.strip():
            log_dir = Path.cwd() / "logs"
            log_dir.mkdir(exist_ok=True)
            log_file = log_dir / f"log_{time.strftime('%Y%m%d')}.txt"
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"===== {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                f.write("[OCR]\n")
                f.write(ocr_text + "\n\n")
                f.write("[Translation]\n")
                f.write(trans_text + "\n\n")
            print(f"已將 OCR 與翻譯內容追加到 {log_file}")

    def _on_worker_error(self, msg: str):
        self.txt_trans.setPlainText(f"[處理失敗] {msg}")

    def _finish_worker(self):
        self._worker = None
        self._worker_thread = None
        self.lbl_loading.setText("處理中，請稍候...")
        self.lbl_loading.hide()
        self._set_busy(False)
        self._resume_updates()

    def apply_theme(self, mode: str):
        app = QApplication.instance()
        if mode == "dark":
            pal = QPalette()
            pal.setColor(QPalette.Window,            QColor("#121212"))
            pal.setColor(QPalette.Base,              QColor("#1e1e1e"))
            pal.setColor(QPalette.AlternateBase,     QColor("#252525"))
            pal.setColor(QPalette.WindowText,        QColor("#e0e0e0"))
            pal.setColor(QPalette.Text,              QColor("#e0e0e0"))
            pal.setColor(QPalette.PlaceholderText,   QColor("#9a9a9a"))
            pal.setColor(QPalette.ButtonText,        QColor("#e0e0e0"))
            pal.setColor(QPalette.BrightText,        QColor("#ff4444"))
            pal.setColor(QPalette.Button,            QColor("#1f1f1f"))
            pal.setColor(QPalette.Highlight,         QColor("#3d6cb7"))
            pal.setColor(QPalette.HighlightedText,   QColor("#ffffff"))
            pal.setColor(QPalette.Link,              QColor("#64b5f6"))
            pal.setColor(QPalette.ToolTipBase,       QColor("#353535"))
            pal.setColor(QPalette.ToolTipText,       QColor("#e0e0e0"))
            app.setPalette(pal)
            app.setStyleSheet("""
                QToolTip { color: #e0e0e0; background-color: #353535; border: 1px solid #5a5a5a; }
                QLabel, QCheckBox { color: #e0e0e0; }
                QTextEdit { background-color: #1e1e1e; color: #e0e0e0; selection-background-color: #3d6cb7; }
                QPushButton { background-color: #2a2a2a; }
                QPushButton:disabled { color: #777777; }
                QSplitter::handle { background: #3a3a3a; }
                QFrame#previewCard {
                    background: #1a1a1a;
                    border: 1px solid #3a3a3a;
                    border-radius: 12px;
                }
                QFrame#paramsCard {
                    background: #1a1a1a;
                    border: 1px solid #3a3a3a;
                    border-radius: 12px;
                }
            """)
        else:
            app.setPalette(app.style().standardPalette())
            app.setStyleSheet("")

    def closeEvent(self, event):
        self._closing = True
        self._preview_timer.stop()
        if self._worker_thread is not None or self._preview_thread is not None:
            event.ignore()
            self.cancel_work()
            self.setEnabled(False)
            return
        keyboard.remove_hotkey(self._hotkey)
        self.selector.close()
        return super().closeEvent(event)


