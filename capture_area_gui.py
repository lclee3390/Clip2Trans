import time
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QLabel, QTextEdit, QSplitter, QComboBox, QCheckBox, QHBoxLayout, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QThread
from PyQt5.QtGui import QFont,QPainter, QPen, QColor, QPalette

import keyboard                               
from PyQt5.QtCore import QTimer 

from translators import build_registry, translate_text


# ------------------ OCR+翻譯 worker ------------------
class OcrTranslateWorker(QObject):
    finished = pyqtSignal(str, str)
    error = pyqtSignal(str)

    def __init__(self, preprocess_fn, ocr_fn, engine_key: str, img_path: Path = None, ocr_text: str = None, cache: dict = None, registry: dict = None):
        super().__init__()
        self.preprocess_fn = preprocess_fn
        self.ocr_fn = ocr_fn
        self.engine_key = engine_key
        self.img_path = img_path
        self.ocr_text = ocr_text
        self.cache = cache
        self.registry = registry
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            if self.ocr_text is None:
                try:
                    processed = self.preprocess_fn(str(self.img_path))
                    if self._cancelled:
                        self.finished.emit("", "")
                        return
                    ocr_text = self.ocr_fn(processed).strip()
                except Exception as e:
                    ocr_text = f"[OCR 錯誤] {e}"
            else:
                ocr_text = (self.ocr_text or "").strip()

            if self._cancelled:
                self.finished.emit("", "")
                return

            if not ocr_text.strip() or ocr_text.startswith("[OCR 錯誤]"):
                trans_text = ""
            else:
                trans_text = translate_text(
                    self.engine_key,
                    ocr_text,
                    target="zh-TW",
                    cache=self.cache,
                    registry=self.registry,
                )
            self.finished.emit(ocr_text, trans_text)
        except Exception as e:
            self.error.emit(str(e))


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
    def __init__(self, preprocess_fn, ocr_fn):
        super().__init__()
        self.setWindowTitle("Clip2Trans")
        self.resize(620, 720)
        QApplication.setStyle("Fusion")

        # ---- 熱鍵 ----
        hotkey_cut = 'alt+.'
        keyboard.add_hotkey(hotkey_cut, lambda: QTimer.singleShot(0, self.capture_and_translate))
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
        top_row2.addWidget(self.btn_cancel)
        top_row2.addStretch(1)

        # 垂直排列兩行
        top_bar = QVBoxLayout()
        top_bar.setContentsMargins(4, 4, 4, 4)
        top_bar.setSpacing(4)
        top_bar.addLayout(top_row1)
        top_bar.addLayout(top_row2)


        # ---- 左側：控制＋預覽 ----
        self.chk_preview = QCheckBox("顯示截圖預覽")
        self.chk_preview.setChecked(False)

        self.preview = QLabel("(擷取結果縮圖)")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumHeight(220)
        self.preview.setVisible(False)  # 由勾選框控制顯示
        self.chk_preview.toggled.connect(self.preview.setVisible)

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
        left_lay.addWidget(self.preview_card)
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
        self.preprocess_fn = preprocess_fn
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
        QTimer.singleShot(0, lambda: outer_split.setSizes([0, self.width()]))


    # -------- 核心流程：截圖 → OCR → 翻譯 --------
    def capture_and_translate(self):
        if self._busy:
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
            thumb = pix.scaled(520, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(thumb)
            self.preview.setVisible(self.chk_preview.isChecked())

            # 背景 OCR+翻譯
            self._start_worker(img_path=filename)
        finally:
            if not self._busy:
                self.lbl_loading.hide()

    # ----------- OCR 工具函式 -----------
    def do_ocr(self, img_path: Path) -> str:
        try:
            processed = self.preprocess_fn(str(img_path))
            text = self.ocr_fn(processed)
            return text.strip()
        except Exception as e:
            return f"[OCR 錯誤] {e}"

    def retranslate(self):
        if self._busy:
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

    def reocr(self):
        if self._busy or not self._last_capture_path:
            return
        self._set_busy(True)
        self.lbl_loading.show()
        QApplication.processEvents()
        try:
            self._start_worker(img_path=self._last_capture_path)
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

    def _start_worker(self, img_path: Path = None, ocr_text: str = None):
        engine_key = self.cbo_engine.currentData()
        self._worker_thread = QThread()
        self._worker = OcrTranslateWorker(
            preprocess_fn=self.preprocess_fn,
            ocr_fn=self.ocr_fn,
            engine_key=engine_key,
            img_path=img_path,
            ocr_text=ocr_text,
            cache=self._translator_cache,
            registry=self._translator_registry,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.error.connect(self._on_worker_error)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker_thread.finished.connect(self._worker_thread.deleteLater)
        self._worker_thread.start()

    def cancel_work(self):
        if not self._busy or not self._worker:
            return
        self._worker.cancel()
        self.lbl_loading.setText("已取消，正在收尾...")

    def _on_worker_finished(self, ocr_text: str, trans_text: str):
        if not ocr_text and not trans_text and self._busy:
            self._finish_worker()
            return
        self.txt_ocr.setPlainText(ocr_text)
        if ocr_text.startswith("[OCR 錯誤]"):
            self.txt_trans.setPlainText("OCR 失敗，請按「重新 OCR」再試一次。")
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
        self._finish_worker()

    def _on_worker_error(self, msg: str):
        self.txt_trans.setPlainText(f"[處理失敗] {msg}")
        self._finish_worker()

    def _finish_worker(self):
        self.lbl_loading.setText("處理中，請稍候...")
        self.lbl_loading.hide()
        self._set_busy(False)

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
            """)
        else:
            app.setPalette(app.style().standardPalette())
            app.setStyleSheet("")

    def closeEvent(self, event):
        try:
            keyboard.unhook_all_hotkeys()
        except Exception:
            pass
        return super().closeEvent(event)


