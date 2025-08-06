import sys, time, os
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QLabel, QTextEdit, QSplitter
)
from PyQt5.QtCore import Qt, QRect
# from PyQt5.QtGui import QPixmap
from PyQt5.QtGui import QFont,QPainter, QPen, QColor

from PIL import Image
import pytesseract
# from googletrans import Translator
from deep_translator import GoogleTranslator


# ------------------ 半透明選取框 ------------------

class TransparentSelector(QWidget):
    def __init__(self):
        super().__init__(flags=Qt.Tool | Qt.WindowStaysOnTopHint)
        self.setWindowTitle("選取區")
        self.setWindowOpacity(0.25)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setStyleSheet("background:rgba(0,0,0,80); border:2px dashed red;")
        self.setGeometry(200, 150, 400, 300)

    def paintEvent(self, event):
        painter = QPainter(self)
        pen = QPen(QColor("red"))
        pen.setWidth(4)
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
    # def __init__(self):
    def __init__(self, preprocess_fn, ocr_fn):

        super().__init__()
        self.setWindowTitle("OCR + Google 翻譯示範")
        self.resize(960, 700)

        # ---- 子選取框 ----
        self.selector = TransparentSelector()
        self.selector.show()

        # ---- UI 元件 ----
        self.btn = QPushButton("截圖透明視窗範圍")
        self.btn.clicked.connect(self.capture_and_translate)

        self.preview = QLabel("(擷取結果縮圖)")       # 簡易預覽
        self.preview.setAlignment(Qt.AlignCenter)

        self.txt_ocr  = QTextEdit(); 
        # self.txt_ocr.setReadOnly(True)
        self.txt_ocr.setFont(QFont("Arial", 16))  # 設定字型與大小

        self.txt_trans= QTextEdit(); 
        # self.txt_trans.setReadOnly(True)
        self.txt_trans.setFont(QFont("Arial", 16))  # 設定字型與大小

        
        # 翻譯 button
        self.btn_retranslate = QPushButton("重新翻譯")
        self.btn_retranslate.clicked.connect(self.retranslate)

        # splitter 讓上下兩個文字框可拖曳調整比例
        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self.txt_ocr)
        splitter.addWidget(self.txt_trans)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)

        # 排版
        layout = QVBoxLayout(self)
        layout.addWidget(self.btn)
        layout.addWidget(self.preview, stretch=0)
        layout.addWidget(self.btn_retranslate)
        layout.addWidget(splitter, stretch=1)

        # Google 翻譯器實例（可重複用）
        # self.translator = GoogleTranslator()
        # self.translator = GoogleTranslator(source="auto", target="zh-tw")
        self.translator = GoogleTranslator(source="auto", target="zh-TW")


        self.preprocess_fn = preprocess_fn   
        self.ocr_fn       = ocr_fn           

        # loading
        self.lbl_loading = QLabel("處理中，請稍候...")
        self.lbl_loading.setAlignment(Qt.AlignCenter)
        self.lbl_loading.setStyleSheet("color: red; font-size: 18px;")
        self.lbl_loading.hide()  # 預設不顯示
        layout.addWidget(self.lbl_loading)  # 放在 preview 下方或最下方



    # -------- 核心流程：截圖 → OCR → 翻譯 --------
    def capture_and_translate(self):
        
        self.lbl_loading.show()
        QApplication.processEvents()  # 讓 UI 立即更新
        
        try:
            geom = self.selector.geometry()
            screen = QApplication.primaryScreen()

            # 暫時隱藏選取框，避免截到紅框
            self.selector.hide(); QApplication.processEvents()

            pix = screen.grabWindow(
                0, geom.x(), geom.y(), geom.width(), geom.height()
            )

            self.selector.show()   # 截完馬上顯示回來

            # 存檔
            out_dir = Path.cwd() / "captures"; out_dir.mkdir(exist_ok=True)
            filename = out_dir / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
            pix.save(str(filename))
            print(f"Saved → {filename}")

            # 預覽縮圖
            thumb = pix.scaled(420, 280, Qt.KeepAspectRatio,
                            Qt.SmoothTransformation)
            self.preview.setPixmap(thumb)

            # --- OCR ---
            ocr_text = self.do_ocr(filename)
            self.txt_ocr.setPlainText(ocr_text)

            # --- Google 翻譯 ---
            trans_text = self.do_translate(ocr_text)  # 目標：繁中
            self.txt_trans.setPlainText(trans_text)
                
        finally:
            self.lbl_loading.hide()

    # ------ OCR 工具函式 ------
    def do_ocr(self, img_path: Path, lang: str = "eng") -> str:
        """使用 Tesseract 擷取文字"""
        try:
            text = pytesseract.image_to_string(
                Image.open(img_path), lang=lang
            )
            return text.strip()
        except Exception as e:
            return f"[OCR 錯誤] {e}"

    # ------ 翻譯工具函式 ------
    def do_translate(self, text: str, dest: str = "zh-TW") -> str:
        """呼叫 Google 翻譯 API（非官方 googletrans）"""
        if not text.strip():
            return ""
        try:
            # res = self.translator.translate(text, dest=dest)
            # res = GoogleTranslator(source='auto', target=dest).translate(text)
            res = self.translator.translate(text)

            return res.text
        except Exception as e:
            return f"[翻譯失敗] {e}"
    # ----------- OCR 工具函式（改用注入的函式）-----------
    def do_ocr(self, img_path: Path) -> str:
        try:
            # 1. 預處理（回傳黑字白底的 ndarray）
            processed = self.preprocess_fn(str(img_path))
            # 2. OCR
            text = self.ocr_fn(processed)
            return text.strip()
        except Exception as e:
            return f"[OCR 錯誤] {e}"

    # ----------- 翻譯工具函式（修掉 .text 屬性錯誤）-----------
    def do_translate(self, text: str) -> str:
        if not text.strip():
            return ""
        try:
            return self.translator.translate(text)  # deep_translator 直接回傳 str
        except Exception as e:
            return f"[翻譯失敗] {e}"
        
    def retranslate(self):
        self.lbl_loading.show()
        QApplication.processEvents()  # 更新 UI

        try:
            ocr_text = self.txt_ocr.toPlainText()
            trans_text = self.do_translate(ocr_text)
            self.txt_trans.setPlainText(trans_text)
        finally:
            self.lbl_loading.hide()
