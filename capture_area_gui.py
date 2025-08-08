import sys, time, os
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QLabel, QTextEdit, QSplitter, QComboBox, QCheckBox
)
from PyQt5.QtCore import Qt, QRect
from PyQt5.QtGui import QPixmap
from PyQt5.QtGui import QFont,QPainter, QPen, QColor, QPalette

from PIL import Image
import pytesseract
# from googletrans import Translator
from deep_translator import GoogleTranslator
import keyboard                               
from PyQt5.QtCore import QTimer 
try:
    import google.generativeai as genai  
    _GEMINI_SDK_OK = True
except Exception:
    _GEMINI_SDK_OK = False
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
    def __init__(self, preprocess_fn, ocr_fn):

        super().__init__()
        self.setWindowTitle("OCR + Google 翻譯示範")
        self.resize(960, 700)

        
        QApplication.setStyle("Fusion") 

        # 全域快捷鍵： 截圖+OCR+翻譯
        hotkey_cut = 'alt+/'
        keyboard.add_hotkey(
            hotkey_cut,
            lambda: QTimer.singleShot(0, self.capture_and_translate)  # 切回 GUI 執行緒
        )  
        print(f"[Hotkey] 按 {hotkey_cut} 來截圖+OCR+翻譯")

        # ---- 子選取框 ----
        self.selector = TransparentSelector()
        self.selector.show()

        # ---- UI 元件 ----
        self.btn = QPushButton("截圖透明視窗範圍")
        self.btn.clicked.connect(self.capture_and_translate)

        self.preview = QLabel("(擷取結果縮圖)")       # 簡易預覽
        self.preview.setAlignment(Qt.AlignCenter)
        # >>> NEW: 預覽開關（預設關閉）
        self.chk_preview = QCheckBox("顯示截圖預覽")
        self.chk_preview.setChecked(False)
        self.preview.setVisible(False)  # 預設不顯示
        self.chk_preview.toggled.connect(self.preview.setVisible)  # 勾選=>顯示


        self.txt_ocr  = QTextEdit(); 
        # self.txt_ocr.setReadOnly(True)
        self.txt_ocr.setFont(QFont("Arial", 16))  # 設定字型與大小

        self.txt_trans= QTextEdit(); 
        # self.txt_trans.setReadOnly(True)
        self.txt_trans.setFont(QFont("Arial", 16))  # 設定字型與大小

        
        self.cbo_engine = QComboBox()
        self.cbo_engine.addItem("Gemini 1.5 Flash")
        self.cbo_engine.addItem("Google (deep_translator)")
        

        self.chk_dark = QCheckBox("深色模式")           
        self.chk_dark.stateChanged.connect(            
            lambda _: self.apply_theme("dark" if self.chk_dark.isChecked() else "light")
        )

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
        layout.addWidget(self.chk_preview)      # >>> NEW
        layout.addWidget(self.preview, stretch=0)
        layout.addWidget(QLabel("翻譯引擎："))
        layout.addWidget(self.cbo_engine)
        layout.addWidget(self.chk_dark)
        layout.addWidget(self.btn_retranslate)
        layout.addWidget(splitter, stretch=1)

        # Google 翻譯器實例（可重複用）
        self.translator = GoogleTranslator(source="auto", target="zh-TW")


        self.preprocess_fn = preprocess_fn   
        self.ocr_fn       = ocr_fn           

        # loading
        self.lbl_loading = QLabel("處理中，請稍候...")
        self.lbl_loading.setAlignment(Qt.AlignCenter)
        self.lbl_loading.setStyleSheet("color: red; font-size: 18px;")
        self.lbl_loading.hide()  # 預設不顯示
        layout.addWidget(self.lbl_loading) 
        
        self.apply_theme("dark")
        
        self.gemini_translator = None
        try:
            self.gemini_translator = GeminiTranslator()
        except Exception as e:
            # 沒設 key 或沒裝套件都先忽略，等選到 Gemini 時再報錯
            print(f"[Gemini 初始化略過] {e}")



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
    # def do_translate(self, text: str) -> str:
    #     if not text.strip():
    #         return ""
    #     try:
    #         return self.translator.translate(text)  # deep_translator 直接回傳 str
    #     except Exception as e:
    #         return f"[翻譯失敗] {e}"

    def do_translate(self, text: str) -> str:
        if not text.strip():
            return ""
        try:
            engine = self.cbo_engine.currentText()  
            if engine.startswith("Gemini"):         
                if not self.gemini_translator:
                    # 再試一次（使用者可能這時才設好環境變數）
                    try:
                        self.gemini_translator = GeminiTranslator()
                    except Exception as e:
                        return f"[翻譯失敗] {e}"
                return self.gemini_translator.translate(text, target="zh-TW")
            else:
                # 走原本 deep_translator
                return self.translator.translate(text)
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

    def apply_theme(self, mode: str):
        app = QApplication.instance()

        if mode == "dark":
            pal = QPalette()

            # 背景/基底
            pal.setColor(QPalette.Window,            QColor("#121212"))
            pal.setColor(QPalette.Base,              QColor("#1e1e1e"))
            pal.setColor(QPalette.AlternateBase,     QColor("#252525"))

            # 文字
            pal.setColor(QPalette.WindowText,        QColor("#e0e0e0"))
            pal.setColor(QPalette.Text,              QColor("#e0e0e0"))
            pal.setColor(QPalette.PlaceholderText,   QColor("#9a9a9a"))
            pal.setColor(QPalette.ButtonText,        QColor("#e0e0e0"))
            pal.setColor(QPalette.BrightText,        QColor("#ff4444"))

            # 元件
            pal.setColor(QPalette.Button,            QColor("#1f1f1f"))
            pal.setColor(QPalette.Highlight,         QColor("#3d6cb7"))
            pal.setColor(QPalette.HighlightedText,   QColor("#ffffff"))
            pal.setColor(QPalette.Link,              QColor("#64b5f6"))
            pal.setColor(QPalette.ToolTipBase,       QColor("#353535"))
            pal.setColor(QPalette.ToolTipText,       QColor("#e0e0e0"))

            app.setPalette(pal)

            # 少量補充樣式（讓分隔條/文字區更易讀）
            app.setStyleSheet("""
                QToolTip { color: #e0e0e0; background-color: #353535; border: 1px solid #5a5a5a; }
                QLabel, QCheckBox { color: #e0e0e0; }
                QTextEdit { background-color: #1e1e1e; color: #e0e0e0; selection-background-color: #3d6cb7; }
                QPushButton { background-color: #2a2a2a; }
                QPushButton:disabled { color: #777777; }
                QSplitter::handle { background: #3a3a3a; }
            """)
        else:
            # 還原成系統/樣式預設
            app.setPalette(app.style().standardPalette())
            app.setStyleSheet("")

    def closeEvent(self, event):
        # 清理全域熱鍵
        try:
            keyboard.unhook_all_hotkeys()     
        except Exception:
            pass
        return super().closeEvent(event)
        
    def capture_and_translate(self):
            self.lbl_loading.show()
            QApplication.processEvents()
            try:
                # ... 你的擷取流程 ...
                thumb = pix.scaled(420, 280, Qt.KeepAspectRatio, Qt.SmoothTransformation)

                # 一律更新縮圖，但是否顯示由勾選框決定
                self.preview.setPixmap(thumb)
                self.preview.setVisible(self.chk_preview.isChecked())  # >>> NEW

                # OCR + 翻譯 ...
            finally:
                self.lbl_loading.hide()

# --- 2) Gemini 翻譯小包裝類別 ---
class GeminiTranslator:  
    def __init__(self, api_key: str = None, model: str = "gemini-1.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY 未設定")
        if not _GEMINI_SDK_OK:
            raise RuntimeError("未安裝 google-generativeai 套件")
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model)

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if not text.strip():
            return ""
        prompt = (
            f"Translate the following text into {target}.\n"
            f"- Preserve line breaks, formatting, punctuation, and code blocks.\n"
            f"- Output only the translation, no explanations.\n\n"
            f"-----\n{text}\n-----"
        )
        resp = self.model.generate_content(prompt)
        return (resp.text or "").strip()