import sys, time, os
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout,
    QLabel, QTextEdit, QSplitter, QComboBox, QCheckBox, QHBoxLayout, QFrame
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

import requests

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
        self.cbo_engine.addItem("Gemini")
        self.cbo_engine.addItem("Perplexity")
        self.cbo_engine.addItem("OpenRouter")
        self.cbo_engine.addItem("Google (deep_translator)")

        self.chk_dark = QCheckBox("深色模式")
        self.chk_dark.stateChanged.connect(
            lambda _: self.apply_theme("dark" if self.chk_dark.isChecked() else "light")
        )

        self.chk_dark.setChecked(True)  # 預設深色模式

        self.btn_retranslate = QPushButton("重新翻譯")
        self.btn_retranslate.clicked.connect(self.retranslate)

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

        # ---- 翻譯器實例／函式注入 ----
        self.translator = GoogleTranslator(source="auto", target="zh-TW")
        self.preprocess_fn = preprocess_fn
        self.ocr_fn = ocr_fn

        # ---- 主題＋Gemini ----
        # self.apply_theme("dark")

        # gemini
        self.gemini_translator = None
        try:
            self.gemini_translator = GeminiTranslator()
        except Exception as e:
            print(f"[Gemini 初始化略過] {e}")

        # perplexity
        self.perplexity_translator = None
        try:
            self.perplexity_translator = PerplexityTranslator()
        except Exception as e:
            print(f"[Perplexity 初始化略過] {e}")

        # openrouter
        self.openrouter_translator = None
        try:
            self.openrouter_translator = OpenRouterTranslator()
        except Exception as e:
            print(f"[OpenRouter 初始化略過] {e}")

        # ======
        QTimer.singleShot(0, lambda: outer_split.setSizes([0, self.width()]))


    # -------- 核心流程：截圖 → OCR → 翻譯 --------
    def capture_and_translate(self):
        self.lbl_loading.show()
        QApplication.processEvents()
        try:
            geom = self.selector.geometry()
            screen = QApplication.primaryScreen()

            # 避免截到紅框
            self.selector.hide(); QApplication.processEvents()
            pix = screen.grabWindow(0, geom.x(), geom.y(), geom.width(), geom.height())
            self.selector.show()

            # 存檔
            out_dir = Path.cwd() / "captures"; out_dir.mkdir(exist_ok=True)
            filename = out_dir / f"capture_{time.strftime('%Y%m%d_%H%M%S')}.png"
            pix.save(str(filename))
            print(f"Saved → {filename}")

            # 縮圖（無論是否顯示，都先更新資料）
            thumb = pix.scaled(520, 320, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.preview.setPixmap(thumb)
            self.preview.setVisible(self.chk_preview.isChecked())

            # OCR
            ocr_text = self.do_ocr(filename)
            self.txt_ocr.setPlainText(ocr_text)

            # 翻譯
            trans_text = self.do_translate(ocr_text)
            self.txt_trans.setPlainText(trans_text)

            # 紀錄到文字檔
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
            
        finally:
            self.lbl_loading.hide()

    # ----------- OCR 工具函式 -----------
    def do_ocr(self, img_path: Path) -> str:
        try:
            processed = self.preprocess_fn(str(img_path))
            text = self.ocr_fn(processed)
            return text.strip()
        except Exception as e:
            return f"[OCR 錯誤] {e}"

    # ----------- 翻譯工具函式 -----------
    def do_translate(self, text: str) -> str:
        if not text.strip():
            return ""
        try:
            engine = self.cbo_engine.currentText()
            if engine.startswith("Gemini"):
                if not self.gemini_translator:
                    try:
                        self.gemini_translator = GeminiTranslator()
                    except Exception as e:
                        return f"[翻譯失敗-gemini] {e}"
                return self.gemini_translator.translate(text, target="zh-TW")
            elif engine.startswith("Perplexity"):
                perplexity_translator = PerplexityTranslator()
                if not perplexity_translator:
                    try:
                        perplexity_translator = PerplexityTranslator()
                    except Exception as e:
                        return f"[翻譯失敗-perp] {e}"
                return self.perplexity_translator.translate(text, target="zh-TW")
            elif engine.startswith("OpenRouter"):
                openrouter_translator = OpenRouterTranslator()
                if not openrouter_translator:
                    try:
                        openrouter_translator = OpenRouterTranslator()
                    except Exception as e:
                        return f"[翻譯失敗-or] {e}"
                return self.openrouter_translator.translate(text, target="zh-TW")
            else:
                return self.translator.translate(text)
        except Exception as e:
            return f"[翻譯失敗] {e}"

    def retranslate(self):
        self.lbl_loading.show()
        QApplication.processEvents()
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


class GeminiTranslator:  
    def __init__(self, api_key: str = None, model: str = "gemini-2.5-flash-lite"):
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
            f"Translate the following OCR-extracted text into {target}.\n"
            f"- This text is from OCR and may contain recognition errors; make small corrections when necessary to ensure natural and accurate meaning.\n"
            f"- Preserve line breaks, formatting, punctuation, and code blocks.\n"
            f"- Output only the translation, no explanations.\n\n"
            f"-----\n{text}\n-----"
        )
        resp = self.model.generate_content(prompt)
        return (resp.text or "").strip()
    
class PerplexityTranslator:
    def __init__(self, api_key: str = None, model: str = "sonar"):
        """
        model: 你可以傳你想用的 Perplexity 模型名稱
        # Available options: sonar, sonar-pro, sonar-deep-research, sonar-reasoning, sonar-reasoning-pro 
        """
        self.api_key = api_key or os.getenv("PERPLEXITY_API_KEY")
        if not self.api_key:
            raise RuntimeError("PERPLEXITY_API_KEY 未設定")
        self.model = model
        # Perplexity Chat Completion endpoint
        self.api_url = "https://api.perplexity.ai/chat/completions"

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if not text.strip():
            return ""

        # 構造 prompt：你可以改這部分讓輸出更符合你要的格式
        prompt = (
            f"Translate the following OCR-extracted text into {target}.\n"
            f"- The text may contain OCR errors; correct them if obvious, but preserve meaning.\n"
            f"- Keep line breaks, formatting, punctuation, code blocks.\n"
            f"- Output only the translation, no extra explanation.\n\n"
            f"-----\n{text}\n-----"
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [
                # 你可以加 system prompt 或 context prompt
                {"role": "system", "content": "You are a translator assistant."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        }

        resp = requests.post(self.api_url, json=payload, headers=headers)
        if resp.status_code != 200:
            # 可加更多錯誤處理：重試、log、回傳空字串或 raise
            raise RuntimeError(f"Perplexity API 呼叫錯誤：{resp.status_code}, {resp.text}")

        j = resp.json()
        # 根據 API 回傳結構提取答案
        # 官方 Quickstart 的例子就是 result["choices"][0]["message"]["content"] :contentReference[oaicite:0]{index=0}
        content = j.get("choices", [])[0].get("message", {}).get("content", "")
        return content.strip()


class OpenRouterTranslator:
    """
    以 OpenRouter 統一 API 呼叫各家模型（預設用 Perplexity 的 Sonar）。
    需要環境變數：
      - OPENROUTER_API_KEY（必填）
      - OPENROUTER_REFERRER（選填，用於 OpenRouter 排行曝光/辨識）
      - OPENROUTER_TITLE（選填，用於 OpenRouter 排行曝光/辨識）
    qwen/qwen3-30b-a3b:free
    openai/gpt-oss-120b:free
    x-ai/grok-4-fast:free
    deepseek/deepseek-chat-v3.1:free
    """
    def __init__(self, api_key: str = None, model: str = "deepseek/deepseek-chat-v3.1:free"):
        # 模型 ID 需用 OpenRouter 的格式，例如 "perplexity/sonar", "perplexity/sonar-pro"
        # 其他模型與價格/上下文可在 models 目錄查詢
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY 未設定")
        self.model = model
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"

        # 建議加的可選 header：HTTP-Referer / X-Title
        self.http_referer = os.getenv("OPENROUTER_REFERRER", "https://local-app")
        self.app_title = os.getenv("OPENROUTER_TITLE", "Clip2Trans")

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if not text.strip():
            return ""

        prompt = (
            f"Translate the following OCR-extracted text into {target}.\n"
            f"- The text may contain OCR errors; correct them if obvious, but preserve meaning.\n"
            f"- Keep line breaks, formatting, punctuation, and code blocks.\n"
            f"- Output only the translation, no extra explanation.\n\n"
            f"-----\n{text}\n-----"
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            # 可選但推薦
            "HTTP-Referer": self.http_referer,
            "X-Title": self.app_title,
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a translator assistant."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,   # 需要串流可設 True，見下方備註
        }

        resp = requests.post(self.api_url, headers=headers, json=payload, timeout=60)
        if resp.status_code != 200:
            raise RuntimeError(f"OpenRouter API 呼叫錯誤：{resp.status_code}, {resp.text}")

        j = resp.json()
        return j.get("choices", [])[0].get("message", {}).get("content", "").strip()
