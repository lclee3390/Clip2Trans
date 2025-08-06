import sys
from capture_area_gui import MainWindow
import cv2
import numpy as np
import pytesseract
from matplotlib import pyplot as plt
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout, QLabel
)
from capture_area_gui import MainWindow
import re


# 若 tesseract 不在 PATH，取消下一行註解自行指定
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ----------- 影像預處理 -------------------------------------------------
def preprocess(img_path: str,
               sat_max: int = 70,        # 允許的最大飽和度 (S)
               val_min: int = 120,       # 最低亮度門檻 (V)
               min_area: int = 30,       # 小於此面積的連通塊視為雜點
               debug: bool = False) -> np.ndarray:
    """
    只保留「亮且低彩」的像素 (字幕本體)，回傳黑字白底二值圖
    """
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ── 1. 依 V 與 S 做顏色過濾 ─────────────────────────────
    lower = np.array([0, 0, val_min])
    upper = np.array([180, sat_max, 255])
    mask = cv2.inRange(hsv, lower, upper)         # 白底黑字

    # ── 2. 形態學閉運算：填補筆畫內洞、連接斷裂 ───────────
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ── 3. 去除極小雜點 (connected-components filter) ───────
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num):                      # 0 是背景
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0

    # ── 4. 翻色：黑字白底 (Tesseract 預設偏好) ────────────────
    processed = cv2.bitwise_not(mask)

    # ── 5. 必要時放大到約 300 DPI，字體越大辨識越好 ───────
    h, w = processed.shape
    if max(h, w) < 1500:
        processed = cv2.resize(processed, None, fx=2, fy=2,
                               interpolation=cv2.INTER_CUBIC)

    if debug:
        plt.figure(figsize=(10, 6))
        plt.imshow(processed, cmap='gray')
        plt.title('Pre-processed (black text, white bg)')
        plt.axis('off')
        plt.show()

    return processed


# ----------- OCR --------------------------------------------------------
def ocr_image(img: np.ndarray,
              psm: int = 6) -> str:
    """
    用 Tesseract 做 OCR，預設把整塊影像視為段落 (psm=6)。
    若版面很零散可改 11 (sparse text)。
    """
    cfg = f'--oem 3 --psm {psm} -l eng -c preserve_interword_spaces=1'
    # return pytesseract.image_to_string(img, config=cfg)
    raw = pytesseract.image_to_string(img, config=cfg)
    return merge_lines(raw)     
def merge_lines(text: str) -> str:
    """把 Tesseract 的逐行輸出合併成流暢段落"""
    # 1. 去掉前後空白 & 空行
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    merged = []
    sentence_end = re.compile(r'[.!?…"\':;]$')   # 句尾標點
    for line in lines:
        if not merged:
            merged.append(line)
            continue

        prev = merged[-1]
        # 2a. 前一行以 - 結尾代表單字被拆行，直接黏合
        if prev.endswith('-'):
            merged[-1] = prev[:-1] + line
        # 2b. 前一行是句號結尾 → 斷段落
        elif sentence_end.search(prev):
            merged.append(line)
        # 2c. 其他→用空格接在一起
        else:
            merged[-1] = prev + ' ' + line

    return '\n'.join(merged)


# if __name__ == "__main__":
#     # proc = preprocess("test.png", debug=True)   # 這裡可試著調 sat_max / val_min
#     # text = ocr_image(proc, psm=6)
#     # print("===== OCR Result =====")
#     # print(text)

#     app = QApplication(sys.argv)
#     win = MainWindow()
#     win.show()
#     sys.exit(app.exec_())


if __name__ == "__main__":
    app = QApplication(sys.argv)
    # 把函式當 callback 傳給 GUI
    win = MainWindow(preprocess, ocr_image)
    win.show()
    sys.exit(app.exec_())