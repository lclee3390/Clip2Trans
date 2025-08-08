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

def preprocess2(
    img_path: str,
    sat_max_white: int = 70,      # 白字容許最大飽和度
    val_min_white: int = 160,     # 白字最低亮度
    blue_h_low: int = 100,        # 藍字 H 下界 (0–179)
    blue_h_high: int = 130,       # 藍字 H 上界
    blue_s_min: int = 60,         # 藍字最低飽和度
    blue_v_min: int = 120,        # 藍字最低亮度
    min_area: int = 30,
    debug: bool = False
) -> np.ndarray:
    img = cv2.imread(img_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---- 1) 白色字幕遮罩 --------------------------------------------------
    lower_white = np.array([0, 0, val_min_white])
    upper_white = np.array([180, sat_max_white, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    # ---- 2) 藍色高亮遮罩 --------------------------------------------------
    lower_blue = np.array([90,  30,  90])   # H ↓ 10、S ↓ 30、V ↓ 30
    upper_blue = np.array([140, 255, 255])  # H ↑ 10
    mask_blue  = cv2.inRange(hsv, lower_blue, upper_blue)

    # ---- 3) 兩遮罩 OR 合併 -------------------------------------------------
    mask = cv2.bitwise_or(mask_white, mask_blue)

    # ---- 4) 形態學閉運算：補筆畫破洞 -------------------------------------
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ---- 5) 去除超小雜點 ---------------------------------------------------
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask[labels == i] = 0

    

    # ---- 6) 翻色：黑字白底 --------------------------------------------------
    processed = cv2.bitwise_not(mask)

    # ---- 7) (可選) 放大 -----------------------------------------------------
    h, w = processed.shape
    if max(h, w) < 1500:
        processed = cv2.resize(processed, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    if debug:
        # plt.figure(figsize=(10, 6))
        # plt.imshow(processed, cmap='gray')
        # plt.title('Mask after dual-channel filtering')
        # plt.axis('off')
        # plt.show()
        
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("orig"); plt.axis('off')
        plt.subplot(1, 2, 2); plt.imshow(processed, cmap='gray'); plt.title("mask(inverted)"); plt.axis('off')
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


DEBUG = False

if __name__ == "__main__":

    if DEBUG:
        proc = preprocess("test4.png", debug=True)   # 這裡可試著調 sat_max / val_min
        text = ocr_image(proc, psm=6)
        print("===== OCR Result =====")
        print(text)

    else:
        app = QApplication(sys.argv)
        # 把函式當 callback 傳給 GUI
        win = MainWindow(preprocess, ocr_image)
        win.show()
        sys.exit(app.exec_())