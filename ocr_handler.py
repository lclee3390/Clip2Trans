
import csv
from choice_badges import restore_choices
from ocr_ellipsis import restore_ellipsis
import cv2
import numpy as np
import pytesseract
from matplotlib import pyplot as plt
import re


from pathlib import Path
from shutil import which

_default_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if not which("tesseract") and _default_tesseract.is_file():
    pytesseract.pytesseract.tesseract_cmd = str(_default_tesseract)


# ----------- 影像預處理 -------------------------------------------------
def _cuts_dialogue(img, top, bottom):
    """Look for aligned character components outside the proposed band."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ink = (cv2.inRange(hsv, (0, 0, 180), (180, 35, 255))
           | cv2.inRange(hsv, (9, 210, 170), (17, 255, 255))
           | cv2.inRange(hsv, (100, 55, 98), (115, 150, 255)))
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    _, y, width, height, area = stats.T
    glyphs = ((height >= 8) & (height <= max(50, len(img) // 10))
              & (width >= 2) & (width < 2 * height) & (area > .08 * width * height))
    outside = glyphs & ((y < top) | (y + height > bottom))
    if not outside.any():
        return False
    # Several letters ending on the same baseline are stronger evidence
    # of lost dialogue than the isolated highlights of a busy background.
    ends = np.bincount((y + height)[outside], minlength=len(img) + 1)
    return np.convolve(ends, np.ones(5), "valid").max() >= 6


def detect_subtitle_roi(
    img: np.ndarray,
    search_start_ratio: float = 0.35,
    search_end_ratio: float = 0.95,
    band_ratio: float = 0.22,
    padding: int = 0,
) -> tuple | None:
    h, w = img.shape[:2]
    if h < 60 or w < 60:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = max(15, (min(h, w) // 30) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, max(3, k // 2)))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    # Keep light and dark strokes separate. Adding both fills letter gaps.
    def stroke_scores(channel):
        _, mask = cv2.threshold(channel[start:end], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        edges = np.count_nonzero(mask[:, 1:] != mask[:, :-1], axis=1)
        return np.where((edges >= 6) & (mask.mean(1) < 215), edges, 0)

    start, end = int(h * search_start_ratio), int(h * search_end_ratio)
    if not 0 <= start < end <= h:
        return None
    band_h = min(h, max(40, int(h * band_ratio)))
    # Count stroke edges instead of bright pixels so bars do not win.
    scores = np.maximum(stroke_scores(tophat), stroke_scores(blackhat))
    span = min(band_h, len(scores))
    sums = np.convolve(scores, np.ones(span), "valid")
    best = int(sums.argmax())
    window = scores[best:best + span]
    outside = np.concatenate((scores[:best], scores[best + span:]))
    baseline = outside.mean() if outside.size else 0
    if window.mean() < max(1.0, 1.6 * baseline) or np.count_nonzero(window) < 5:
        return None
    active = np.flatnonzero(window >= .35 * window.max())
    center = start + best + int((active[0] + active[-1]) // 2)
    top = min(h - band_h, max(0, center - band_h // 2))
    padding = max(0, int(padding))
    y1, y2 = max(0, top - padding), min(h, top + band_h + padding)
    # Respect a manually restricted search range, including top-only crops.
    if (search_start_ratio, search_end_ratio) == (0.35, 0.95) and _cuts_dialogue(img, y1, y2):
        return None
    return (0, y1, w, y2 - y1)


def detect_subtitle_roi_path(
    img_path: str,
    search_start_ratio: float = 0.35,
    search_end_ratio: float = 0.95,
    band_ratio: float = 0.22,
    padding: int = 0,
) -> tuple | None:
    img = cv2.imread(img_path)
    if img is None:
        return None
    return detect_subtitle_roi(
        img,
        search_start_ratio=search_start_ratio,
        search_end_ratio=search_end_ratio,
        band_ratio=band_ratio,
        padding=padding,
    )


def _read_region(img_path, roi, auto_roi):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"無法讀取圖片 {img_path}")
    if auto_roi and roi is None:
        roi = detect_subtitle_roi(img)
    if roi is None:
        return img
    x, y, w, h = roi
    return img[y:y + h, x:x + w]


def _suppress_advance_arrows(mask, paper, stats):
    """The silver advance marker tapers from a tall left edge to a centered tip."""
    width, height, area = stats[:, 2:].T
    candidates = ((height >= 16) & (width >= 14) & (width <= 1.25 * height)
                  & (width >= .45 * height) & (area >= .57 * width * height)
                  & (area <= .79 * width * height))
    for x, y, w, h, _ in stats[candidates].tolist():
        tile = paper[y:y+h, x:x+w]
        profile = cv2.resize(tile, (5, 1), interpolation=cv2.INTER_AREA)[0].astype(int)
        if profile[0] < 230 or profile[-1] > 130 or np.any(np.diff(profile) > -10):
            continue
        # Keep ordinary chevrons, solid rectangles and off-centre wedges.
        tip = np.flatnonzero(tile[:, -max(1, w // 8):].any(axis=1))
        if tip.size and abs(tip.mean() / h - .5) < .12:
            mask[y:y+h, x:x+w] = 0


def _has_page_fold(value):
    height = len(value)
    strip = value[height // 3:height - height // 5]
    profile = cv2.resize(strip, (9, 1), interpolation=cv2.INTER_AREA)[0].astype(int)
    # The turning sheet can cover the central seam, leaving shadows to either side.
    fold = min(profile[3:6])
    return (85 <= fold <= 200 and min(profile[1], profile[7]) > fold + 30
            and min(profile[0], profile[8]) > fold + 10
            and max(profile[3:6]) - fold < 65)


def _suppress_autoplay(mask, hsv):
    # A capture can cut off the bottom border of the gold status panel.
    height, width = mask.shape
    x0, y0 = width // 2, 3 * height // 4
    gold = cv2.inRange(hsv[y0:, x0:], (15, 220, 215), (23, 255, 255))
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(gold)[2][1:].tolist():
        if not (w >= 80 and 4 * h <= w <= 15 * h):
            continue
        panel = gold[y:y+h, x:x+w] > 0
        border = max(2, h // 5)
        if (panel[:border].mean(axis=1).max() > .95
                and panel[:, :border].mean(axis=0).max() > .85
                and panel[:, -border:].mean(axis=0).max() > .85
                and panel.mean() < .65):
            mask[y0+y:y0+y+h, x0+x:x0+x+w] = 0


def _suppress_game_icons(mask, hsv):
    """Remove advance arrows and paired pages with a shaded fold before OCR."""
    # Use a stable threshold here even when the OCR mask merges the pages.
    paper = cv2.inRange(hsv, (0, 0, 160), (180, 70, 255))
    stats = cv2.connectedComponentsWithStats(paper, connectivity=8)[2][1:]
    _suppress_advance_arrows(mask, paper, stats)
    _suppress_autoplay(mask, hsv)
    widths, heights, areas = stats[:, 2:].T
    # Mid-turn, both leaves form one component. Its lower edge dips in the
    # middle, while the top is indented or occupied by a narrow turning page.
    joined = ((heights >= 18) & (widths >= .77 * heights) & (widths <= heights)
              & (areas > .62 * widths * heights) & (areas < .86 * widths * heights))
    for x, y, w, h, _ in stats[joined].tolist():
        tile = paper[y:y+h, x:x+w]
        grid = cv2.resize(tile, (3, 5), interpolation=cv2.INTER_AREA).astype(int)
        if (grid[0, 1] < 90 and grid[-1, 1] > max(grid[-1, 0], grid[-1, 2]) + 50
                and _has_page_fold(hsv[y:y+h, x:x+w, 2])):
            pad = round(.12 * h)
            mask[max(0, y-pad):y+h+pad, max(0, x-pad):x+w+pad] = 0

    plausible = ((heights >= 14) & (widths >= .30 * heights)
                 & (widths <= .55 * heights)
                 & (areas >= .66 * widths * heights) & (areas < .96 * widths * heights))
    pages = sorted(stats[plausible, :4].tolist())
    for i, (x, y, w, h) in enumerate(pages):
        for j in range(i + 1, len(pages)):
            rx, ry, rw, rh = pages[j]
            gap = rx - (x + w)
            if gap > .28 * h:
                break
            if gap < .025 * h or not (.7 * w <= rw <= 1.3 * w and .8 * h <= rh <= 1.2 * h):
                continue
            top, bottom = min(y, ry), max(y + h, ry + rh)
            right = rx + rw
            if abs(y - ry) > .22 * h or abs(y + h - ry - rh) > .15 * h:
                continue
            if not _has_page_fold(hsv[top:bottom, x:right, 2]):
                continue
            pad = round(.16 * h)
            mask[max(0, top - pad):bottom + pad, max(0, x - pad):right + pad] = 0


def _scale_image(image, scale):
    if scale not in range(5):
        raise ValueError("放大倍率須為自動或 1 至 4 倍")
    factor = scale or (2 if max(image.shape) < 1500 else 1)
    if factor == 1:
        return image
    if image.size * factor ** 2 > 64_000_000:
        raise ValueError("放大後圖片過大，請降低倍率或縮小擷取範圍")
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def _filter_components(mask, min_area, core=None, core_fraction=0):
    """Filter by connected stroke area, optionally requiring strong seed pixels."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    if core is not None:
        support = np.bincount(labels[core > 0], minlength=count)
        keep &= support >= np.maximum(2, stats[:, cv2.CC_STAT_AREA] * core_fraction)
    return keep[labels].astype(np.uint8) * 255


def preprocess(
            img_path: str,
            sat_max: int = 70,        # 允許的最大飽和度 (S)
            val_min: int = 120,       # 最低亮度門檻 (V)
            min_area: int = 30,       # 小於此面積的連通塊視為雜點
            morph_kernel: int = 3,
            morph_close_iter: int = 2,
            auto_roi: bool = False,
            debug: bool = False,
            roi=None, scale: int = 0) -> np.ndarray:
    """
    只保留「亮且低彩」的像素 (字幕本體)，回傳黑字白底二值圖
    """
    img = _read_region(img_path, roi, auto_roi)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ── 1. 依 V 與 S 做顏色過濾 ─────────────────────────────
    lower = np.array([0, 0, val_min])
    upper = np.array([180, sat_max, 255])
    mask = cv2.inRange(hsv, lower, upper)         # 白底黑字

    # ── 2. 形態學閉運算：填補筆畫內洞、連接斷裂 ───────────
    k = max(1, int(morph_kernel))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(morph_close_iter))

    # ── 3. 去除極小雜點 (connected-components filter) ───────
    mask = _filter_components(mask, min_area)

    # ── 4. 翻色：黑字白底 (Tesseract 預設偏好) ────────────────
    _suppress_game_icons(mask, hsv)
    processed = cv2.bitwise_not(mask)

    processed = _scale_image(processed, scale)

    if debug:
        plt.figure(figsize=(10, 6))
        plt.imshow(processed, cmap='gray')
        plt.title('Pre-processed (black text, white bg)')
        plt.axis('off')
        plt.show()

    return processed

def _choice_text(hsv):
    """Recover saturated orange options and red selection labels, not brown scenery."""
    orange = cv2.inRange(hsv, (9, 210, 125), (17, 255, 255))
    core = cv2.inRange(hsv, (11, 225, 195), (16, 255, 255))
    if cv2.countNonZero(core) < 40:
        return np.zeros_like(core)
    red = cv2.inRange(hsv, (0, 225, 180), (3, 255, 255))
    return _filter_components(orange | red, 4, core | red)


def _highlight_strokes(hsv, blue, seed_value=98):
    # Dim text has a flat ink colour inside each stroke. Require a locally
    # uniform core to avoid promoting similarly coloured background texture.
    kernel = np.ones((2, 2), np.uint8)
    spread = cv2.morphologyEx(hsv, cv2.MORPH_GRADIENT, kernel)
    flat = cv2.inRange(spread, (0, 0, 0), (0, 0, 0))
    bright = cv2.inRange(hsv, (0, 0, 145), (180, 255, 255))
    ink = cv2.inRange(hsv, (0, 0, seed_value), (180, 255, 255))
    core = (flat & cv2.erode(blue, kernel) & ink) | bright
    return _filter_components(blue, 4, core, core_fraction=.25)


def preprocess2(
    img_path: str,
    sat_max_white: int = 70,      # 白字容許最大飽和度
    val_min_white: int = 160,     # 白字最低亮度
    blue_h_low: int = 100,        # 藍字 H 下界 (0–179)
    blue_h_high: int = 130,       # 藍字 H 上界
    blue_s_min: int = 60,         # 藍字最低飽和度
    blue_v_min: int = 90,        # 藍字最低亮度
    min_area: int = 9,
    morph_kernel: int = 3,
    morph_close_iter: int = 1,
    auto_roi: bool = False,
    debug: bool = False,
    roi=None,
    scale: int = 0,
) -> np.ndarray:
    img = _read_region(img_path, roi, auto_roi)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # ---- 1) 白色字幕遮罩 --------------------------------------------------
    lower_white = np.array([0, 0, val_min_white])
    upper_white = np.array([180, sat_max_white, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    # ---- 2) 藍色高亮遮罩 --------------------------------------------------
    lower_blue = np.array([blue_h_low, blue_s_min, blue_v_min])
    upper_blue = np.array([blue_h_high, 255, 255])
    mask_blue  = cv2.inRange(hsv, lower_blue, upper_blue)

    # ---- 3) 兩遮罩 OR 合併 -------------------------------------------------
    seeded_blue = _highlight_strokes(hsv, mask_blue, min(98, blue_v_min + 8))
    mask = mask_white | seeded_blue | _choice_text(hsv)

    # ---- 4) 形態學閉運算：補筆畫破洞 -------------------------------------
    k = max(1, int(morph_kernel))
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(morph_close_iter))

    # ---- 5) 去除超小雜點 ---------------------------------------------------
    mask = _filter_components(mask, min_area)

    

    # ---- 6) 翻色：黑字白底 --------------------------------------------------
    _suppress_game_icons(mask, hsv)
    processed = cv2.bitwise_not(mask)

    processed = _scale_image(processed, scale)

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


def preprocess3(
    img_path: str,
    auto_roi: bool = False,
    clahe_clip: float = 3.0,
    clahe_grid: int = 8,
    morph_close_iter: int = 0,
    morph_dilate_iter: int = 0,
    debug: bool = False,
    roi=None,
    scale: int = 0,
    min_area: int = 9,
) -> np.ndarray:
    """
    適用：白字/亮色字（含藍/橘）＋暗背景＋陰影的遊戲文字。
    回傳：黑字白底二值圖（Tesseract 友善）。
    """
    img = _read_region(img_path, roi, auto_roi)
    h, w = img.shape[:2]

    # 1) L 通道 + CLAHE，做亮度規一化
    lab  = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L    = lab[:, :, 0]
    clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_grid), int(clahe_grid)))
    Lc   = clahe.apply(L)

    # 2) White Top-hat 擷取「亮小物體」（文字筆畫），做成 text-likeliness
    k = max(9, (min(h, w)//60) | 1)  # 依影像大小調 kernel（需為奇數）
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    toph = cv2.morphologyEx(Lc, cv2.MORPH_TOPHAT, kernel)
    _, th_otsu = cv2.threshold(toph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 3) HSV： (a) 白/灰亮字；(b) 亮色字（藍/橘），再以 text-likeliness 過濾
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask_white  = cv2.inRange(hsv, (0,   0, 170), (180, 90, 255))          # 低飽和 + 高亮
    mask_blue   = cv2.inRange(hsv, (90, 70, 120), (140, 255, 255))         # 藍系亮字
    mask_orange = cv2.inRange(hsv, (5,  80, 120), (25,  255, 255))         # 橘系亮字
    mask_color  = cv2.bitwise_or(mask_blue, mask_orange)
    mask_color  = cv2.bitwise_and(mask_color, th_otsu)                     # 只留像文字的部分

    # The dark blue key words can fall below the luminance threshold.
    blue = cv2.inRange(hsv, (100, 105, 80), (115, 155, 150))
    mask_color |= _highlight_strokes(hsv, blue) | _choice_text(hsv)

    # 4) 合併 + 清理
    mask = cv2.bitwise_or(mask_white, mask_color)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=int(morph_close_iter))
    mask = cv2.dilate(mask, np.ones((2,2), np.uint8), iterations=int(morph_dilate_iter))

    # A larger screenshot does not imply larger letters or punctuation.
    mask = _filter_components(mask, min_area)

    # 6) 轉黑字白底 + 放大到近 300DPI
    _suppress_game_icons(mask, hsv)
    bin_img = _scale_image(cv2.bitwise_not(mask), scale)

    if debug:
        # import matplotlib.pyplot as plt
        # plt.imshow(bin_img, cmap='gray'); plt.axis('off'); plt.title('preprocessed'); plt.show()

        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1); plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); plt.title("orig"); plt.axis('off')
        plt.subplot(1, 2, 2); plt.imshow(bin_img, cmap='gray'); plt.title("mask(inverted)"); plt.axis('off')
        plt.show()
        


    return bin_img

# ----------- OCR --------------------------------------------------------
def installed_languages():
    try:
        return sorted(set(pytesseract.get_languages()) - {"osd", "equ"})
    except (OSError, RuntimeError):
        return []


def _word_rows(lines):
    return [row for row in csv.DictReader(lines, delimiter="\t", quoting=csv.QUOTE_NONE)
            if row.get("level") == "5" and (row.get("text") or "").strip()]


def _word_confidence(lines):
    return _mean_score(_word_rows(lines))


def _mean_score(rows):
    scores = []
    for row in rows:
        try:
            score = float(row.get("conf"))
        except (ValueError, TypeError):
            continue
        if 0 <= score <= 100:
            scores.append(score)
    return sum(scores) / len(scores) if scores else None


def _is_serif_i(tile):
    """Require a narrow upright with matching top and bottom bars."""
    if tile.ndim != 2 or tile.size == 0:
        return False
    ink = (tile < 128).astype(np.uint8)
    boxes = cv2.connectedComponentsWithStats(ink)[2][1:]
    tall = boxes[boxes[:, 3] >= .75 * len(tile)]
    if len(tall) != 1:
        return False
    x, y, w, h, _ = tall[0]
    if h < 12 or not .25 < w / h < .56 or x + w < .9 * tile.shape[1]:
        return False
    glyph = ink[y:y+h, x:x+w]
    band = max(1, h // 6)
    center = glyph[band:-band]
    return (glyph[:band].sum(1).max() >= .85 * w
            and glyph[-band:].sum(1).max() >= .85 * w
            and center.sum(1).max() < .7 * w
            and center[:, w // 2].all())


def _restore_words(text, img, rows):
    """Check alignment once. Apply independent edits at original TSV offsets."""
    if img.ndim != 2:
        return text
    tokens = list(re.finditer(r"\S+", text))
    if [m.group() for m in tokens] != [row["text"] for row in rows]:
        return text
    parts = []
    cursor = 0
    for token, row in zip(tokens, rows):
        word = token.group()
        line_start = text.rfind("\n", 0, token.start()) + 1
        after_badge = text[line_start:token.start()].strip() in ("A", "B", "C", "D")
        if not (word.startswith(('“', '"', '‘', "'")) or after_badge):
            continue
        x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
        tile = img[y:y+h, x:x+w]
        if word in ('“T', '"T', '‘T', "'T") and _is_serif_i(tile):
            fixed = word[0] + "I"
        else:
            fixed = restore_ellipsis(word, tile, after_badge)
        if fixed != word:
            parts.extend((text[cursor:token.start()], fixed))
            cursor = token.end()
    return "".join(parts) + text[cursor:]


def _format_ocr(text, img, rows):
    text = _restore_words(text, img, rows)
    return merge_lines(restore_choices(text, img))


def ocr_image(img, psm=6, oem=3, lang="eng", with_confidence=False):
    """Keep plain text for callers that do not need word confidence."""
    cfg = f"--oem {oem} --psm {psm} -c preserve_interword_spaces=1"

    # pytesseract 0.3.13 multi-output API cannot pass custom PSM/OEM options.
    pt = pytesseract.pytesseract
    with pt.save(img) as (base, source):
        cfg += " -c tessedit_create_txt=1 -c tessedit_create_tsv=1"
        pt.run_tesseract(source, base, "", lang, config=cfg)
        text = Path(base + ".txt").read_text(encoding="utf8")
        with open(base + ".tsv", encoding="utf8", newline="") as rows:
            words = _word_rows(rows)
        result = _format_ocr(text, img, words)
        return (result, _mean_score(words)) if with_confidence else result


def merge_lines(text: str) -> str:
    """把 Tesseract 的逐行輸出合併成流暢段落"""
    # Tesseract sometimes joins a sentence directly to the next opening quote.
    text = re.sub(r'(?<=[a-zA-Z][.!?])(?=“[A-Za-z])', ' ', text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    merged = []
    sentence_end = re.compile(r"""(?:[.!?…:;。！？][”’"'」』）)]*|["']|—”)$""")
    # Avoid treating an ordinary article as a badge without a following B.
    options = {i for i, line in enumerate(lines) if re.match(r'^[A-D]\s+[“"]', line)}
    if not {"A", "B"}.issubset({lines[i][0] for i in options}):
        options.clear()
    for index, line in enumerate(lines):
        if not merged or index in options:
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


