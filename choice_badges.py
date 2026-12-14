"""Restore A/B/C choice badges that Tesseract misreads at the start of a line.

A badge such as C is often read as "¢", "c" or "©". Lines are only rewritten
when they form a consecutive option sequence (A, B, C...) and that sequence is
anchored either by a correctly read badge letter or by aligned choice
badges in the preprocessed image. Missing options are never inserted.
"""
import re

import cv2
import numpy as np

_MISREADS = {
    "A": ("@", "(A)", "(A", "A)", "Ⓐ", "a"),
    "B": ("8", "®", "ß", "(B)", "(B", "B)", "Ⓑ"),
    "C": ("¢", "c", "©", "€", "(C)", "(C", "C)", "(c)", "c)", "Ⓒ"),
}
_LETTER = {token: letter for letter, tokens in _MISREADS.items() for token in tokens}
_LETTER.update({letter: letter for letter in "ABCD"})
# Ordinary words need image evidence even inside an option sequence.
_WORDS = {"a", "8", "@"}
_TOKEN = "|".join(map(re.escape, sorted(_LETTER, key=len, reverse=True)))
_PREFIX = re.compile(rf"(\s*)({_TOKEN})(?:(\s+)|(?=[“\"‘'«]))(?=\S)")
_MAX_WRAPPED = 4  # continuation lines allowed between two options


def _chains(bodies):
    """Group badge-prefixed lines into consecutive letter sequences."""
    chains, chain = [], []
    for index, body in enumerate(bodies):
        match = _PREFIX.match(body)
        if not match:
            continue
        token = match.group(2)
        letter = _LETTER[token]
        if chain:
            last, _, last_letter = chain[-1]
            wrapped = sum(1 for line in bodies[last + 1:index] if line.strip())
            if wrapped <= _MAX_WRAPPED:
                if letter == chr(ord(last_letter) + 1):
                    chain.append((index, match, letter))
                    continue
                if token in _WORDS:
                    continue  # an article inside wrapped option text
            chains.append(chain)
        chain = [(index, match, letter)]
    if chain:
        chains.append(chain)
    return [c for c in chains if len(c) >= 2]


def _aligned_badges(image) -> int:
    """Count aligned row starts, including letters whose pill outlines vanished."""
    if image is None:
        return 0
    gray = np.asarray(image, dtype=np.float32)
    if gray.ndim == 3:
        gray = gray[..., :3].mean(axis=2)
    if gray.ndim != 2 or gray.size == 0:
        return 0
    low, high = float(gray.min()), float(gray.max())
    if high - low < 1e-6:
        return 0
    ink = (gray < (low + high) / 2).astype(np.uint8)
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[-2:]
    if hierarchy is None:
        return 0
    hierarchy = hierarchy[0]
    stats = cv2.connectedComponentsWithStats(ink, connectivity=8)[2][1:]
    sx, sy, sw, sh, sa = stats.T

    pills = []
    for i, contour in enumerate(contours):
        if hierarchy[i][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if h < 8 or not 1.3 * h <= w <= 3.2 * h:
            continue
        if cv2.contourArea(contour) < .6 * w * h:
            continue
        holes, child = 0.0, hierarchy[i][2]
        while child != -1:
            holes += cv2.contourArea(contours[child])
            child = hierarchy[child][0]
        if not .06 * w * h <= holes <= .75 * w * h:
            continue
        overlap = np.minimum(sy + sh, y + h) - np.maximum(sy, y)
        row = (overlap >= .5 * np.minimum(sh, h)) & (sa >= .05 * h * h)
        before = row & (sx + sw <= x)
        after = row & (sx >= x + w) & (sx <= x + w + 4 * h)
        if not before.any() and after.any():
            pills.append((x, y, h))

    # Thresholding can leave only the small capital, isolated to the left
    # of the larger text. Do not count ordinary adjacent word characters.
    candidates = (sh >= 8) & (sw >= sh) & (sw < 1.6 * sh)
    for x, y, w, h, area in stats[candidates].tolist():
        if not .25 <= area / (w * h) <= .65:
            continue
        overlap = np.minimum(sy + sh, y + h) - np.maximum(sy, y)
        row = (overlap >= .5 * h) & (sa >= .03 * h * h)
        following = row & (sx > x)
        if (not (row & (sx < x)).any() and following.any()
                and h <= sx[following].min() - x - w <= 4 * h
                and (following & (sh >= 1.25 * h)).any()):
            pills.append((x, y, h))

    best = 0
    for x, _, h in pills:
        tops = sorted(py for px, py, ph in pills
                      if abs(px - x) <= .35 * h and .75 * h <= ph <= 1.33 * h)
        rows, last = 0, None
        for top in tops:
            if last is None or top - last >= .8 * h:
                rows, last = rows + 1, top
        best = max(best, rows)
    return best if best >= 2 else 0


def restore_choices(text: str, image: np.ndarray) -> str:
    """Fix misread option badges in raw Tesseract text, keeping line breaks."""
    pieces = text.splitlines(keepends=True)
    bodies = [piece.splitlines()[0] for piece in pieces]
    endings = [piece[len(body):] for piece, body in zip(pieces, bodies)]
    badges = None
    for chain in _chains(bodies):
        wrong = [(i, m, letter) for i, m, letter in chain if m.group(2) != letter]
        if not wrong:
            continue
        anchored = len(chain) - len(wrong) >= 2
        if not anchored or any(m.group(2) in _WORDS for _, m, _ in wrong):
            if badges is None:
                badges = _aligned_badges(image)
            if badges < len(chain):
                continue
        for index, match, letter in wrong:
            body = bodies[index]
            sep = match.group(3) or " "
            rest = body[match.end():]
            if (letter == "C" and re.match(r"<[A-Z][a-z]", rest) and ">" not in rest
                    and _aligned_badges(image) >= len(chain)):
                rest = rest[1:]
            bodies[index] = match.group(1) + letter + sep + rest
    return "".join(body + end for body, end in zip(bodies, endings))
