"""Read user presets defensively. Missing values use the active mode defaults."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def load_presets(path, modes):
    first = next(iter(modes))
    presets = {"default": {"preprocess_key": first}}
    fallback = {"presets": presets, "last": "default"}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return fallback
    if not isinstance(data, dict) or not isinstance(data.get("presets"), dict):
        return fallback

    for name, raw in data["presets"].items():
        if not name.strip() or not isinstance(raw, dict):
            continue
        mode = raw.get("preprocess_key")
        if not isinstance(mode, str) or mode not in modes:
            mode = first
        preset = {"preprocess_key": mode, "auto_roi": raw.get("auto_roi") is True}
        lang = raw.get("lang")
        if isinstance(lang, str) and lang.strip():
            preset["lang"] = lang.strip()
        for key in (
            "sat_max", "val_min", "min_area", "blue_h_low", "blue_h_high",
            "blue_s_min", "blue_v_min", "morph_kernel", "morph_close_iter",
            "morph_dilate_iter", "clahe_grid", "psm", "oem", "roi_start",
            "roi_end", "roi_band", "padding",
        ):
            value = raw.get(key)
            if type(value) is int and 0 <= value <= 2000:
                preset[key] = value
        if raw.get("scale") in range(5) and type(raw["scale"]) is int:
            preset["scale"] = raw["scale"]
        clip = raw.get("clahe_clip")
        if type(clip) in (float, int) and 1 <= clip <= 10:
            preset["clahe_clip"] = float(clip)
        if not 0 <= preset.get("roi_start", 35) < preset.get("roi_end", 95) <= 100:
            preset.update(roi_start=35, roi_end=95)
        if not 0 <= preset.get("blue_h_low", 100) <= preset.get("blue_h_high", 130) <= 179:
            preset.update(blue_h_low=100, blue_h_high=130)
        presets[name] = preset

    last = data.get("last")
    return {"presets": presets, "last": last if isinstance(last, str) and last in presets else "default"}


def save_presets(path, data):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
    try:
        pending.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
