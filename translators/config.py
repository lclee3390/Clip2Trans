import json
import os
from pathlib import Path


DEFAULT_CONFIG = {
    "enabled": ["gemini", "perplexity", "openrouter", "google"],
}


def load_config(path: str = None) -> dict:
    cfg_path = path or os.getenv("CLIP2TRANS_TRANSLATORS_CONFIG", "translators.json")
    file_path = Path(cfg_path)
    if not file_path.exists():
        return dict(DEFAULT_CONFIG)
    try:
        with file_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return dict(DEFAULT_CONFIG)
    enabled = data.get("enabled")
    if not isinstance(enabled, list):
        data["enabled"] = list(DEFAULT_CONFIG["enabled"])
    return data
