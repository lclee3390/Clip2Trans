import os

from .base import TranslatorPlugin

try:
    import google.generativeai as genai
    _GEMINI_SDK_OK = True
except Exception:
    _GEMINI_SDK_OK = False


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


class GeminiPlugin(TranslatorPlugin):
    key = "gemini"
    label = "Gemini"

    def __init__(self):
        self.client = GeminiTranslator()

    def translate(self, text: str, target: str = "zh-TW") -> str:
        return self.client.translate(text, target=target)


PLUGIN = GeminiPlugin
