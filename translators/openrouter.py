import os

from .base import TranslatorPlugin
from .utils import post_json_with_retry


class OpenRouterTranslator:
    def __init__(self, api_key: str = None, model: str = "openai/gpt-oss-20b:free"):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY 未設定")
        self.model = model
        self.api_url = "https://openrouter.ai/api/v1/chat/completions"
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
            "HTTP-Referer": self.http_referer,
            "X-Title": self.app_title,
        }
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a translator assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        }

        resp = post_json_with_retry(self.api_url, payload, headers, timeout=60, retries=3, backoff=0.8)
        if resp.status_code != 200:
            raise RuntimeError(f"OpenRouter API 呼叫錯誤：{resp.status_code}, {resp.text}")

        j = resp.json()
        return j.get("choices", [])[0].get("message", {}).get("content", "").strip()


class OpenRouterPlugin(TranslatorPlugin):
    key = "openrouter"
    label = "OpenRouter"

    def __init__(self):
        self.client = OpenRouterTranslator()

    def translate(self, text: str, target: str = "zh-TW") -> str:
        return self.client.translate(text, target=target)


PLUGIN = OpenRouterPlugin
