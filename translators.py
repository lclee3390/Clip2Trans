import os
import time
import requests
from deep_translator import GoogleTranslator

try:
    import google.generativeai as genai
    _GEMINI_SDK_OK = True
except Exception:
    _GEMINI_SDK_OK = False


def post_json_with_retry(url: str, payload: dict, headers: dict, timeout: int = 30, retries: int = 3, backoff: float = 0.6):
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 429 or 500 <= resp.status_code < 600:
                last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text}")
            else:
                return resp
        except requests.RequestException as e:
            last_err = e
        if attempt < retries:
            time.sleep(backoff * (2 ** (attempt - 1)))
    raise RuntimeError(f"API 請求失敗（重試 {retries} 次）: {last_err}")


class TranslatorPlugin:
    key = ""
    label = ""

    def translate(self, text: str, target: str = "zh-TW") -> str:
        raise NotImplementedError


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
        self.api_key = api_key or os.getenv("PERPLEXITY_API_KEY")
        if not self.api_key:
            raise RuntimeError("PERPLEXITY_API_KEY 未設定")
        self.model = model
        self.api_url = "https://api.perplexity.ai/chat/completions"

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if not text.strip():
            return ""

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
                {"role": "system", "content": "You are a translator assistant."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 512,
            "temperature": 0.0,
            "stream": False,
        }

        resp = post_json_with_retry(self.api_url, payload, headers, timeout=30, retries=3, backoff=0.8)
        if resp.status_code != 200:
            raise RuntimeError(f"Perplexity API 呼叫錯誤：{resp.status_code}, {resp.text}")

        j = resp.json()
        content = j.get("choices", [])[0].get("message", {}).get("content", "")
        return content.strip()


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


class GeminiPlugin(TranslatorPlugin):
    key = "gemini"
    label = "Gemini"

    def __init__(self):
        self.client = GeminiTranslator()

    def translate(self, text: str, target: str = "zh-TW") -> str:
        return self.client.translate(text, target=target)


class PerplexityPlugin(TranslatorPlugin):
    key = "perplexity"
    label = "Perplexity"

    def __init__(self):
        self.client = PerplexityTranslator()

    def translate(self, text: str, target: str = "zh-TW") -> str:
        return self.client.translate(text, target=target)


class OpenRouterPlugin(TranslatorPlugin):
    key = "openrouter"
    label = "OpenRouter"

    def __init__(self):
        self.client = OpenRouterTranslator()

    def translate(self, text: str, target: str = "zh-TW") -> str:
        return self.client.translate(text, target=target)


class GoogleTranslatorPlugin(TranslatorPlugin):
    key = "google"
    label = "Google (deep_translator)"

    def __init__(self):
        self.client = GoogleTranslator(source="auto", target="zh-TW")

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if target != "zh-TW":
            self.client = GoogleTranslator(source="auto", target=target)
        return self.client.translate(text)


TRANSLATOR_REGISTRY = {
    GeminiPlugin.key: GeminiPlugin,
    PerplexityPlugin.key: PerplexityPlugin,
    OpenRouterPlugin.key: OpenRouterPlugin,
    GoogleTranslatorPlugin.key: GoogleTranslatorPlugin,
}


def translate_text(engine_key: str, text: str, target: str = "zh-TW", cache: dict = None) -> str:
    if not text.strip():
        return ""
    try:
        plugin_cls = TRANSLATOR_REGISTRY.get(engine_key)
        if plugin_cls is None:
            raise RuntimeError(f"未知翻譯引擎: {engine_key}")
        plugin = (cache or {}).get(engine_key)
        if plugin is None:
            plugin = plugin_cls()
            if cache is not None:
                cache[engine_key] = plugin
        return plugin.translate(text, target=target)
    except Exception as e:
        if engine_key == "gemini":
            return f"[翻譯失敗-gemini] {e}"
        if engine_key == "perplexity":
            return f"[翻譯失敗-perp] {e}"
        if engine_key == "openrouter":
            return f"[翻譯失敗-or] {e}"
        return f"[翻譯失敗] {e}"
