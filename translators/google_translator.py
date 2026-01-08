from deep_translator import GoogleTranslator

from .base import TranslatorPlugin


class GoogleTranslatorPlugin(TranslatorPlugin):
    key = "google"
    label = "Google (deep_translator)"

    def __init__(self):
        self.client = GoogleTranslator(source="auto", target="zh-TW")

    def translate(self, text: str, target: str = "zh-TW") -> str:
        if target != "zh-TW":
            self.client = GoogleTranslator(source="auto", target=target)
        return self.client.translate(text)


PLUGIN = GoogleTranslatorPlugin
