class TranslatorPlugin:
    key = ""
    label = ""

    def translate(self, text: str, target: str = "zh-TW") -> str:
        raise NotImplementedError
