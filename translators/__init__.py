from .config import load_config
from .gemini import PLUGIN as GeminiPlugin
from .perplexity import PLUGIN as PerplexityPlugin
from .openrouter import PLUGIN as OpenRouterPlugin
from .google_translator import PLUGIN as GoogleTranslatorPlugin


AVAILABLE_PLUGINS = {
    GeminiPlugin.key: GeminiPlugin,
    PerplexityPlugin.key: PerplexityPlugin,
    OpenRouterPlugin.key: OpenRouterPlugin,
    GoogleTranslatorPlugin.key: GoogleTranslatorPlugin,
}


def build_registry(config_path: str = None) -> dict:
    config = load_config(config_path)
    enabled = config.get("enabled", [])
    registry = {key: AVAILABLE_PLUGINS[key] for key in enabled if key in AVAILABLE_PLUGINS}
    if not registry:
        registry = dict(AVAILABLE_PLUGINS)
    return registry


def translate_text(engine_key: str, text: str, target: str = "zh-TW", cache: dict = None, registry: dict = None) -> str:
    if not text.strip():
        return ""
    try:
        plugin_map = registry or AVAILABLE_PLUGINS
        plugin_cls = plugin_map.get(engine_key)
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
