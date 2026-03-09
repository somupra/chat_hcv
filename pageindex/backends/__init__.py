from .base import LLMBackend
from .openai_backend import OpenAIBackend
from .anthropic_backend import AnthropicBackend
from .ollama_backend import OllamaBackend
from .gemini_backend import GeminiBackend

__all__ = ["LLMBackend", "OpenAIBackend", "AnthropicBackend", "OllamaBackend", "GeminiBackend", "resolve_backend"]

# Prefixes that identify each provider from the model name string.
_OPENAI_PREFIXES = ("gpt-", "o1", "o3", "o4", "text-davinci", "text-embedding")
_ANTHROPIC_PREFIXES = ("claude-",)
_GEMINI_PREFIXES = ("gemini-",)

# Module-level cache so we don't construct a new instance on every call.
_cache: dict = {}


def _infer_provider(model: str) -> str:
    if any(model.startswith(p) for p in _OPENAI_PREFIXES):
        return "openai"
    if any(model.startswith(p) for p in _ANTHROPIC_PREFIXES):
        return "anthropic"
    if any(model.startswith(p) for p in _GEMINI_PREFIXES):
        return "gemini"
    # Unknown model names are assumed to be local Ollama models.
    return "ollama"


def resolve_backend(model: str, backend: str = "auto") -> LLMBackend:
    """Return the appropriate LLMBackend instance for *model*.

    Args:
        model:   The model identifier string (e.g. "gpt-4o", "claude-sonnet-4-6", "gemini-2.0-flash").
        backend: Explicit backend override ("openai", "anthropic", "gemini", "ollama") or "auto"
                 to infer from the model name.
    """
    provider = backend if backend != "auto" else _infer_provider(model)

    if provider not in _cache:
        if provider == "openai":
            _cache[provider] = OpenAIBackend()
        elif provider == "anthropic":
            _cache[provider] = AnthropicBackend()
        elif provider == "gemini":
            _cache[provider] = GeminiBackend()
        else:
            _cache[provider] = OllamaBackend()

    return _cache[provider]
