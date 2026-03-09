import asyncio
import logging
import time
from typing import Optional

from .base import LLMBackend

# Max tokens to request from Claude — large enough to not truncate normal responses.
_MAX_TOKENS = 8192


def _import_anthropic():
    try:
        import anthropic
        return anthropic
    except ImportError:
        raise ImportError(
            "anthropic package is required to use the Anthropic backend. "
            "Install it with: pip install anthropic"
        )


def _stop_reason_to_finish(stop_reason: str) -> str:
    if stop_reason == "max_tokens":
        return "max_output_reached"
    return "finished"


class AnthropicBackend(LLMBackend):

    def chat(self, model: str, prompt: str, chat_history: Optional[list] = None) -> str:
        anthropic = _import_anthropic()
        client = anthropic.Anthropic()
        for attempt in range(10):
            try:
                if chat_history:
                    messages = chat_history + [{"role": "user", "content": prompt}]
                else:
                    messages = [{"role": "user", "content": prompt}]
                response = client.messages.create(
                    model=model,
                    max_tokens=_MAX_TOKENS,
                    messages=messages,
                )
                return response.content[0].text
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    time.sleep(1)
                else:
                    logging.error("Max retries reached for Anthropic chat")
                    return "Error"

    async def chat_async(self, model: str, prompt: str) -> str:
        anthropic = _import_anthropic()
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(10):
            try:
                async with anthropic.AsyncAnthropic() as client:
                    response = await client.messages.create(
                        model=model,
                        max_tokens=_MAX_TOKENS,
                        messages=messages,
                    )
                    return response.content[0].text
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    await asyncio.sleep(1)
                else:
                    logging.error("Max retries reached for Anthropic async chat")
                    return "Error"

    def chat_with_finish_reason(self, model: str, prompt: str, chat_history: Optional[list] = None) -> tuple:
        anthropic = _import_anthropic()
        client = anthropic.Anthropic()
        for attempt in range(10):
            try:
                if chat_history:
                    messages = chat_history + [{"role": "user", "content": prompt}]
                else:
                    messages = [{"role": "user", "content": prompt}]
                response = client.messages.create(
                    model=model,
                    max_tokens=_MAX_TOKENS,
                    messages=messages,
                )
                finish = _stop_reason_to_finish(response.stop_reason)
                return response.content[0].text, finish
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    time.sleep(1)
                else:
                    logging.error("Max retries reached for Anthropic chat_with_finish_reason")
                    return "Error", "error"

    def chat_stream(self, model: str, prompt: str, chat_history: Optional[list] = None):
        anthropic = _import_anthropic()
        client = anthropic.Anthropic()
        messages = list(chat_history) + [{"role": "user", "content": prompt}] if chat_history else [{"role": "user", "content": prompt}]
        try:
            with client.messages.stream(
                model=model, max_tokens=_MAX_TOKENS, messages=messages
            ) as stream:
                for text in stream.text_stream:
                    if text:
                        yield text
        except Exception as e:
            logging.error(f"Anthropic stream error: {e}")
            yield "Error"

    def count_tokens(self, text: str, model: str) -> int:
        # Claude tokens average ~3.5 characters. Using 3 is slightly conservative
        # (overestimates token count) which keeps chunk sizes safely under limits.
        return max(1, len(text) // 3)
