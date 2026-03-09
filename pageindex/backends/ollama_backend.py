import asyncio
import logging
import os
import time
from typing import Optional

import openai

from .base import LLMBackend

# Ollama exposes an OpenAI-compatible endpoint.
_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
_BASE_URL = _OLLAMA_HOST.rstrip("/") + "/v1"
# Ollama's OpenAI-compatible endpoint requires a non-empty API key but ignores its value.
_DUMMY_KEY = "ollama"


class OllamaBackend(LLMBackend):

    def chat(self, model: str, prompt: str, chat_history: Optional[list] = None) -> str:
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_DUMMY_KEY)
        for attempt in range(10):
            try:
                if chat_history:
                    messages = chat_history
                    messages.append({"role": "user", "content": prompt})
                else:
                    messages = [{"role": "user", "content": prompt}]
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                )
                return response.choices[0].message.content
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    time.sleep(1)
                else:
                    logging.error("Max retries reached for Ollama chat")
                    return "Error"

    async def chat_async(self, model: str, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(10):
            try:
                async with openai.AsyncOpenAI(base_url=_BASE_URL, api_key=_DUMMY_KEY) as client:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=messages,
                        temperature=0,
                    )
                    return response.choices[0].message.content
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    await asyncio.sleep(1)
                else:
                    logging.error("Max retries reached for Ollama async chat")
                    return "Error"

    def chat_with_finish_reason(self, model: str, prompt: str, chat_history: Optional[list] = None) -> tuple:
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_DUMMY_KEY)
        for attempt in range(10):
            try:
                if chat_history:
                    messages = chat_history
                    messages.append({"role": "user", "content": prompt})
                else:
                    messages = [{"role": "user", "content": prompt}]
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0,
                )
                if response.choices[0].finish_reason == "length":
                    return response.choices[0].message.content, "max_output_reached"
                return response.choices[0].message.content, "finished"
            except Exception as e:
                print("************* Retrying *************")
                logging.error(f"Error: {e}")
                if attempt < 9:
                    time.sleep(1)
                else:
                    logging.error("Max retries reached for Ollama chat_with_finish_reason")
                    return "Error", "error"

    def chat_stream(self, model: str, prompt: str, chat_history: Optional[list] = None):
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_DUMMY_KEY)
        messages = list(chat_history) + [{"role": "user", "content": prompt}] if chat_history else [{"role": "user", "content": prompt}]
        try:
            with client.chat.completions.create(
                model=model, messages=messages, temperature=0, stream=True
            ) as stream:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content or ""
                    if delta:
                        yield delta
        except Exception as e:
            logging.error(f"Ollama stream error: {e}")
            yield "Error"

    def count_tokens(self, text: str, model: str) -> int:
        # No universal tokenizer for Ollama models. 4 chars/token is a safe approximation.
        return max(1, len(text) // 4)
