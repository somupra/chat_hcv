import asyncio
import logging
import os
import time
from typing import Optional

import openai

from .base import LLMBackend

# Gemini exposes an OpenAI-compatible endpoint via Google AI Studio.
_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class GeminiBackend(LLMBackend):

    def chat(self, model: str, prompt: str, chat_history: Optional[list] = None) -> str:
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_API_KEY)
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
                    logging.error("Max retries reached for Gemini chat")
                    return "Error"

    async def chat_async(self, model: str, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(10):
            try:
                async with openai.AsyncOpenAI(base_url=_BASE_URL, api_key=_API_KEY) as client:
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
                    logging.error("Max retries reached for Gemini async chat")
                    return "Error"

    def chat_with_finish_reason(self, model: str, prompt: str, chat_history: Optional[list] = None) -> tuple:
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_API_KEY)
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
                    logging.error("Max retries reached for Gemini chat_with_finish_reason")
                    return "Error", "error"

    def chat_stream(self, model: str, prompt: str, chat_history: Optional[list] = None):
        client = openai.OpenAI(base_url=_BASE_URL, api_key=_API_KEY)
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
            logging.error(f"Gemini stream error: {e}")
            yield "Error"

    def count_tokens(self, text: str, model: str) -> int:
        # Gemini tokens are roughly 4 characters each, similar to GPT models.
        return max(1, len(text) // 4)
