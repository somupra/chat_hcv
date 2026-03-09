import asyncio
import logging
import os
import time
from typing import Optional

import openai
import tiktoken

from .base import LLMBackend

_API_KEY = os.getenv("CHATGPT_API_KEY") or os.getenv("OPENAI_API_KEY")


class OpenAIBackend(LLMBackend):

    def chat(self, model: str, prompt: str, chat_history: Optional[list] = None) -> str:
        client = openai.OpenAI(api_key=_API_KEY)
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
                    logging.error("Max retries reached for OpenAI chat")
                    return "Error"

    async def chat_async(self, model: str, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        for attempt in range(10):
            try:
                async with openai.AsyncOpenAI(api_key=_API_KEY) as client:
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
                    logging.error("Max retries reached for OpenAI async chat")
                    return "Error"

    def chat_with_finish_reason(self, model: str, prompt: str, chat_history: Optional[list] = None) -> tuple:
        client = openai.OpenAI(api_key=_API_KEY)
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
                    logging.error("Max retries reached for OpenAI chat_with_finish_reason")
                    return "Error", "error"

    def chat_stream(self, model: str, prompt: str, chat_history: Optional[list] = None):
        client = openai.OpenAI(api_key=_API_KEY)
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
            logging.error(f"OpenAI stream error: {e}")
            yield "Error"

    def count_tokens(self, text: str, model: str) -> int:
        try:
            enc = tiktoken.encoding_for_model(model)
            return len(enc.encode(text))
        except KeyError:
            # Fallback for model names tiktoken doesn't recognise
            return len(text) // 4
