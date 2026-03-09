from abc import ABC, abstractmethod
from typing import Iterator, Optional


class LLMBackend(ABC):

    @abstractmethod
    def chat(self, model: str, prompt: str, chat_history: Optional[list] = None) -> str:
        """Synchronous single-turn or multi-turn chat. Returns the response text."""
        ...

    @abstractmethod
    def chat_stream(self, model: str, prompt: str, chat_history: Optional[list] = None) -> Iterator[str]:
        """Streaming chat. Yields string chunks as they arrive."""
        ...

    @abstractmethod
    async def chat_async(self, model: str, prompt: str) -> str:
        """Async single-turn chat. Returns the response text."""
        ...

    @abstractmethod
    def chat_with_finish_reason(self, model: str, prompt: str, chat_history: Optional[list] = None) -> tuple:
        """Synchronous chat that also returns the finish reason.

        Returns:
            (response_text, finish_reason) where finish_reason is one of:
            - "finished"          generation completed normally
            - "max_output_reached"  output was cut off due to token limit
            - "error"             unrecoverable error
        """
        ...

    @abstractmethod
    def count_tokens(self, text: str, model: str) -> int:
        """Estimate the number of tokens in text for the given model."""
        ...
