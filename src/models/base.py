"""Abstract interface all model clients must implement.

This lets prompting/eval code call `client.generate(prompt)` without caring
whether it's a tiny local model (for fast dev iteration) or the real
Llama 3.1 8B Instruct running on AWS -- swap the client, keep everything
else (prompts, metrics, data loading) unchanged.
"""
from abc import ABC, abstractmethod


class ModelClient(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate a continuation for `prompt`.

        Must return ONLY the newly generated text -- the prompt itself must
        not be included in the returned string.
        """
        raise NotImplementedError
