"""Thin LLM abstraction.

Keeping this behind a tiny interface means the agent logic and tests never
touch the Anthropic SDK directly, which makes the whole pipeline testable
without network access or an API key.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from .config import settings


class BaseLLM(ABC):
    @abstractmethod
    def complete(self, system: str, prompt: str) -> str:
        """Return a plain-text completion for the given system + user prompt."""
        raise NotImplementedError


class AnthropicLLM(BaseLLM):
    """Wraps the Anthropic Messages API. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model: str | None = None):
        import anthropic  # imported lazily so tests don't require the package

        if not settings.anthropic_api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Export it or add it to a .env file."
            )
        self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self.model = model or settings.llm_model

    def complete(self, system: str, prompt: str) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=settings.llm_max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in response.content if block.type == "text"
        )


class FakeLLM(BaseLLM):
    """Deterministic stand-in LLM used in tests and demos without an API key.

    `script` is a list of canned responses returned in order, one per call.
    If the script runs out, the last response is repeated.
    """

    def __init__(self, script: list[str]):
        if not script:
            raise ValueError("FakeLLM requires at least one scripted response")
        self.script = script
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        idx = min(len(self.calls) - 1, len(self.script) - 1)
        return self.script[idx]


def get_default_llm() -> BaseLLM:
    return AnthropicLLM()
