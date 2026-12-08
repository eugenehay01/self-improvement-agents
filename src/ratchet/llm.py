"""LLM backend interface.

The agent loop only depends on the :class:`LLM` protocol, so any provider can be
plugged in. :class:`ScriptedLLM` is a deterministic backend used for tests and
for *replaying* recorded episodes during regression evaluation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol, runtime_checkable

from .types import LLMResponse, Message


@runtime_checkable
class LLM(Protocol):
    """Minimal interface every model backend must implement."""

    def complete(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None
    ) -> LLMResponse:  # pragma: no cover - protocol
        ...


Responder = Callable[[Sequence[Message], Sequence[dict[str, Any]] | None], LLMResponse]


class ScriptedLLM:
    """A deterministic LLM that returns pre-scripted responses in order.

    Each script item is either an :class:`LLMResponse`, a plain string (treated
    as a final text answer), or a callable ``(messages, tools) -> LLMResponse``
    for responses that depend on the conversation so far.
    """

    def __init__(self, script: Iterable[LLMResponse | str | Responder]):
        self._script = list(script)
        self._index = 0
        self.calls: list[list[Message]] = []

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._script)

    def complete(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.exhausted:
            raise RuntimeError("ScriptedLLM script exhausted")
        item = self._script[self._index]
        self._index += 1
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            return LLMResponse(content=item)
        return item(messages, tools)
