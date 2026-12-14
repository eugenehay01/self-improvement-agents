"""OpenAI-compatible chat-completions backend (stdlib only).

Works with any server that speaks the ``/v1/chat/completions`` protocol:
OpenAI, OpenRouter, vLLM, Ollama, Nous Portal, LM Studio, and so on.

The HTTP layer is a small injectable ``transport`` callable so the adapter can
be tested (and replayed) without a network.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from .types import LLMResponse, Message, ToolCall

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class LLMError(RuntimeError):
    """Raised when the backend returns an error or an unparseable response."""


def urllib_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float
) -> dict[str, Any]:
    """POST ``payload`` as JSON and return the decoded JSON response."""
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"cannot reach {url}: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise LLMError(f"invalid JSON from {url}: {exc}") from exc


def message_to_openai(message: Message) -> dict[str, Any]:
    """Convert a :class:`Message` to the OpenAI wire format."""
    d: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        d["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
            }
            for tc in message.tool_calls
        ]
        if not message.content:
            d["content"] = None
    if message.tool_call_id is not None:
        d["tool_call_id"] = message.tool_call_id
    if message.name is not None and message.role != "tool":
        d["name"] = message.name
    return d


def _parse_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if raw in (None, ""):
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        # Surface malformed arguments to the tool layer instead of crashing.
        return {"_raw_arguments": str(raw)}
    return parsed if isinstance(parsed, dict) else {"_raw_arguments": parsed}


def response_from_openai(data: dict[str, Any]) -> LLMResponse:
    """Parse a chat-completions response body into an :class:`LLMResponse`."""
    if "error" in data and not data.get("choices"):
        raise LLMError(f"backend error: {data['error']}")
    try:
        msg = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected response shape: {str(data)[:300]}") from exc
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        kwargs = {"id": tc["id"]} if tc.get("id") else {}
        calls.append(
            ToolCall(name=fn.get("name", ""), arguments=_parse_arguments(fn.get("arguments")), **kwargs)
        )
    usage = {k: v for k, v in (data.get("usage") or {}).items() if isinstance(v, int)}
    return LLMResponse(content=msg.get("content") or "", tool_calls=calls, usage=usage)


class OpenAICompatibleLLM:
    """An :class:`~ratchet.llm.LLM` backed by an OpenAI-compatible endpoint.

    ``api_key`` defaults to the ``api_key_env`` environment variable; it is only
    sent as a header and never stored in responses or episodes.
    """

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float = 60.0,
        extra_body: dict[str, Any] | None = None,
        transport: Transport | None = None,
    ):
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key if api_key is not None else os.environ.get(api_key_env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.extra_body = dict(extra_body or {})
        self._transport = transport or urllib_transport

    def __repr__(self) -> str:
        return f"OpenAICompatibleLLM(model={self.model!r}, url={self.url!r})"

    def build_payload(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message_to_openai(m) for m in messages],
        }
        if tools:
            payload["tools"] = [
                t if t.get("type") == "function" else {"type": "function", "function": t}
                for t in tools
            ]
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        payload.update(self.extra_body)
        return payload

    def complete(
        self, messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None = None
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        data = self._transport(self.url, headers, self.build_payload(messages, tools), self.timeout)
        return response_from_openai(data)
