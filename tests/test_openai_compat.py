"""Tests for the OpenAI-compatible backend, using a fake transport (no network)."""

from __future__ import annotations

import json

import pytest

from ratchet import Agent, Message, ToolCall, ToolRegistry
from ratchet.llm import LLM
from ratchet.openai_compat import (
    LLMError,
    OpenAICompatibleLLM,
    message_to_openai,
    response_from_openai,
)


class FakeTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, url, headers, payload, timeout):
        # Round-trip through JSON to prove the payload is serializable.
        self.requests.append((url, headers, json.loads(json.dumps(payload)), timeout))
        return self.responses.pop(0)


def text_reply(content, usage=None):
    body = {"choices": [{"message": {"role": "assistant", "content": content}}]}
    if usage:
        body["usage"] = usage
    return body


def tool_reply(name, args, call_id="call_1"):
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                }
            }
        ]
    }


def test_satisfies_llm_protocol():
    assert isinstance(OpenAICompatibleLLM("m", api_key="k", transport=FakeTransport([])), LLM)


def test_request_shape_and_auth_header():
    fake = FakeTransport([text_reply("hi", {"prompt_tokens": 3, "completion_tokens": 1})])
    llm = OpenAICompatibleLLM(
        "gpt-x", base_url="http://localhost:8000/v1/", api_key="sk-test",
        temperature=0.2, max_tokens=64, extra_body={"seed": 7}, transport=fake,
    )
    resp = llm.complete([Message("user", "hello")])
    url, headers, payload, timeout = fake.requests[0]
    assert url == "http://localhost:8000/v1/chat/completions"
    assert headers["Authorization"] == "Bearer sk-test"
    assert payload == {
        "model": "gpt-x", "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.2, "max_tokens": 64, "seed": 7,
    }
    assert timeout == 60.0
    assert resp.content == "hi" and resp.tool_calls == []
    assert resp.usage == {"prompt_tokens": 3, "completion_tokens": 1}


def test_no_auth_header_without_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    fake = FakeTransport([text_reply("ok")])
    OpenAICompatibleLLM("local", transport=fake).complete([Message("user", "x")])
    assert "Authorization" not in fake.requests[0][1]


def test_api_key_from_env_not_in_repr(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret-123")
    fake = FakeTransport([text_reply("ok")])
    llm = OpenAICompatibleLLM("m", api_key_env="MY_KEY", transport=fake)
    llm.complete([Message("user", "x")])
    assert fake.requests[0][1]["Authorization"] == "Bearer secret-123"
    assert "secret" not in repr(llm)


def test_tool_call_parsing():
    resp = response_from_openai(tool_reply("add", {"a": 1, "b": 2}, call_id="abc"))
    assert resp.content == ""
    assert resp.tool_calls == [ToolCall(name="add", arguments={"a": 1, "b": 2}, id="abc")]


def test_malformed_arguments_are_preserved_not_raised():
    data = tool_reply("add", {})
    data["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = "{not json"
    resp = response_from_openai(data)
    assert resp.tool_calls[0].arguments == {"_raw_arguments": "{not json"}


def test_assistant_and_tool_messages_wire_format():
    call = ToolCall(name="add", arguments={"a": 1}, id="c1")
    assert message_to_openai(Message("assistant", "", tool_calls=[call])) == {
        "role": "assistant", "content": None,
        "tool_calls": [{"id": "c1", "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 1}'}}],
    }
    assert message_to_openai(Message("tool", "3", tool_call_id="c1", name="add")) == {
        "role": "tool", "content": "3", "tool_call_id": "c1",
    }


@pytest.mark.parametrize("body", [{"error": {"message": "rate limited"}}, {"choices": []}, {}])
def test_error_and_bad_shapes_raise(body):
    with pytest.raises(LLMError):
        response_from_openai(body)


def test_end_to_end_agent_tool_loop():
    reg = ToolRegistry()

    @reg.register
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    fake = FakeTransport([tool_reply("add", {"a": 2, "b": 3}), text_reply("5")])
    agent = Agent(OpenAICompatibleLLM("m", api_key="k", transport=fake), tools=reg)
    episode = agent.run("What is 2 + 3?")
    assert episode.succeeded and episode.final_answer == "5"
    first, second = fake.requests[0][2], fake.requests[1][2]
    assert first["tools"][0]["function"]["name"] == "add"
    tool_msg = second["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "call_1"
    assert tool_msg["content"] == "5"
