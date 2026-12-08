"""Core data types shared across the framework.

Everything here is a plain dataclass with ``to_dict`` / ``from_dict`` helpers so
that trajectories (episodes) can be persisted, replayed, and later harvested
into regression cases by the improvement gate.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    """A request from the model to invoke a tool."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": dict(self.arguments)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ToolCall":
        return cls(name=data["name"], arguments=dict(data.get("arguments", {})), id=data["id"])


@dataclass
class Message:
    """A single chat message."""

    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Message":
        return cls(
            role=data["role"],
            content=data.get("content", ""),
            tool_calls=[ToolCall.from_dict(tc) for tc in data.get("tool_calls", [])],
            tool_call_id=data.get("tool_call_id"),
            name=data.get("name"),
        )


@dataclass
class LLMResponse:
    """What an LLM backend returns for one completion call."""

    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


StopReason = Literal["final_answer", "max_steps", "error"]


@dataclass
class Episode:
    """A complete record of one agent run: the unit of experience.

    Episodes are what the self-improvement loop learns from, and (in later
    milestones) what gets harvested into replayable regression cases.
    """

    task: str
    messages: list[Message] = field(default_factory=list)
    final_answer: str | None = None
    stop_reason: StopReason = "final_answer"
    steps: int = 0
    error: str | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.stop_reason == "final_answer" and self.error is None

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [tc for m in self.messages for tc in m.tool_calls]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "messages": [m.to_dict() for m in self.messages],
            "final_answer": self.final_answer,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Episode":
        return cls(
            id=data["id"],
            task=data["task"],
            messages=[Message.from_dict(m) for m in data.get("messages", [])],
            final_answer=data.get("final_answer"),
            stop_reason=data.get("stop_reason", "final_answer"),
            steps=data.get("steps", 0),
            error=data.get("error"),
            started_at=data.get("started_at", 0.0),
            finished_at=data.get("finished_at"),
            metadata=dict(data.get("metadata", {})),
        )
