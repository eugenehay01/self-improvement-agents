"""The core agent loop.

``Agent.run(task)`` drives a standard tool-use loop: ask the model, execute any
tool calls it requests, feed results back, and stop when it answers without
calling tools (or when the step budget runs out). Every run produces an
:class:`~ratchet.types.Episode`, the raw material for self-improvement.

Hooks (``on_episode``) let the improvement machinery observe finished episodes
without the loop knowing anything about learning.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from .llm import LLM
from .skills import SkillLibrary, register_skill_tools, skill_index
from .tools import ToolRegistry
from .types import Episode, Message

DEFAULT_SYSTEM_PROMPT = (
    "You are a capable, careful assistant. Use the available tools when they help. "
    "When you have the final answer, reply with it directly and do not call a tool."
)

EpisodeHook = Callable[[Episode], None]


@dataclass
class AgentConfig:
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_steps: int = 10


@dataclass
class Agent:
    llm: LLM
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    config: AgentConfig = field(default_factory=AgentConfig)
    on_episode: list[EpisodeHook] = field(default_factory=list)
    skills: SkillLibrary | None = None

    def __post_init__(self) -> None:
        if self.skills is not None:
            register_skill_tools(self.tools, self.skills)

    def build_system_prompt(self) -> str:
        """Return the system prompt, with an index of active skills appended if any.

        The index is rebuilt on every run, so newly promoted skills show up on the
        next episode and rolled-back ones disappear.
        """
        index = skill_index(self.skills) if self.skills is not None else ""
        return f"{self.config.system_prompt}\n\n{index}" if index else self.config.system_prompt

    def run(self, task: str) -> Episode:
        episode = Episode(task=task)
        episode.messages.append(Message(role="system", content=self.build_system_prompt()))
        episode.messages.append(Message(role="user", content=task))
        schemas = self.tools.schemas() or None

        try:
            while episode.steps < self.config.max_steps:
                episode.steps += 1
                response = self.llm.complete(episode.messages, schemas)
                episode.messages.append(
                    Message(role="assistant", content=response.content, tool_calls=list(response.tool_calls))
                )
                if not response.tool_calls:
                    episode.final_answer = response.content
                    episode.stop_reason = "final_answer"
                    break
                for call in response.tool_calls:
                    result = self.tools.execute(call.name, call.arguments)
                    episode.messages.append(
                        Message(role="tool", content=result, tool_call_id=call.id, name=call.name)
                    )
            else:
                episode.stop_reason = "max_steps"
        except Exception as exc:  # noqa: BLE001 - record any backend failure in the episode
            episode.stop_reason = "error"
            episode.error = f"{type(exc).__name__}: {exc}"

        episode.finished_at = time.time()
        for hook in self.on_episode:
            hook(episode)
        return episode
