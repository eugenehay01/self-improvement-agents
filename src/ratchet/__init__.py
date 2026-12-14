"""Ratchet: a self-improving agent framework where improvements only move forward.

Every self-modification (a learned skill, a prompt edit, a memory) is a
versioned candidate that must pass a regression gate built from the agent's own
past successes before it is promoted. Failed candidates are rolled back, and
every change is recorded in an auditable lineage graph.
"""

from .agent import DEFAULT_SYSTEM_PROMPT, Agent, AgentConfig
from .lineage import LineageError, LineageStore, Note, RefUpdate, Version
from .llm import LLM, ScriptedLLM
from .openai_compat import LLMError, OpenAICompatibleLLM
from .skills import Skill, SkillFormatError, SkillLibrary, register_skill_tools, skill_index
from .tools import Tool, ToolRegistry
from .types import Episode, LLMResponse, Message, ToolCall

__version__ = "0.0.1"

__all__ = [
    "Agent",
    "AgentConfig",
    "DEFAULT_SYSTEM_PROMPT",
    "Episode",
    "LLM",
    "LLMError",
    "LLMResponse",
    "LineageError",
    "LineageStore",
    "Message",
    "Note",
    "OpenAICompatibleLLM",
    "RefUpdate",
    "ScriptedLLM",
    "Skill",
    "SkillFormatError",
    "SkillLibrary",
    "Tool",
    "ToolCall",
    "ToolRegistry",
    "Version",
    "__version__",
    "register_skill_tools",
    "skill_index",
]
