"""Reflector: turn an episode into a gated skill candidate (M2.4).

After a run, the reflector shows the model a compact transcript of the episode
plus the index of active skills and asks it to write one new or revised
``SKILL.md`` (or to answer ``NO_SKILL`` when nothing reusable was learned).
The proposal is committed with ``move_head=False``, so it is only a
*candidate*: the agent keeps using the current skills until the improvement
gate promotes it. This is Hermes-style learning from experience, but nothing
the model writes takes effect without passing the regression suite.

Pass ``gate=ImprovementGate(...)`` to review each proposal right away: the
candidate is promoted only on a ``"promote"`` verdict, and a rejection is
recorded on the version (and hidden from ``SkillLibrary.candidates()``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .lineage import Version
from .llm import LLM
from .skills import SKILL_KIND, Skill, SkillFormatError, SkillLibrary, skill_index
from .types import Episode, Message

if TYPE_CHECKING:
    from .gate import GateVerdict, ImprovementGate

NO_SKILL = "NO_SKILL"

REFLECT_PROMPT = f"""You review a finished agent episode and distil reusable know-how into a skill.

A skill is a SKILL.md document: YAML frontmatter with a lowercase hyphenated
`name` and a one-line `description`, then markdown instructions that would help
an agent solve similar tasks faster or more reliably next time.

Rules:
- Write exactly one skill, inside a single ```markdown fenced block.
- To improve an existing skill, reuse its exact name and write the full revised document.
- Keep it general: no secrets, no one-off values from this task.
- If the episode teaches nothing reusable, reply with only {NO_SKILL}."""

_FENCE_RE = re.compile(r"```(?:markdown|md)?[ \t]*\n(.*?)\n```", re.DOTALL)


def render_episode(episode: Episode, *, max_chars: int = 6000) -> str:
    """A compact plain-text transcript of an episode, truncated to ``max_chars``."""
    lines = [f"Task: {episode.task}", f"Outcome: {episode.stop_reason} after {episode.steps} step(s)"]
    for m in episode.messages:
        if m.role == "system":
            continue
        text = " ".join(m.content.split())
        calls = ", ".join(f"{tc.name}({tc.arguments})" for tc in m.tool_calls)
        lines.append(f"[{m.role}] {text}" + (f" -> calls: {calls}" if calls else ""))
    if episode.final_answer is not None:
        lines.append(f"Final answer: {episode.final_answer}")
    if episode.error:
        lines.append(f"Error: {episode.error}")
    out = "\n".join(lines)
    return out if len(out) <= max_chars else out[: max_chars - 15] + "\n...[truncated]"


def parse_reflection(text: str) -> Skill | None:
    """Parse the model's reply into a :class:`Skill`, or ``None`` for ``NO_SKILL``.

    Accepts a fenced ``markdown``/``md`` block or a bare document that starts
    with ``---``. Raises :class:`SkillFormatError` for anything else.
    """
    stripped = text.strip()
    if stripped.strip("`. ") == NO_SKILL:
        return None
    match = _FENCE_RE.search(stripped)
    doc = match.group(1) if match else stripped
    if not doc.lstrip().startswith("---"):
        raise SkillFormatError("reflection did not contain a SKILL.md document")
    return Skill.parse(doc.strip())


@dataclass(frozen=True)
class Reflection:
    """The outcome of reflecting on one episode."""

    episode_id: str
    skill: Skill | None = None
    version: Version | None = None
    revises: bool = False
    reason: str = ""
    verdict: GateVerdict | None = None

    @property
    def proposed(self) -> bool:
        return self.version is not None

    @property
    def promoted(self) -> bool:
        """True only if the gate reviewed the candidate and actually promoted it."""
        return self.verdict is not None and self.verdict.promoted


class Reflector:
    """Proposes skill candidates from episodes without activating them."""

    def __init__(
        self, llm: LLM, library: SkillLibrary, *, author: str = "reflector",
        only_successful: bool = True, max_transcript_chars: int = 6000,
        gate: ImprovementGate | None = None,
    ) -> None:
        self.llm = llm
        self.library = library
        self.author = author
        self.only_successful = only_successful
        self.max_transcript_chars = max_transcript_chars
        self.gate = gate

    def prompt(self, episode: Episode) -> list[Message]:
        index = skill_index(self.library) or "(no active skills yet)"
        user = f"{index}\n\n## Episode\n{render_episode(episode, max_chars=self.max_transcript_chars)}"
        return [Message(role="system", content=REFLECT_PROMPT), Message(role="user", content=user)]

    def reflect(self, episode: Episode) -> Reflection:
        """Ask the model for a skill and commit it as an unpromoted candidate."""
        if self.only_successful and not episode.succeeded:
            return Reflection(episode.id, reason=f"skipped: episode did not succeed ({episode.stop_reason})")
        try:
            reply = self.llm.complete(self.prompt(episode)).content
            skill = parse_reflection(reply)
        except SkillFormatError as exc:
            return Reflection(episode.id, reason=f"unparseable reflection: {exc}")
        except Exception as exc:  # noqa: BLE001 - a broken backend must not crash the agent
            return Reflection(episode.id, reason=f"reflection failed: {type(exc).__name__}: {exc}")
        if skill is None:
            return Reflection(episode.id, reason="model reported nothing reusable")
        current = self.library.get(skill.name)
        if current == skill:
            return Reflection(episode.id, skill=skill, revises=True, reason="identical to the active skill")
        version = self.library.store.commit(
            SKILL_KIND, skill.name, skill.to_markdown(), author=self.author,
            message=f"reflect: {'revise' if current else 'propose'} skill {skill.name}",
            metadata={"source_episode": episode.id}, move_head=False,
        )
        result = Reflection(episode.id, skill=skill, version=version, revises=current is not None,
                            reason="candidate committed; awaiting the improvement gate")
        return self._review(result) if self.gate is not None else result

    def _review(self, result: Reflection) -> Reflection:
        """Run the gate on a fresh candidate; failures leave it pending, never raise."""
        assert self.gate is not None and result.version is not None
        try:
            verdict = self.gate.review(result.version.id)
        except Exception as exc:  # noqa: BLE001 - the candidate stays pending for a later review
            return replace(result, reason=f"gate review failed: {type(exc).__name__}: {exc}")
        if verdict.promoted:
            reason = "promoted by the improvement gate"
        else:
            reason = "rejected by the improvement gate: " + "; ".join(verdict.reasons)
        return replace(result, verdict=verdict, reason=reason)
