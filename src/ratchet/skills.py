"""Skills: ``SKILL.md`` documents stored as versioned lineage artifacts.

A skill is a markdown document with agentskills.io-style frontmatter::

    ---
    name: pdf-extract
    description: Extract text and tables from PDF files.
    license: MIT
    metadata:
      version: "1.0"
    ---
    # Instructions
    ...

Only a small, safe subset of YAML is parsed (no PyYAML dependency): top-level
``key: value`` scalars, optional single/double quotes, and one level of nested
``key: value`` mappings. :class:`SkillLibrary` stores each skill as a
``kind="skill"`` artifact in a :class:`~ratchet.lineage.LineageStore`, so every
edit is a version and new skills can be held as unpromoted candidates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .lineage import LineageStore, Version
from .tools import ToolRegistry

# Note key written by ImprovementGate (kept here to avoid a circular import).
GATE_VERDICT_NOTE = "gate_verdict"

SKILL_KIND = "skill"
_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_KEY_RE = re.compile(r"^([A-Za-z0-9_-]+):(?:\s+(.*))?$")


class SkillFormatError(ValueError):
    """Raised when a ``SKILL.md`` document is malformed or invalid."""


def _scalar(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    return raw


def _quote(value: str) -> str:
    if value == "" or value != value.strip() or value[0] in "\"'[{>|&*!%@#" or ": " in value or " #" in value:
        return f'"{value}"' if '"' not in value else f"'{value}'"
    return value


def _parse_frontmatter(lines: list[str]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    current: dict[str, str] | None = None
    for n, line in enumerate(lines, start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line[0] in " \t":
            match = _KEY_RE.match(line.strip())
            if current is None or not match or match.group(2) is None:
                raise SkillFormatError(f"line {n}: unsupported frontmatter syntax: {line!r}")
            current[match.group(1)] = _scalar(match.group(2))
            continue
        match = _KEY_RE.match(line)
        if not match:
            raise SkillFormatError(f"line {n}: expected 'key: value', got {line!r}")
        key, value = match.group(1), match.group(2)
        if key in data:
            raise SkillFormatError(f"line {n}: duplicate key {key!r}")
        if value is None or not value.strip():
            current = data[key] = {}
        else:
            current = None
            data[key] = _scalar(value)
    return data


@dataclass(frozen=True)
class Skill:
    """A parsed skill: required ``name`` and ``description``, extra frontmatter, and a body."""

    name: str
    description: str
    body: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (1 <= len(self.name) <= 64) or not _NAME_RE.match(self.name):
            raise SkillFormatError(f"invalid skill name {self.name!r}: use 1-64 lowercase letters, digits, hyphens")
        if not self.description.strip() or len(self.description) > 1024:
            raise SkillFormatError("skill description must be 1-1024 non-blank characters")

    @classmethod
    def parse(cls, text: str) -> "Skill":
        lines = text.splitlines()
        if not lines or lines[0].strip() != "---":
            raise SkillFormatError("SKILL.md must start with a '---' frontmatter line")
        try:
            end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
        except StopIteration:
            raise SkillFormatError("unterminated frontmatter (missing closing '---')") from None
        data = _parse_frontmatter(lines[1:end])
        for required in ("name", "description"):
            if not isinstance(data.get(required), str):
                raise SkillFormatError(f"frontmatter is missing required string field {required!r}")
        name, description = data.pop("name"), data.pop("description")
        body = "\n".join(lines[end + 1 :]).strip("\n")
        return cls(name=name, description=description, body=body, extra=data)

    def to_markdown(self) -> str:
        out = ["---", f"name: {self.name}", f"description: {_quote(self.description)}"]
        for key, value in self.extra.items():
            if isinstance(value, dict):
                out.append(f"{key}:")
                out.extend(f"  {k}: {_quote(str(v))}" for k, v in value.items())
            else:
                out.append(f"{key}: {_quote(str(value))}")
        out.append("---")
        return "\n".join(out) + "\n" + (self.body.strip("\n") + "\n" if self.body.strip() else "")


class SkillLibrary:
    """Skills stored as versioned ``kind="skill"`` artifacts in a lineage store.

    ``add(..., candidate=True)`` records a version without activating it; the
    improvement gate later promotes it with :meth:`LineageStore.promote`.
    """

    def __init__(self, store: LineageStore | None = None) -> None:
        self.store = store if store is not None else LineageStore()

    def add(self, skill: Skill | str, *, author: str = "agent", message: str = "", candidate: bool = False) -> Version:
        skill = Skill.parse(skill) if isinstance(skill, str) else skill
        return self.store.commit(
            SKILL_KIND, skill.name, skill.to_markdown(),
            author=author, message=message or f"update skill {skill.name}", move_head=not candidate,
        )

    def get(self, name: str) -> Skill | None:
        """The active (promoted) version of a skill, or ``None`` if absent or retired."""
        content = self.store.content(SKILL_KIND, name)
        return Skill.parse(content) if content is not None else None

    def get_version(self, version_id: str) -> Skill:
        version = self.store.get(version_id)
        if version.kind != SKILL_KIND or version.content is None:
            raise SkillFormatError(f"version {version.short_id} is not a live skill")
        return Skill.parse(version.content)

    def list(self) -> list[Skill]:
        """All active skills, sorted by name."""
        return [Skill.parse(v.content) for v in self.store.artifacts(SKILL_KIND) if v.content is not None]

    def candidates(self, name: str, *, include_rejected: bool = False) -> list[Version]:
        """Versions of a skill outside the active lineage, oldest first.

        Versions whose latest ``gate_verdict`` note is a rejection are hidden
        unless ``include_rejected=True``; they stay in the store for audit.
        """
        active = {v.id for v in self.store.history(SKILL_KIND, name)}
        pending = [v for v in self.store.versions(SKILL_KIND, name) if v.id not in active]
        return pending if include_rejected else [v for v in pending if not self.is_rejected(v.id)]

    def is_rejected(self, version_id: str) -> bool:
        """True if the most recent improvement-gate verdict on this version rejected it."""
        notes = self.store.notes(version_id, GATE_VERDICT_NOTE)
        return bool(notes) and isinstance(notes[-1].value, dict) and notes[-1].value.get("decision") == "reject"

    def remove(self, name: str, *, author: str = "agent", message: str = "retire skill") -> Version:
        return self.store.retire(SKILL_KIND, name, author=author, message=message)


def skill_index(library: SkillLibrary) -> str:
    """A compact index of active skills (name + description) for the system prompt.

    This is the progressive-disclosure layer: the model sees one line per skill
    and loads a full body on demand with the ``use_skill`` tool. Returns an empty
    string when there are no active skills.
    """
    skills = library.list()
    if not skills:
        return ""
    lines = [
        "## Skills",
        "You have these skills. Call `use_skill` with a skill name to load its full "
        "instructions before relying on it; call `list_skills` to refresh this list.",
    ]
    lines.extend(f"- {s.name}: {' '.join(s.description.split())}" for s in skills)
    return "\n".join(lines)


def register_skill_tools(registry: ToolRegistry, library: SkillLibrary) -> None:
    """Register ``list_skills`` and ``use_skill`` on ``registry``, reading ``library`` live.

    Tools always see the currently promoted versions, so a skill promoted by the
    improvement gate becomes usable without rebuilding the agent. Names that are
    already registered are left alone.
    """
    if "list_skills" not in registry:

        def list_skills() -> list:
            """List the active skills by name and description."""
            return [{"name": s.name, "description": s.description} for s in library.list()]

        registry.register(list_skills)

    if "use_skill" not in registry:

        def use_skill(name: str) -> str:
            """Load the full instructions of a skill by name."""
            skill = library.get(name)
            if skill is None:
                known = ", ".join(s.name for s in library.list()) or "none"
                return f"ERROR: unknown skill {name!r} (available: {known})"
            return f"# Skill: {skill.name}\n{skill.description}\n\n{skill.body}".rstrip() + "\n"

        registry.register(use_skill)
