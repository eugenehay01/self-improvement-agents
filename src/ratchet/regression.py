"""Regression cases: the agent's own past successes, made replayable (M2.1).

A :class:`RegressionCase` is a task plus one or more :class:`Check` specs that a
final answer must satisfy. Cases are harvested from successful episodes with
:func:`case_from_episode` and later replayed by the evaluator (M2.2) so the
improvement gate (M2.3) can refuse any candidate that breaks something that
used to work.

Checks are plain data (kind + value + options), never live callables, so cases
stay serialisable and content-addressable. Python predicates are referenced by
name and resolved at check time from a caller-supplied registry.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from .types import Episode

CheckKind = Literal["exact", "contains", "regex", "predicate"]
CHECK_KINDS: tuple[str, ...] = ("exact", "contains", "regex", "predicate")

Predicate = Callable[[str], bool]


def _normalize(text: str, *, case_sensitive: bool) -> str:
    text = " ".join(text.split())
    return text if case_sensitive else text.casefold()


@dataclass(frozen=True)
class CheckResult:
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class Check:
    """One assertion about a final answer.

    - ``exact``: whitespace-normalised equality with ``value``.
    - ``contains``: ``value`` appears in the (normalised) answer.
    - ``regex``: ``re.search(value, answer)`` matches.
    - ``predicate``: ``predicates[value](answer)`` returns truthy.

    ``case_sensitive`` (default False) applies to exact and contains.
    """

    kind: CheckKind
    value: str
    case_sensitive: bool = False

    def __post_init__(self) -> None:
        if self.kind not in CHECK_KINDS:
            raise ValueError(f"unknown check kind {self.kind!r}; expected one of {CHECK_KINDS}")
        if self.kind == "regex":
            re.compile(self.value)

    def run(self, answer: str | None, predicates: Mapping[str, Predicate] | None = None) -> CheckResult:
        if answer is None:
            return CheckResult(False, "no final answer")
        if self.kind == "predicate":
            fn = (predicates or {}).get(self.value)
            if fn is None:
                return CheckResult(False, f"unknown predicate {self.value!r}")
            try:
                ok = bool(fn(answer))
            except Exception as exc:  # noqa: BLE001 - a crashing predicate is a failed check
                return CheckResult(False, f"predicate {self.value!r} raised {type(exc).__name__}: {exc}")
            return CheckResult(ok, "" if ok else f"predicate {self.value!r} returned false")
        if self.kind == "regex":
            ok = re.search(self.value, answer) is not None
            return CheckResult(ok, "" if ok else f"no match for /{self.value}/")
        got = _normalize(answer, case_sensitive=self.case_sensitive)
        want = _normalize(self.value, case_sensitive=self.case_sensitive)
        ok = got == want if self.kind == "exact" else want in got
        return CheckResult(ok, "" if ok else f"{self.kind} check failed: expected {self.value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "value": self.value, "case_sensitive": self.case_sensitive}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Check":
        return cls(kind=data["kind"], value=data["value"], case_sensitive=bool(data.get("case_sensitive", False)))


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    passed: bool
    results: tuple[CheckResult, ...]

    @property
    def failures(self) -> list[str]:
        return [r.detail for r in self.results if not r.passed]


@dataclass(frozen=True)
class RegressionCase:
    """A replayable task with checks. ``id`` is a hash of task + checks only."""

    task: str
    checks: tuple[Check, ...]
    source_episode_id: str | None = None
    tags: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.task.strip():
            raise ValueError("regression case task must be non-empty")
        if not self.checks:
            raise ValueError("regression case needs at least one check")
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "tags", tuple(self.tags))

    @property
    def id(self) -> str:
        identity = {"task": self.task, "checks": [c.to_dict() for c in self.checks]}
        blob = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def evaluate(self, answer: str | None, predicates: Mapping[str, Predicate] | None = None) -> CaseResult:
        """Run every check (no short-circuit, so all failures are reported)."""
        results = tuple(c.run(answer, predicates) for c in self.checks)
        return CaseResult(self.id, all(r.passed for r in results), results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "task": self.task,
            "checks": [c.to_dict() for c in self.checks],
            "source_episode_id": self.source_episode_id,
            "tags": list(self.tags),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegressionCase":
        case = cls(
            task=data["task"],
            checks=tuple(Check.from_dict(c) for c in data["checks"]),
            source_episode_id=data.get("source_episode_id"),
            tags=tuple(data.get("tags", ())),
        )
        if "id" in data and data["id"] != case.id:
            raise ValueError(f"regression case id mismatch: stored {data['id']!r}, computed {case.id!r}")
        return case


def case_from_episode(
    episode: Episode,
    checks: list[Check] | tuple[Check, ...] | None = None,
    *,
    tags: tuple[str, ...] = (),
) -> RegressionCase | None:
    """Harvest a successful episode into a regression case.

    Returns ``None`` for episodes that did not succeed or have no final answer;
    the ratchet only locks in behaviour that actually worked. Without explicit
    ``checks`` the case asserts the same (whitespace/case-normalised) answer.
    """
    if not episode.succeeded or not (episode.final_answer or "").strip():
        return None
    if checks is None:
        checks = (Check("exact", episode.final_answer or ""),)
    return RegressionCase(task=episode.task, checks=tuple(checks), source_episode_id=episode.id, tags=tags)
