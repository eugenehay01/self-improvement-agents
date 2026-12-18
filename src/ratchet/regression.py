"""Regression cases: the agent's own past successes, made replayable (M2.1).

A :class:`RegressionCase` is a task plus one or more :class:`Check` specs that a
final answer must satisfy. Cases are harvested from successful episodes with
:func:`case_from_episode`, stored in a :class:`RegressionSuite`, and later
replayed by the evaluator (M2.2) so the improvement gate (M2.3) can refuse any
candidate that breaks something that used to work.

Checks are plain data (kind + value + options), never live callables, so cases
stay serialisable and content-addressable. Python predicates are referenced by
name and resolved from a caller-supplied registry, and ``judge`` checks use a
caller-supplied :class:`~ratchet.llm.LLM` at check time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .llm import LLM
from .types import Episode, Message

CheckKind = Literal["exact", "contains", "regex", "predicate", "judge"]
CHECK_KINDS: tuple[str, ...] = ("exact", "contains", "regex", "predicate", "judge")

Predicate = Callable[[str], bool]

_JUDGE_SYSTEM_PROMPT = (
    "You are a strict regression-test judge. Decide whether the candidate answer "
    "satisfies the rubric for the given task. Respond with ONLY a JSON object: "
    '{"passed": true/false, "reason": "brief explanation"}.'
)
_VERDICT_LINE_RE = re.compile(r"^\s*(?:verdict\s*:\s*)?(PASS|FAIL)\b[:\-\s]*(.*)$", re.IGNORECASE)


def _normalize(text: str, *, case_sensitive: bool) -> str:
    text = " ".join(text.split())
    return text if case_sensitive else text.casefold()


def _parse_judge_verdict(raw: str) -> tuple[bool, str] | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for snippet in candidates:
        try:
            data = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            reason = str(data.get("reason", "")).strip()
            if isinstance(data.get("passed"), bool):
                return data["passed"], reason
            verdict = data.get("verdict")
            if isinstance(verdict, str) and verdict.strip().upper() in ("PASS", "FAIL"):
                return verdict.strip().upper() == "PASS", reason
    first_line = next((ln for ln in text.splitlines() if ln.strip()), "")
    match = _VERDICT_LINE_RE.match(first_line)
    if match:
        return match.group(1).upper() == "PASS", match.group(2).strip()
    return None


def _run_judge(rubric: str, answer: str, judge_llm: LLM | None, task: str | None) -> CheckResult:
    if judge_llm is None:
        return CheckResult(False, "judge check requires judge_llm")
    parts = []
    if task is not None:
        parts.append(f"Task:\n{task}")
    parts.append(f"Rubric:\n{rubric}")
    parts.append(f"Candidate answer:\n{answer}")
    messages = [
        Message(role="system", content=_JUDGE_SYSTEM_PROMPT),
        Message(role="user", content="\n\n".join(parts)),
    ]
    try:
        response = judge_llm.complete(messages)
    except Exception as exc:  # noqa: BLE001 - a failing judge call is a failed check
        return CheckResult(False, f"judge llm raised {type(exc).__name__}: {exc}")
    parsed = _parse_judge_verdict(response.content)
    if parsed is None:
        return CheckResult(False, f"unparseable judge verdict: {response.content.strip()[:120]!r}")
    passed, reason = parsed
    return CheckResult(passed, reason if (passed or reason) else "judge returned fail")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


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
    - ``judge``: ``judge_llm`` evaluates the answer against rubric ``value``.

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
        if self.kind == "judge" and not self.value.strip():
            raise ValueError("judge check rubric must be non-empty")

    def run(
        self,
        answer: str | None,
        predicates: Mapping[str, Predicate] | None = None,
        *,
        judge_llm: LLM | None = None,
        task: str | None = None,
    ) -> CheckResult:
        if answer is None:
            return CheckResult(False, "no final answer")
        if self.kind == "judge":
            return _run_judge(self.value, answer, judge_llm, task)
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

    def evaluate(
        self,
        answer: str | None,
        predicates: Mapping[str, Predicate] | None = None,
        *,
        judge_llm: LLM | None = None,
    ) -> CaseResult:
        """Run every check (no short-circuit, so all failures are reported)."""
        results = tuple(c.run(answer, predicates, judge_llm=judge_llm, task=self.task) for c in self.checks)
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


class RegressionSuite:
    """A deduplicated collection of :class:`RegressionCase` items, optionally backed by JSONL."""

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else None
        self._cases: dict[str, RegressionCase] = {}
        if self.path is not None and self.path.exists():
            self.load()

    def add(self, case: RegressionCase) -> bool:
        """Add ``case`` if its id is not already present; return True if added."""
        if case.id in self._cases:
            return False
        self._cases[case.id] = case
        if self.path is not None:
            self.save()
        return True

    def add_from_episode(
        self,
        episode: Episode,
        checks: list[Check] | tuple[Check, ...] | None = None,
        *,
        tags: tuple[str, ...] = (),
    ) -> RegressionCase | None:
        """Harvest ``episode`` and add the resulting case (deduped by id)."""
        case = case_from_episode(episode, checks, tags=tags)
        if case is None:
            return None
        self.add(case)
        return self._cases[case.id]

    def get(self, case_id: str) -> RegressionCase | None:
        return self._cases.get(case_id)

    def remove(self, case_id: str) -> bool:
        """Remove a case by id; return True if it was present."""
        if case_id not in self._cases:
            return False
        del self._cases[case_id]
        if self.path is not None:
            self.save()
        return True

    def cases(self, *, tag: str | None = None) -> list[RegressionCase]:
        if tag is None:
            return list(self._cases.values())
        return [c for c in self._cases.values() if tag in c.tags]

    def __len__(self) -> int:
        return len(self._cases)

    def __iter__(self) -> Iterator[RegressionCase]:
        return iter(self._cases.values())

    def __contains__(self, item: object) -> bool:
        if isinstance(item, RegressionCase):
            return item.id in self._cases
        return item in self._cases

    def save(self, path: str | os.PathLike[str] | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path configured for RegressionSuite.save()")
        lines = [json.dumps(c.to_dict(), sort_keys=True, ensure_ascii=False) for c in self._cases.values()]
        _atomic_write(target, ("\n".join(lines) + "\n") if lines else "")

    def load(self, path: str | os.PathLike[str] | None = None) -> None:
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("no path configured for RegressionSuite.load()")
        loaded: dict[str, RegressionCase] = {}
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                case = RegressionCase.from_dict(json.loads(line))
                loaded.setdefault(case.id, case)
        self._cases = loaded
