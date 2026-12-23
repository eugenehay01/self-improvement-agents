"""Evaluator: replay a regression suite against a candidate (M2.2).

The evaluator runs every case in a :class:`~ratchet.regression.RegressionSuite`
through a candidate runner (usually an :class:`~ratchet.agent.Agent` built from
the candidate configuration) and aggregates the outcomes into an
:class:`EvaluationReport`: per-case results, pass-rate, and cost (steps and
wall-clock time).

This module deliberately knows nothing about *which* configuration is being
evaluated. The caller labels a run with ``snapshot_id`` (for example
``LineageStore.snapshot_id(store.snapshot())``). When a :class:`VerdictCache`
is attached and ``snapshot_id`` is provided, verdicts are cached by
``(case.id, snapshot_id)`` so unchanged cases are not replayed across runs.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .llm import LLM
from .regression import CaseResult, CheckResult, Predicate, RegressionCase, RegressionSuite
from .types import Episode


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")
        os.replace(tmp_name, path)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


@runtime_checkable
class Runner(Protocol):
    """Anything that can run a task and return an :class:`Episode` (e.g. ``Agent``)."""

    def run(self, task: str) -> Episode:  # pragma: no cover - protocol
        ...


def _failed_episode(task: str, error: str) -> Episode:
    episode = Episode(task=task, stop_reason="error", error=error)
    episode.finished_at = time.time()
    return episode


@dataclass(frozen=True)
class CaseEvaluation:
    """The outcome of replaying one regression case."""

    case_id: str
    task: str
    episode: Episode
    result: CaseResult
    duration_s: float
    cached: bool = False

    @property
    def passed(self) -> bool:
        return self.result.passed

    @property
    def answer(self) -> str | None:
        return self.episode.final_answer

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task": self.task,
            "passed": self.passed,
            "answer": self.answer,
            "failures": self.result.failures,
            "checks": [{"passed": r.passed, "detail": r.detail} for r in self.result.results],
            "stop_reason": self.episode.stop_reason,
            "error": self.episode.error,
            "steps": self.episode.steps,
            "episode_id": self.episode.id,
            "duration_s": self.duration_s,
            "cached": self.cached,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaseEvaluation":
        checks = tuple(CheckResult(bool(c["passed"]), str(c["detail"])) for c in data.get("checks", ()))
        result = CaseResult(case_id=data["case_id"], passed=bool(data["passed"]), results=checks)
        episode = Episode(
            task=data["task"],
            final_answer=data.get("answer"),
            stop_reason=data.get("stop_reason", "final_answer"),
            steps=int(data.get("steps", 0)),
            error=data.get("error"),
            id=data.get("episode_id", ""),
        )
        return cls(
            case_id=data["case_id"],
            task=data["task"],
            episode=episode,
            result=result,
            duration_s=float(data.get("duration_s", 0.0)),
            cached=bool(data.get("cached", False)),
        )


@dataclass(frozen=True)
class EvaluationReport:
    """Aggregated results of evaluating one suite against one candidate."""

    cases: tuple[CaseEvaluation, ...]
    snapshot_id: str | None = None
    started_at: float = 0.0
    duration_s: float = 0.0

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(1 for c in self.cases if c.passed)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def pass_rate(self) -> float:
        """Fraction of cases that passed; ``0.0`` for an empty report."""
        return self.passed / self.total if self.total else 0.0

    @property
    def total_steps(self) -> int:
        """Total agent steps across all cases (a provider-agnostic cost proxy)."""
        return sum(c.episode.steps for c in self.cases)

    @property
    def errors(self) -> int:
        """Number of cases whose episode ended with stop_reason == "error"."""
        return sum(1 for c in self.cases if c.episode.stop_reason == "error")

    @property
    def cached_hits(self) -> int:
        """Number of case verdicts served from :class:`VerdictCache`."""
        return sum(1 for c in self.cases if c.cached)

    def passing_ids(self) -> set[str]:
        return {c.case_id for c in self.cases if c.passed}

    def failing_ids(self) -> set[str]:
        return {c.case_id for c in self.cases if not c.passed}

    def get(self, case_id: str) -> CaseEvaluation | None:
        return next((c for c in self.cases if c.case_id == case_id), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "started_at": self.started_at,
            "duration_s": self.duration_s,
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "pass_rate": self.pass_rate,
            "total_steps": self.total_steps,
            "errors": self.errors,
            "cached_hits": self.cached_hits,
            "cases": [c.to_dict() for c in self.cases],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationReport":
        cases = tuple(CaseEvaluation.from_dict(c) for c in data.get("cases", ()))
        return cls(
            cases=cases,
            snapshot_id=data.get("snapshot_id"),
            started_at=float(data.get("started_at", 0.0)),
            duration_s=float(data.get("duration_s", 0.0)),
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Persist this report as JSON (atomic write)."""
        dest = Path(path)
        _atomic_write_json(dest, self.to_dict())
        return dest

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "EvaluationReport":
        """Load a previously saved report from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


class VerdictCache:
    """Cache of :class:`CaseEvaluation` verdicts keyed by ``(case_id, snapshot_id)``.

    Works in memory or backed by a JSON file (atomic writes via ``os.replace``).
    """

    def __init__(self, path: str | os.PathLike[str] | None = None):
        self.path = Path(path) if path is not None else None
        self._entries: dict[tuple[str, str], CaseEvaluation] = {}
        if self.path is not None and self.path.exists():
            self.load()

    def get(self, case_id: str, snapshot_id: str) -> CaseEvaluation | None:
        entry = self._entries.get((case_id, snapshot_id))
        return replace(entry, cached=True) if entry is not None else None

    def put(self, snapshot_id: str, evaluation: CaseEvaluation) -> None:
        self._entries[(evaluation.case_id, snapshot_id)] = replace(evaluation, cached=False)
        if self.path is not None:
            self.save()

    def clear(self, snapshot_id: str | None = None) -> int:
        """Remove all entries, or only those for ``snapshot_id``. Returns count removed."""
        if snapshot_id is None:
            removed = len(self._entries)
            self._entries.clear()
        else:
            keys = [k for k in self._entries if k[1] == snapshot_id]
            for k in keys:
                del self._entries[k]
            removed = len(keys)
        if removed and self.path is not None:
            self.save()
        return removed

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: tuple[str, str]) -> bool:
        return key in self._entries

    def save(self) -> None:
        if self.path is None:
            raise ValueError("cannot save an in-memory VerdictCache without a path")
        payload = [
            {"snapshot_id": snap_id, "evaluation": ev.to_dict()}
            for (_, snap_id), ev in sorted(self._entries.items())
        ]
        _atomic_write_json(self.path, payload)

    def load(self) -> None:
        if self.path is None:
            raise ValueError("cannot load an in-memory VerdictCache without a path")
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self._entries.clear()
        for item in raw:
            ev = replace(CaseEvaluation.from_dict(item["evaluation"]), cached=False)
            self._entries[(ev.case_id, item["snapshot_id"])] = ev


class Evaluator:
    """Replay regression cases through a candidate runner.

    ``runner`` is an :class:`~ratchet.agent.Agent` or any object with
    ``run(task) -> Episode``. ``predicates`` and ``judge_llm`` are forwarded to
    the checks. A runner that raises, or returns something other than an
    ``Episode``, fails that case (recorded with stop_reason == "error")
    instead of aborting the whole evaluation.

    When ``cache`` is provided and ``evaluate`` is called with a non-empty
    ``snapshot_id``, previously recorded verdicts for ``(case.id, snapshot_id)``
    are reused without invoking ``runner``. Error episodes are not cached unless
    ``cache_errors=True``.
    """

    def __init__(
        self,
        runner: Runner,
        *,
        predicates: dict[str, Predicate] | None = None,
        judge_llm: LLM | None = None,
        cache: VerdictCache | None = None,
        cache_errors: bool = False,
    ):
        self.runner = runner
        self.predicates = predicates
        self.judge_llm = judge_llm
        self.cache = cache
        self.cache_errors = cache_errors

    def run_case(self, case: RegressionCase) -> CaseEvaluation:
        start = time.perf_counter()
        try:
            episode = self.runner.run(case.task)
            if not isinstance(episode, Episode):
                episode = _failed_episode(case.task, f"runner returned {type(episode).__name__}, expected Episode")
        except Exception as exc:  # noqa: BLE001 - a crashing candidate fails the case
            episode = _failed_episode(case.task, f"runner raised {type(exc).__name__}: {exc}")
        result = case.evaluate(episode.final_answer, self.predicates, judge_llm=self.judge_llm)
        return CaseEvaluation(case.id, case.task, episode, result, time.perf_counter() - start)

    def evaluate(
        self,
        suite: RegressionSuite | Iterable[RegressionCase],
        *,
        snapshot_id: str | None = None,
        tag: str | None = None,
        use_cache: bool = True,
    ) -> EvaluationReport:
        """Run every case (optionally only those tagged ``tag``) and build a report."""
        if isinstance(suite, RegressionSuite):
            cases: list[RegressionCase] = suite.cases(tag=tag)
        else:
            cases = [c for c in suite if tag is None or tag in c.tags]
        started_at = time.time()
        start = time.perf_counter()
        results: list[CaseEvaluation] = []
        can_cache = self.cache is not None and bool(snapshot_id)
        for case in cases:
            if can_cache and use_cache:
                assert self.cache is not None and snapshot_id is not None
                hit = self.cache.get(case.id, snapshot_id)
                if hit is not None:
                    results.append(hit)
                    continue
            ev = self.run_case(case)
            if can_cache and (self.cache_errors or ev.episode.stop_reason != "error"):
                assert self.cache is not None and snapshot_id is not None
                self.cache.put(snapshot_id, ev)
            results.append(ev)
        return EvaluationReport(tuple(results), snapshot_id, started_at, time.perf_counter() - start)
