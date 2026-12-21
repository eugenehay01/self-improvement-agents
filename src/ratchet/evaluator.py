"""Evaluator: replay a regression suite against a candidate (M2.2, part 1).

The evaluator runs every case in a :class:`~ratchet.regression.RegressionSuite`
through a candidate runner (usually an :class:`~ratchet.agent.Agent` built from
the candidate configuration) and aggregates the outcomes into an
:class:`EvaluationReport`: per-case results, pass-rate, and cost (steps and
wall-clock time).

This module deliberately knows nothing about *which* configuration is being
evaluated. The caller labels a run with ``snapshot_id`` (for example
``LineageStore.snapshot_id(store.snapshot())``); caching verdicts by
``(case.id, snapshot_id)`` and persisting reports come in M2.2 part 2.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from .llm import LLM
from .regression import CaseResult, Predicate, RegressionCase, RegressionSuite
from .types import Episode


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
        }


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
            "cases": [c.to_dict() for c in self.cases],
        }


class Evaluator:
    """Replay regression cases through a candidate runner.

    ``runner`` is an :class:`~ratchet.agent.Agent` or any object with
    ``run(task) -> Episode``. ``predicates`` and ``judge_llm`` are forwarded to
    the checks. A runner that raises, or returns something other than an
    ``Episode``, fails that case (recorded with stop_reason == "error")
    instead of aborting the whole evaluation.
    """

    def __init__(
        self,
        runner: Runner,
        *,
        predicates: dict[str, Predicate] | None = None,
        judge_llm: LLM | None = None,
    ):
        self.runner = runner
        self.predicates = predicates
        self.judge_llm = judge_llm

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
    ) -> EvaluationReport:
        """Run every case (optionally only those tagged ``tag``) and build a report."""
        if isinstance(suite, RegressionSuite):
            cases: list[RegressionCase] = suite.cases(tag=tag)
        else:
            cases = [c for c in suite if tag is None or tag in c.tags]
        started_at = time.time()
        start = time.perf_counter()
        results = tuple(self.run_case(c) for c in cases)
        return EvaluationReport(results, snapshot_id, started_at, time.perf_counter() - start)
