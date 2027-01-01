"""Improvement gate: compare a candidate evaluation against a baseline (M2.3).

The gate is the ratchet's decision rule. Given a baseline
:class:``~ratchet.evaluator.EvaluationReport`` (normally the current ``HEAD``)
and a candidate report, :func:``compare_reports`` classifies every baseline case
as a regression, an improvement, or unchanged, and applies a
:class:``GatePolicy`` to produce a :class:``GateVerdict`` of ``"promote"`` or
``"reject"``.

The default policy is a strict ratchet: no previously-passing case may fail,
the pass rate may not drop, and the number of error episodes may not grow.

:class:``ImprovementGate`` wires this rule to a :class:``~ratchet.lineage.LineageStore``:
it evaluates ``HEAD`` and a candidate version, promotes the candidate only on a
``"promote"`` verdict, and records every verdict as a lineage note.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from .evaluator import EvaluationReport, Evaluator, Runner, VerdictCache
from .lineage import LineageError, LineageStore
from .llm import LLM
from .regression import Predicate, RegressionCase, RegressionSuite
from .skills import GATE_VERDICT_NOTE

Decision = Literal["promote", "reject"]

_EPS = 1e-12


@dataclass(frozen=True)
class GatePolicy:
    """Thresholds that decide whether a candidate may be promoted.

    ``allow_regressions`` is the maximum number of previously-passing cases
    allowed to fail (``0`` is the strict ratchet). ``min_pass_rate_delta`` is
    the minimum ``candidate.pass_rate - baseline.pass_rate``. If
    ``require_improvement`` is true, the candidate must have at least one
    newly-passing case or a strictly positive pass-rate delta.
    ``max_error_increase`` caps ``candidate.errors - baseline.errors``;
    ``None`` disables that check.
    """

    allow_regressions: int = 0
    min_pass_rate_delta: float = 0.0
    require_improvement: bool = False
    max_error_increase: int | None = 0

    def __post_init__(self) -> None:
        if self.allow_regressions < 0:
            raise ValueError(f"allow_regressions must be >= 0, got {self.allow_regressions}")
        if self.max_error_increase is not None and self.max_error_increase < 0:
            raise ValueError(f"max_error_increase must be >= 0 or None, got {self.max_error_increase}")


@dataclass(frozen=True)
class GateVerdict:
    """The outcome of comparing a candidate report against a baseline report."""

    decision: Decision
    reasons: tuple[str, ...]
    regressions: tuple[str, ...]
    improvements: tuple[str, ...]
    unchanged_pass: int
    unchanged_fail: int
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    baseline_errors: int
    candidate_errors: int
    baseline_snapshot_id: str | None = None
    candidate_snapshot_id: str | None = None

    @property
    def promoted(self) -> bool:
        return self.decision == "promote"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "regressions": list(self.regressions),
            "improvements": list(self.improvements),
            "unchanged_pass": self.unchanged_pass,
            "unchanged_fail": self.unchanged_fail,
            "baseline_pass_rate": self.baseline_pass_rate,
            "candidate_pass_rate": self.candidate_pass_rate,
            "pass_rate_delta": self.pass_rate_delta,
            "baseline_errors": self.baseline_errors,
            "candidate_errors": self.candidate_errors,
            "baseline_snapshot_id": self.baseline_snapshot_id,
            "candidate_snapshot_id": self.candidate_snapshot_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateVerdict":
        decision = str(data["decision"])
        if decision not in ("promote", "reject"):
            raise ValueError(f"invalid gate decision: {decision!r}")
        return cls(
            decision=decision,  # type: ignore[arg-type]
            reasons=tuple(str(r) for r in data.get("reasons", ())),
            regressions=tuple(str(r) for r in data.get("regressions", ())),
            improvements=tuple(str(r) for r in data.get("improvements", ())),
            unchanged_pass=int(data.get("unchanged_pass", 0)),
            unchanged_fail=int(data.get("unchanged_fail", 0)),
            baseline_pass_rate=float(data.get("baseline_pass_rate", 0.0)),
            candidate_pass_rate=float(data.get("candidate_pass_rate", 0.0)),
            pass_rate_delta=float(data.get("pass_rate_delta", 0.0)),
            baseline_errors=int(data.get("baseline_errors", 0)),
            candidate_errors=int(data.get("candidate_errors", 0)),
            baseline_snapshot_id=data.get("baseline_snapshot_id"),
            candidate_snapshot_id=data.get("candidate_snapshot_id"),
        )


def _ids(items: tuple[str, ...]) -> str:
    return ", ".join(items)


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    policy: GatePolicy | None = None,
) -> GateVerdict:
    """Compare ``candidate`` against ``baseline`` and decide promote or reject.

    Raises ``ValueError`` if any case in ``baseline`` is missing from
    ``candidate``, so a candidate cannot pass the ratchet by dropping cases.
    Cases that only exist in ``candidate`` are allowed; they are reflected in
    the candidate's pass rate and error count.
    """
    policy = policy if policy is not None else GatePolicy()

    base = {c.case_id: c.passed for c in baseline.cases}
    cand = {c.case_id: c.passed for c in candidate.cases}
    missing = sorted(set(base) - set(cand))
    if missing:
        raise ValueError(f"candidate report is missing {len(missing)} baseline case(s): {_ids(tuple(missing))}")

    regressions: list[str] = []
    improvements: list[str] = []
    unchanged_pass = 0
    unchanged_fail = 0
    for case_id, was_passing in base.items():
        is_passing = cand[case_id]
        if was_passing and not is_passing:
            regressions.append(case_id)
        elif not was_passing and is_passing:
            improvements.append(case_id)
        elif was_passing:
            unchanged_pass += 1
        else:
            unchanged_fail += 1
    regressions_t = tuple(sorted(regressions))
    improvements_t = tuple(sorted(improvements))

    base_rate = baseline.pass_rate
    cand_rate = candidate.pass_rate
    delta = cand_rate - base_rate
    base_errors = baseline.errors
    cand_errors = candidate.errors

    failures: list[str] = []
    if len(regressions_t) > policy.allow_regressions:
        failures.append(
            f"{len(regressions_t)} previously-passing case(s) regressed "
            f"(allowed {policy.allow_regressions}): {_ids(regressions_t)}"
        )
    if delta + _EPS < policy.min_pass_rate_delta:
        failures.append(
            f"pass rate changed by {delta:+.4f} ({base_rate:.4f} -> {cand_rate:.4f}), "
            f"below the minimum delta of {policy.min_pass_rate_delta:+.4f}"
        )
    if policy.require_improvement and not improvements_t and delta <= _EPS:
        failures.append("no improvement: no newly-passing cases and pass rate did not increase")
    if policy.max_error_increase is not None and (cand_errors - base_errors) > policy.max_error_increase:
        failures.append(
            f"error episodes increased by {cand_errors - base_errors} "
            f"({base_errors} -> {cand_errors}), above the allowed increase of {policy.max_error_increase}"
        )

    if failures:
        decision: Decision = "reject"
        reasons = tuple(failures)
    else:
        decision = "promote"
        summary = (
            f"promoted: {len(improvements_t)} improvement(s), {len(regressions_t)} regression(s), "
            f"pass rate {base_rate:.4f} -> {cand_rate:.4f} ({delta:+.4f})"
        )
        reasons = (summary,)

    return GateVerdict(
        decision=decision,
        reasons=reasons,
        regressions=regressions_t,
        improvements=improvements_t,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
        baseline_pass_rate=base_rate,
        candidate_pass_rate=cand_rate,
        pass_rate_delta=delta,
        baseline_errors=base_errors,
        candidate_errors=cand_errors,
        baseline_snapshot_id=baseline.snapshot_id,
        candidate_snapshot_id=candidate.snapshot_id,
    )


RunnerFactory = Callable[[LineageStore], Runner]
"""Builds a runner from the store's *current* heads (called once per evaluation)."""

VERDICT_NOTE_KEY = GATE_VERDICT_NOTE


class ImprovementGate:
    """Evaluate a candidate version against ``HEAD`` and promote or reject it.

    ``review(version_id)`` evaluates the regression suite twice: once with the
    current heads (the baseline) and once with the candidate's artifact head
    temporarily pointing at the candidate. Heads are always restored to the
    baseline afterwards; only a ``"promote"`` verdict moves the head for real.
    Every verdict is recorded on the candidate as an append-only lineage note
    under ``"gate_verdict"``, so rejected candidates stay auditable.

    ``runner_factory(store)`` must build a runner that reads the store's
    current heads (for example an :class:`~ratchet.agent.Agent` wired to a
    :class:`~ratchet.skills.SkillLibrary` on the same store). An empty suite is
    rejected unless ``allow_empty_suite=True``, because "no evidence" must not
    count as "no regressions".
    """

    def __init__(
        self,
        store: LineageStore,
        suite: RegressionSuite | Iterable[RegressionCase],
        runner_factory: RunnerFactory,
        *,
        policy: GatePolicy | None = None,
        predicates: dict[str, Predicate] | None = None,
        judge_llm: LLM | None = None,
        cache: VerdictCache | None = None,
        allow_empty_suite: bool = False,
    ):
        self.store = store
        self.suite = suite
        self.runner_factory = runner_factory
        self.policy = policy if policy is not None else GatePolicy()
        self.predicates = predicates
        self.judge_llm = judge_llm
        self.cache = cache
        self.allow_empty_suite = allow_empty_suite

    def _evaluate(self, snapshot_id: str) -> EvaluationReport:
        evaluator = Evaluator(
            self.runner_factory(self.store),
            predicates=self.predicates,
            judge_llm=self.judge_llm,
            cache=self.cache,
        )
        return evaluator.evaluate(self.suite, snapshot_id=snapshot_id)

    def review(self, version_id: str, *, promote: bool = True) -> GateVerdict:
        """Gate one candidate version. With ``promote=False`` it is a dry run."""
        candidate = self.store.get(version_id)
        baseline = self.store.snapshot()
        if baseline.get(candidate.key) == candidate.id:
            raise LineageError(f"{candidate.short_id} is already the head of {candidate.key}")
        trial = dict(baseline)
        trial[candidate.key] = candidate.id
        base_id = LineageStore.snapshot_id(baseline)
        trial_id = LineageStore.snapshot_id(trial)

        base_report = self._evaluate(base_id)
        try:
            self.store.restore(trial, reason=f"gate trial {candidate.short_id}")
            cand_report = self._evaluate(trial_id)
        finally:
            self.store.restore(baseline, reason=f"gate trial end {candidate.short_id}")

        verdict = compare_reports(base_report, cand_report, self.policy)
        if base_report.total == 0 and cand_report.total == 0 and not self.allow_empty_suite:
            verdict = replace(
                verdict,
                decision="reject",
                reasons=("empty regression suite: no evidence the candidate is safe",),
            )
        if verdict.promoted and promote:
            self.store.promote(candidate.id, reason=f"gate promote: {verdict.reasons[0]}")
        record = verdict.to_dict()
        record["applied"] = bool(verdict.promoted and promote)
        self.store.annotate(candidate.id, VERDICT_NOTE_KEY, record)
        return verdict

