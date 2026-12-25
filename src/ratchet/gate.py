"""Improvement gate: compare a candidate evaluation against a baseline (M2.3, part 1).

The gate is the ratchet's decision rule. Given a baseline
:class:``~ratchet.evaluator.EvaluationReport`` (normally the current ``HEAD``)
and a candidate report, :func:``compare_reports`` classifies every baseline case
as a regression, an improvement, or unchanged, and applies a
:class:``GatePolicy`` to produce a :class:``GateVerdict`` of ``"promote"`` or
``"reject"``.

The default policy is a strict ratchet: no previously-passing case may fail,
the pass rate may not drop, and the number of error episodes may not grow.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from .evaluator import EvaluationReport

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
