import json

import pytest

from ratchet import EvaluationReport, GatePolicy, GateVerdict, compare_reports
from ratchet.evaluator import CaseEvaluation
from ratchet.regression import CaseResult
from ratchet.types import Episode


def make_report(outcomes, snapshot_id=None):
    """Build a report from {case_id: True | False | "error"}."""
    cases = []
    for case_id, outcome in outcomes.items():
        passed = outcome is True
        error = outcome == "error"
        episode = Episode(
            task=case_id,
            final_answer="ok" if passed else "bad",
            stop_reason="error" if error else "final_answer",
            error="boom" if error else None,
        )
        result = CaseResult(case_id=case_id, passed=passed, results=())
        cases.append(CaseEvaluation(case_id, case_id, episode, result, 0.0))
    return EvaluationReport(tuple(cases), snapshot_id)


def test_promote_on_improvement_without_regressions():
    base = make_report({"a": True, "b": False, "c": True}, "base")
    cand = make_report({"a": True, "b": True, "c": True}, "cand")
    v = compare_reports(base, cand)
    assert isinstance(v, GateVerdict) and v.promoted and v.decision == "promote"
    assert v.improvements == ("b",) and v.regressions == ()
    assert v.unchanged_pass == 2 and v.unchanged_fail == 0
    assert abs(v.pass_rate_delta - 1 / 3) < 1e-9
    assert v.baseline_snapshot_id == "base" and v.candidate_snapshot_id == "cand"
    assert len(v.reasons) == 1 and "promoted" in v.reasons[0]


def test_neutral_change_depends_on_require_improvement():
    base = make_report({"a": True, "b": False})
    cand = make_report({"a": True, "b": False})
    v = compare_reports(base, cand)
    assert v.promoted and v.unchanged_pass == 1 and v.unchanged_fail == 1
    assert v.pass_rate_delta == 0.0

    v2 = compare_reports(base, cand, GatePolicy(require_improvement=True))
    assert not v2.promoted and v2.decision == "reject"
    assert any("no improvement" in r for r in v2.reasons)

    improved = make_report({"a": True, "b": True})
    assert compare_reports(base, improved, GatePolicy(require_improvement=True)).promoted


def test_reject_on_regression_even_if_pass_rate_improves():
    base = make_report({"a": True, "b": False, "c": False, "d": False})
    cand = make_report({"a": False, "b": True, "c": True, "d": True})
    v = compare_reports(base, cand)
    assert v.pass_rate_delta > 0
    assert not v.promoted and v.regressions == ("a",)
    assert v.improvements == ("b", "c", "d")
    assert any("regressed" in r and "a" in r for r in v.reasons)


def test_allow_regressions_tolerance():
    base = make_report({"a": True, "b": True, "c": True, "d": True})
    cand = make_report({"a": False, "b": False, "c": True, "d": True})
    assert not compare_reports(base, cand, GatePolicy(min_pass_rate_delta=-1.0)).promoted
    v = compare_reports(base, cand, GatePolicy(allow_regressions=2, min_pass_rate_delta=-1.0))
    assert v.promoted and v.regressions == ("a", "b")
    assert not compare_reports(base, cand, GatePolicy(allow_regressions=1, min_pass_rate_delta=-1.0)).promoted


def test_min_pass_rate_delta_threshold():
    base = make_report({"a": True, "b": False, "c": False})
    cand = make_report({"a": True, "b": True, "c": False})  # +1/3
    assert compare_reports(base, cand, GatePolicy(min_pass_rate_delta=1 / 3)).promoted
    v = compare_reports(base, cand, GatePolicy(min_pass_rate_delta=0.5))
    assert not v.promoted and any("minimum delta" in r for r in v.reasons)
    # Neutral change fails a positive threshold.
    assert not compare_reports(base, base, GatePolicy(min_pass_rate_delta=0.1)).promoted


def test_max_error_increase_rejects_and_none_disables():
    base = make_report({"a": True, "b": False})
    cand = make_report({"a": True, "b": "error"})
    v = compare_reports(base, cand)
    assert not v.promoted and v.baseline_errors == 0 and v.candidate_errors == 1
    assert any("error episodes increased" in r for r in v.reasons)
    assert compare_reports(base, cand, GatePolicy(max_error_increase=None)).promoted
    assert compare_reports(base, cand, GatePolicy(max_error_increase=1)).promoted


def test_missing_baseline_case_raises_and_extra_candidate_case_allowed():
    base = make_report({"a": True, "b": True})
    with pytest.raises(ValueError, match="b"):
        compare_reports(base, make_report({"a": True}))
    v = compare_reports(base, make_report({"a": True, "b": True, "c": True}))
    assert v.promoted and v.unchanged_pass == 2 and v.candidate_pass_rate == 1.0


def test_reject_collects_all_failed_reasons():
    base = make_report({"a": True, "b": True})
    cand = make_report({"a": False, "b": "error"})
    v = compare_reports(base, cand, GatePolicy(require_improvement=True))
    assert not v.promoted and len(v.reasons) == 4


def test_verdict_to_dict_from_dict_roundtrip():
    base = make_report({"a": True, "b": False}, "s1")
    cand = make_report({"b": True, "a": False}, "s2")
    v = compare_reports(base, cand)
    d = v.to_dict()
    json.dumps(d)
    assert d["regressions"] == ["a"] and d["improvements"] == ["b"]
    assert GateVerdict.from_dict(d) == v
    assert GateVerdict.from_dict(json.loads(json.dumps(d))) == v


def test_invalid_policy_raises():
    with pytest.raises(ValueError):
        GatePolicy(allow_regressions=-1)
    with pytest.raises(ValueError):
        GateVerdict.from_dict({"decision": "maybe"})
