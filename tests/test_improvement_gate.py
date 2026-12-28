import json

import pytest

from ratchet import (
    Check,
    GatePolicy,
    ImprovementGate,
    LineageError,
    LineageStore,
    RegressionCase,
    RegressionSuite,
    VerdictCache,
)
from ratchet.types import Episode


class StoreRunner:
    """Answers from a JSON dict held in the store's prompt/answers head."""

    def __init__(self, store, log):
        self.answers = json.loads(store.content("prompt", "answers") or "{}")
        self.log = log

    def run(self, task):
        self.log.append(task)
        return Episode(task=task, final_answer=self.answers.get(task, "?"), steps=1)


def setup(answers, tmp_path=None):
    store = LineageStore(tmp_path)
    head = store.commit("prompt", "answers", json.dumps(answers), message="v1")
    suite = RegressionSuite()
    suite.add(RegressionCase("a", (Check("exact", "1"),)))
    suite.add(RegressionCase("b", (Check("exact", "2"),)))
    log = []
    return store, head, suite, log, (lambda s: StoreRunner(s, log))


def candidate(store, answers):
    return store.commit("prompt", "answers", json.dumps(answers), message="cand", move_head=False)


def test_improving_candidate_is_promoted_and_noted():
    store, head, suite, _, factory = setup({"a": "1", "b": "x"})
    cand = candidate(store, {"a": "1", "b": "2"})
    verdict = ImprovementGate(store, suite, factory).review(cand.id)
    assert verdict.promoted and len(verdict.improvements) == 1
    assert store.head("prompt", "answers").id == cand.id
    (note,) = store.notes(cand.id, "gate_verdict")
    assert note.value["decision"] == "promote" and note.value["applied"] is True


def test_regressing_candidate_is_rejected_and_head_kept():
    store, head, suite, _, factory = setup({"a": "1", "b": "x"})
    cand = candidate(store, {"a": "nope", "b": "2"})
    verdict = ImprovementGate(store, suite, factory).review(cand.id)
    assert not verdict.promoted and len(verdict.regressions) == 1
    assert store.head("prompt", "answers").id == head.id
    assert store.notes(cand.id, "gate_verdict")[0].value["decision"] == "reject"
    reasons = [r.reason for r in store.reflog("prompt", "answers")]
    assert any("gate trial" in r for r in reasons)


def test_dry_run_does_not_promote():
    store, head, suite, _, factory = setup({"a": "1", "b": "x"})
    cand = candidate(store, {"a": "1", "b": "2"})
    verdict = ImprovementGate(store, suite, factory).review(cand.id, promote=False)
    assert verdict.promoted
    assert store.head("prompt", "answers").id == head.id
    assert store.notes(cand.id, "gate_verdict")[0].value["applied"] is False


def test_heads_restored_when_runner_factory_raises():
    store, head, suite, _, factory = setup({"a": "1", "b": "2"})
    cand = candidate(store, {"a": "1", "b": "2", "c": "3"})
    calls = []

    def flaky(s):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return factory(s)

    with pytest.raises(RuntimeError):
        ImprovementGate(store, suite, flaky).review(cand.id)
    assert store.head("prompt", "answers").id == head.id
    assert store.notes(cand.id) == []


def test_empty_suite_rejected_unless_allowed():
    store, head, _, _, factory = setup({})
    cand = candidate(store, {"a": "1"})
    v = ImprovementGate(store, RegressionSuite(), factory).review(cand.id)
    assert not v.promoted and "empty regression suite" in v.reasons[0]
    v2 = ImprovementGate(store, RegressionSuite(), factory, allow_empty_suite=True).review(cand.id)
    assert v2.promoted and store.head("prompt", "answers").id == cand.id


def test_reviewing_current_head_raises():
    store, head, suite, _, factory = setup({"a": "1"})
    with pytest.raises(LineageError):
        ImprovementGate(store, suite, factory).review(head.id)


def test_policy_and_cache_are_used():
    store, head, suite, log, factory = setup({"a": "1", "b": "2"})
    cand = candidate(store, {"a": "1", "b": "2", "z": "0"})
    cache = VerdictCache()
    gate = ImprovementGate(store, suite, factory, policy=GatePolicy(require_improvement=True), cache=cache)
    v = gate.review(cand.id)
    assert not v.promoted and any("no improvement" in r for r in v.reasons)
    assert v.baseline_snapshot_id != v.candidate_snapshot_id
    runs = len(log)
    gate.review(cand.id)
    assert len(log) == runs  # both evaluations served from the verdict cache

