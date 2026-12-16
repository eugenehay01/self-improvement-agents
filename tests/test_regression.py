import pytest

from ratchet import Agent, Check, RegressionCase, ScriptedLLM, case_from_episode
from ratchet.types import Episode


def test_exact_normalises_whitespace_and_case():
    c = Check("exact", "Paris  is the capital")
    assert c.run(" paris is\nthe CAPITAL ").passed
    assert not Check("exact", "Paris", case_sensitive=True).run("paris").passed


def test_contains_and_regex():
    assert Check("contains", "42").run("The answer is 42.").passed
    assert not Check("contains", "43").run("The answer is 42.").passed
    assert Check("regex", r"\b\d{2}\b").run("got 42").passed
    res = Check("regex", r"^\d+$").run("x42")
    assert not res.passed and "no match" in res.detail


def test_invalid_kind_and_regex_rejected():
    with pytest.raises(ValueError):
        Check("fuzzy", "x")  # type: ignore[arg-type]
    with pytest.raises(Exception):
        Check("regex", "(")


def test_predicate_lookup_and_errors():
    preds = {"is_int": lambda s: s.strip().isdigit(), "boom": lambda s: 1 / 0}
    assert Check("predicate", "is_int").run("17", preds).passed
    assert not Check("predicate", "is_int").run("x", preds).passed
    assert "unknown predicate" in Check("predicate", "nope").run("17", preds).detail
    assert "ZeroDivisionError" in Check("predicate", "boom").run("17", preds).detail


def test_none_answer_fails():
    assert not Check("contains", "a").run(None).passed


def test_case_evaluate_reports_all_failures():
    case = RegressionCase("t", (Check("contains", "a"), Check("contains", "b"), Check("contains", "c")))
    r = case.evaluate("only c here")
    assert not r.passed and len(r.failures) == 2 and r.case_id == case.id


def test_case_id_is_stable_and_ignores_provenance():
    a = RegressionCase("t", (Check("exact", "x"),), source_episode_id="e1", tags=("a",))
    b = RegressionCase("t", [Check("exact", "x")], source_episode_id="e2")  # type: ignore[arg-type]
    assert a.id == b.id and len(a.id) == 64
    assert a.id != RegressionCase("t", (Check("exact", "y"),)).id


def test_case_roundtrip_and_tamper_detection():
    case = RegressionCase("t", (Check("regex", "x+"), Check("exact", "X", True)), "e1", ("math",))
    d = case.to_dict()
    assert RegressionCase.from_dict(d) == case
    d["task"] = "changed"
    with pytest.raises(ValueError, match="id mismatch"):
        RegressionCase.from_dict(d)


def test_case_validation():
    with pytest.raises(ValueError):
        RegressionCase("  ", (Check("exact", "x"),))
    with pytest.raises(ValueError):
        RegressionCase("t", ())


def test_harvest_from_real_agent_episode():
    ep = Agent(llm=ScriptedLLM(["Four"])).run("What is 2+2?")
    case = case_from_episode(ep)
    assert case is not None and case.source_episode_id == ep.id and case.task == "What is 2+2?"
    assert case.evaluate("four").passed and not case.evaluate("five").passed


def test_harvest_custom_checks_and_skips_failures():
    ep = Episode(task="t", final_answer="The answer is 4", stop_reason="final_answer")
    case = case_from_episode(ep, [Check("contains", "4")], tags=("math",))
    assert case is not None and case.tags == ("math",) and case.checks == (Check("contains", "4"),)
    assert case_from_episode(Episode(task="t", stop_reason="max_steps", final_answer="x")) is None
    assert case_from_episode(Episode(task="t", final_answer="x", error="boom")) is None
    assert case_from_episode(Episode(task="t", final_answer="   ")) is None
