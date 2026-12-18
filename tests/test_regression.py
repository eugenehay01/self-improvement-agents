import pytest

from ratchet import Agent, Check, RegressionCase, RegressionSuite, ScriptedLLM, case_from_episode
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


def test_judge_check_validation_and_id_determinism():
    with pytest.raises(ValueError, match="rubric"):
        Check("judge", "   ")
    c1 = RegressionCase("Summarize X", (Check("judge", "Mentions key point"),))
    c2 = RegressionCase("Summarize X", (Check("judge", "Mentions key point"),), source_episode_id="ep2")
    assert c1.id == c2.id
    assert RegressionCase.from_dict(c1.to_dict()) == c1


def test_judge_check_pass_fail_and_prompt_contents():
    llm = ScriptedLLM(
        [
            '{"passed": true, "reason": "accurately explains recursion"}',
            '{"passed": false, "reason": "missing base case"}',
        ]
    )
    case = RegressionCase("Explain recursion", (Check("judge", "Must mention base case"),))
    ok = case.evaluate("A function calling itself until a base case.", judge_llm=llm)
    assert ok.passed and ok.results[0].detail == "accurately explains recursion"
    user_prompt = llm.calls[0][1].content
    assert "Explain recursion" in user_prompt
    assert "Must mention base case" in user_prompt
    assert "A function calling itself" in user_prompt

    bad = case.evaluate("A function calling itself forever.", judge_llm=llm)
    assert not bad.passed and bad.failures == ["missing base case"]


def test_judge_check_parsing_variants():
    fenced = ScriptedLLM(['```json\n{"passed": true, "reason": "good"}\n```'])
    assert Check("judge", "be good").run("hi", judge_llm=fenced).passed

    verdict_json = ScriptedLLM(['Result: {"verdict": "FAIL", "reason": "too short"}'])
    res = Check("judge", "be thorough").run("hi", judge_llm=verdict_json)
    assert not res.passed and res.detail == "too short"

    plain_pass = ScriptedLLM(["PASS: clear and accurate"])
    r_pass = Check("judge", "accurate").run("42", judge_llm=plain_pass)
    assert r_pass.passed and r_pass.detail == "clear and accurate"

    plain_fail = ScriptedLLM(["Verdict: FAIL - wrong unit"])
    r_fail = Check("judge", "meters").run("5 feet", judge_llm=plain_fail)
    assert not r_fail.passed and r_fail.detail == "wrong unit"


def test_judge_check_missing_llm_errors_and_unparseable():
    check = Check("judge", "be helpful")
    missing = check.run("hello")
    assert not missing.passed and "judge_llm" in missing.detail

    def boom(_msgs, _tools):
        raise RuntimeError("network down")

    err = check.run("hello", judge_llm=ScriptedLLM([boom]))
    assert not err.passed and "RuntimeError" in err.detail and "network down" in err.detail

    garbled = check.run("hello", judge_llm=ScriptedLLM(["maybe, hard to say"]))
    assert not garbled.passed and "unparseable" in garbled.detail

    empty = check.run("hello", judge_llm=ScriptedLLM(["   "]))
    assert not empty.passed and "unparseable" in empty.detail

    unused = ScriptedLLM(['{"passed": true, "reason": "ok"}'])
    none_res = check.run(None, judge_llm=unused)
    assert not none_res.passed and not unused.calls


def test_suite_in_memory_crud_dedupe_and_harvest():
    suite = RegressionSuite()
    c1 = RegressionCase("2+2?", (Check("exact", "4"),), tags=("math",))
    c1_dup = RegressionCase("2+2?", (Check("exact", "4"),), source_episode_id="other")
    c2 = RegressionCase("Capital of France?", (Check("contains", "Paris"),), tags=("geo",))

    assert suite.add(c1) is True
    assert suite.add(c1_dup) is False
    assert suite.add(c2) is True
    assert len(suite) == 2
    assert c1.id in suite and c1 in suite
    assert suite.get(c1.id) == c1
    assert list(suite) == [c1, c2]
    assert suite.cases(tag="math") == [c1]
    assert suite.cases(tag="none") == []

    ep_ok = Episode(task="3+3?", final_answer="6", stop_reason="final_answer")
    ep_bad = Episode(task="fail", final_answer="x", error="boom")
    harvested = suite.add_from_episode(ep_ok, tags=("math",))
    assert harvested is not None and harvested.id in suite and len(suite) == 3
    assert suite.add_from_episode(ep_bad) is None

    assert suite.remove(c1.id) is True
    assert suite.remove(c1.id) is False
    assert suite.get(c1.id) is None and len(suite) == 2


def test_suite_persistence_reload_and_dedupe(tmp_path):
    path = tmp_path / "nested" / "suite.jsonl"
    suite = RegressionSuite(path)
    c1 = RegressionCase("task 1", (Check("exact", "ok"),), tags=("a",))
    c2 = RegressionCase("task 2", (Check("judge", "clear answer"),), tags=("b",))
    suite.add(c1)
    suite.add(c2)
    assert path.exists()

    reloaded = RegressionSuite(path)
    assert len(reloaded) == 2
    assert reloaded.get(c1.id) == c1
    assert reloaded.get(c2.id) == c2

    # Remove persists to disk
    assert reloaded.remove(c1.id) is True
    after_remove = RegressionSuite(path)
    assert len(after_remove) == 1 and after_remove.get(c1.id) is None

    # Duplicate JSONL lines on disk are deduplicated on load
    raw = path.read_text(encoding="utf-8")
    path.write_text(raw + "\n" + raw, encoding="utf-8")
    deduped = RegressionSuite(path)
    assert len(deduped) == 1 and deduped.get(c2.id) == c2


def test_suite_explicit_save_load_and_missing_path(tmp_path):
    mem = RegressionSuite()
    with pytest.raises(ValueError, match="no path"):
        mem.save()
    with pytest.raises(ValueError, match="no path"):
        mem.load()

    case = RegressionCase("t", (Check("contains", "x"),))
    mem.add(case)
    out = tmp_path / "manual.jsonl"
    mem.save(out)

    other = RegressionSuite()
    other.load(out)
    assert list(other) == [case]
