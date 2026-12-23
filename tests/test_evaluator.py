import json

from ratchet import Agent, Check, Evaluator, RegressionCase, RegressionSuite, ScriptedLLM, VerdictCache
from ratchet.evaluator import CaseEvaluation, EvaluationReport
from ratchet.types import Episode


class TaskRunner:
    """Fake runner: answers from a dict keyed by task, or raises/returns a bad value."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def run(self, task):
        self.calls.append(task)
        value = self.answers[task]
        if isinstance(value, Exception):
            raise value
        if not isinstance(value, str):
            return value
        return Episode(task=task, final_answer=value, steps=2)


def make_suite():
    suite = RegressionSuite()
    suite.add(RegressionCase("capital of France?", (Check("contains", "paris"),), tags=("geo",)))
    suite.add(RegressionCase("2+2?", (Check("exact", "4"),), tags=("math",)))
    suite.add(RegressionCase("3*3?", (Check("exact", "9"),), tags=("math",)))
    return suite


def test_report_aggregates_pass_rate_and_steps():
    suite = make_suite()
    runner = TaskRunner({"capital of France?": "Paris", "2+2?": "4", "3*3?": "10"})
    report = Evaluator(runner).evaluate(suite, snapshot_id="snap1")
    assert isinstance(report, EvaluationReport)
    assert report.total == 3 and report.passed == 2 and report.failed == 1
    assert abs(report.pass_rate - 2 / 3) < 1e-9
    assert report.total_steps == 6 and report.errors == 0
    assert report.snapshot_id == "snap1"
    assert runner.calls == [c.task for c in suite]
    failing = [c for c in suite if c.task == "3*3?"][0]
    assert report.failing_ids() == {failing.id}
    assert failing.id not in report.passing_ids()
    ce = report.get(failing.id)
    assert isinstance(ce, CaseEvaluation) and not ce.passed and ce.answer == "10"
    assert ce.result.failures


def test_real_agent_with_scripted_llm():
    suite = RegressionSuite()
    suite.add(RegressionCase("say hi", (Check("contains", "hi"),)))
    agent = Agent(ScriptedLLM(["hi there"]))
    report = Evaluator(agent).evaluate(suite)
    assert report.passed == 1 and report.cases[0].episode.stop_reason == "final_answer"


def test_runner_exception_fails_case_without_aborting():
    suite = make_suite()
    runner = TaskRunner({"capital of France?": "Paris", "2+2?": RuntimeError("boom"), "3*3?": "9"})
    report = Evaluator(runner).evaluate(suite)
    assert report.passed == 2 and report.errors == 1
    bad = report.get([c for c in suite if c.task == "2+2?"][0].id)
    assert not bad.passed and bad.episode.stop_reason == "error"
    assert "RuntimeError: boom" in bad.episode.error


def test_runner_returning_non_episode_fails_case():
    suite = RegressionSuite()
    suite.add(RegressionCase("t", (Check("contains", "x"),)))
    report = Evaluator(TaskRunner({"t": 42})).evaluate(suite)
    assert report.failed == 1 and "returned int" in report.cases[0].episode.error


def test_tag_filter_and_iterable_of_cases():
    suite = make_suite()
    answers = {"capital of France?": "Paris", "2+2?": "4", "3*3?": "9"}
    assert Evaluator(TaskRunner(answers)).evaluate(suite, tag="math").total == 2
    assert Evaluator(TaskRunner(answers)).evaluate(list(suite), tag="geo").total == 1


def test_empty_suite_has_zero_pass_rate():
    report = Evaluator(TaskRunner({})).evaluate(RegressionSuite())
    assert report.total == 0 and report.pass_rate == 0.0 and report.failing_ids() == set()


def test_judge_and_predicates_are_forwarded():
    suite = RegressionSuite()
    suite.add(RegressionCase("explain", (Check("judge", "mentions gravity"),)))
    suite.add(RegressionCase("num", (Check("predicate", "is_int"),)))
    answers = {"explain": "things fall due to gravity", "num": "17"}
    no_judge = Evaluator(TaskRunner(answers), predicates={"is_int": lambda s: s.isdigit()}).evaluate(suite)
    assert no_judge.passed == 1
    judge = ScriptedLLM(['{"passed": true, "reason": "ok"}'])
    with_judge = Evaluator(TaskRunner(answers), predicates={"is_int": lambda s: s.isdigit()}, judge_llm=judge).evaluate(suite)
    assert with_judge.passed == 2


def test_report_to_dict_is_json_serialisable():
    suite = make_suite()
    runner = TaskRunner({"capital of France?": "Paris", "2+2?": "5", "3*3?": "9"})
    d = Evaluator(runner).evaluate(suite, snapshot_id="s").to_dict()
    json.dumps(d)
    assert d["total"] == 3 and d["passed"] == 2 and d["snapshot_id"] == "s"
    assert len(d["cases"]) == 3 and {"case_id", "passed", "steps", "checks"} <= set(d["cases"][0])


def test_verdict_cache_reuses_hits_per_snapshot_and_misses_on_new_snapshot():
    suite = make_suite()
    answers = {"capital of France?": "Paris", "2+2?": "4", "3*3?": "9"}
    cache = VerdictCache()

    r1 = TaskRunner(answers)
    rep1 = Evaluator(r1, cache=cache).evaluate(suite, snapshot_id="snapA")
    assert rep1.passed == 3 and rep1.cached_hits == 0 and len(r1.calls) == 3
    assert len(cache) == 3

    # Same snapshot: all 3 served from cache, runner not called.
    r2 = TaskRunner(answers)
    rep2 = Evaluator(r2, cache=cache).evaluate(suite, snapshot_id="snapA")
    assert rep2.passed == 3 and rep2.cached_hits == 3 and r2.calls == []
    assert all(c.cached for c in rep2.cases)

    # New snapshot: cache misses and replays all cases.
    r3 = TaskRunner(answers)
    rep3 = Evaluator(r3, cache=cache).evaluate(suite, snapshot_id="snapB")
    assert rep3.passed == 3 and rep3.cached_hits == 0 and len(r3.calls) == 3
    assert len(cache) == 6


def test_cache_bypass_and_unlabelled_snapshot():
    suite = make_suite()
    answers = {"capital of France?": "Paris", "2+2?": "4", "3*3?": "9"}
    cache = VerdictCache()

    # snapshot_id=None never populates or reads the cache.
    r1 = TaskRunner(answers)
    Evaluator(r1, cache=cache).evaluate(suite)
    assert len(cache) == 0 and len(r1.calls) == 3

    # Populate, then bypass with use_cache=False.
    Evaluator(TaskRunner(answers), cache=cache).evaluate(suite, snapshot_id="snapA")
    r2 = TaskRunner(answers)
    rep = Evaluator(r2, cache=cache).evaluate(suite, snapshot_id="snapA", use_cache=False)
    assert rep.cached_hits == 0 and len(r2.calls) == 3


def test_error_episodes_not_cached_by_default():
    suite = RegressionSuite()
    suite.add(RegressionCase("flaky", (Check("exact", "ok"),)))
    cache = VerdictCache()

    rep1 = Evaluator(TaskRunner({"flaky": RuntimeError("timeout")}), cache=cache).evaluate(suite, snapshot_id="s1")
    assert rep1.errors == 1 and len(cache) == 0

    # Retrying after transient error succeeds and caches.
    rep2 = Evaluator(TaskRunner({"flaky": "ok"}), cache=cache).evaluate(suite, snapshot_id="s1")
    assert rep2.passed == 1 and rep2.cached_hits == 0 and len(cache) == 1

    # Opt-in cache_errors=True caches errors.
    rep3 = Evaluator(TaskRunner({"flaky": RuntimeError("boom")}), cache=cache, cache_errors=True).evaluate(
        suite, snapshot_id="s2"
    )
    assert rep3.errors == 1 and len(cache) == 2


def test_verdict_cache_persistence_and_clear(tmp_path):
    suite = make_suite()
    answers = {"capital of France?": "Paris", "2+2?": "4", "3*3?": "10"}
    cache_file = tmp_path / "cache" / "verdicts.json"

    cache1 = VerdictCache(cache_file)
    Evaluator(TaskRunner(answers), cache=cache1).evaluate(suite, snapshot_id="s1")
    Evaluator(TaskRunner(answers), cache=cache1).evaluate(suite, snapshot_id="s2")
    assert cache_file.exists()

    # Reload into a fresh VerdictCache instance.
    cache2 = VerdictCache(cache_file)
    assert len(cache2) == 6
    runner = TaskRunner({})
    rep = Evaluator(runner, cache=cache2).evaluate(suite, snapshot_id="s1")
    assert rep.cached_hits == 3 and rep.passed == 2 and rep.failed == 1 and runner.calls == []

    assert cache2.clear("s1") == 3
    assert len(VerdictCache(cache_file)) == 3
    assert cache2.clear() == 3
    assert len(VerdictCache(cache_file)) == 0


def test_report_save_and_load_roundtrip(tmp_path):
    suite = make_suite()
    answers = {"capital of France?": "Paris", "2+2?": "5", "3*3?": "9"}
    cache = VerdictCache()
    Evaluator(TaskRunner(answers), cache=cache).evaluate(suite, snapshot_id="snap-rt")
    report = Evaluator(TaskRunner({}), cache=cache).evaluate(suite, snapshot_id="snap-rt")

    out = report.save(tmp_path / "reports" / "snap-rt.json")
    loaded = EvaluationReport.load(out)
    assert loaded.snapshot_id == "snap-rt"
    assert loaded.total == report.total and loaded.passed == report.passed
    assert loaded.pass_rate == report.pass_rate and loaded.total_steps == report.total_steps
    assert loaded.cached_hits == 3
    assert loaded.passing_ids() == report.passing_ids()
    assert loaded.failing_ids() == report.failing_ids()
    assert loaded.to_dict() == report.to_dict()
