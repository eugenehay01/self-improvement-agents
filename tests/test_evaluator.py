import json

from ratchet import Agent, Check, Evaluator, RegressionCase, RegressionSuite, ScriptedLLM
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
