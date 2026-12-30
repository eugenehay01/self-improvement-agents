from ratchet import (
    Episode, LineageStore, Message, Reflector, ScriptedLLM, Skill, SkillFormatError, SkillLibrary,
)
from ratchet.reflector import NO_SKILL, parse_reflection, render_episode

import pytest

DOC = """---
name: csv-sum
description: Sum a numeric CSV column.
---
Use the calculator tool on each value, then add."""

REPLY = f"Here is what I learned:\n```markdown\n{DOC}\n```\n"


def make_episode(**kw):
    ep = Episode(task="sum column b of data.csv", final_answer="42", steps=2)
    ep.messages = [Message(role="system", content="sys"), Message(role="user", content="sum column b")]
    for k, v in kw.items():
        setattr(ep, k, v)
    return ep


def test_parse_reflection_variants():
    assert parse_reflection(REPLY).name == "csv-sum"
    assert parse_reflection(DOC).description == "Sum a numeric CSV column."
    assert parse_reflection(f" {NO_SKILL}. ") is None
    with pytest.raises(SkillFormatError):
        parse_reflection("I think you should sum things.")


def test_render_episode_skips_system_and_truncates():
    text = render_episode(make_episode())
    assert "sys" not in text and "Final answer: 42" in text
    long = render_episode(make_episode(task="x" * 500), max_chars=100)
    assert len(long) <= 100 and long.endswith("[truncated]")


def test_reflect_commits_candidate_without_promoting():
    lib = SkillLibrary(LineageStore())
    llm = ScriptedLLM([REPLY])
    ep = make_episode()
    result = Reflector(llm, lib).reflect(ep)
    assert result.proposed and not result.revises
    assert lib.get("csv-sum") is None
    assert [v.id for v in lib.candidates("csv-sum")] == [result.version.id]
    assert result.version.metadata["source_episode"] == ep.id
    assert result.version.author == "reflector"
    prompt = llm.calls[0]
    assert prompt[0].role == "system" and "no active skills yet" in prompt[1].content


def test_reflect_revision_and_identical():
    lib = SkillLibrary(LineageStore())
    lib.add(DOC)
    same = Reflector(ScriptedLLM([REPLY]), lib).reflect(make_episode())
    assert not same.proposed and same.revises and "identical" in same.reason
    revised = DOC.replace("then add.", "then add and round to 2 decimals.")
    llm = ScriptedLLM([revised])
    result = Reflector(llm, lib).reflect(make_episode())
    assert result.proposed and result.revises
    assert lib.get("csv-sum") == Skill.parse(DOC)
    assert "csv-sum" in llm.calls[0][1].content


def test_reflect_skips_failures_and_handles_bad_replies():
    lib = SkillLibrary(LineageStore())
    failed = make_episode(stop_reason="max_steps")
    assert "skipped" in Reflector(ScriptedLLM([]), lib).reflect(failed).reason
    assert Reflector(ScriptedLLM([REPLY]), lib, only_successful=False).reflect(failed).proposed
    assert "nothing reusable" in Reflector(ScriptedLLM([NO_SKILL]), lib).reflect(make_episode()).reason
    assert "unparseable" in Reflector(ScriptedLLM(["no doc"]), lib).reflect(make_episode()).reason
    assert "failed" in Reflector(ScriptedLLM([]), lib).reflect(make_episode()).reason
    bad_name = DOC.replace("csv-sum", "CSV Sum")
    assert "unparseable" in Reflector(ScriptedLLM([bad_name]), lib).reflect(make_episode()).reason
