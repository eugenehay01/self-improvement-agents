import pytest

from ratchet import LineageStore, Skill, SkillFormatError, SkillLibrary

DOC = """---
name: pdf-extract
description: "Extract text: tables and prose from PDFs."
license: MIT
metadata:
  version: "1.0"
  author: ratchet
---
# Instructions

Use pdftotext first.
"""


def test_parse_frontmatter_and_body():
    skill = Skill.parse(DOC)
    assert skill.name == "pdf-extract"
    assert skill.description == "Extract text: tables and prose from PDFs."
    assert skill.extra == {"license": "MIT", "metadata": {"version": "1.0", "author": "ratchet"}}
    assert skill.body == "# Instructions\n\nUse pdftotext first."


def test_round_trip_is_stable():
    skill = Skill.parse(DOC)
    text = skill.to_markdown()
    assert Skill.parse(text) == skill
    assert Skill.parse(text).to_markdown() == text


@pytest.mark.parametrize("value", ["a: b", "#hash", "'single'", 'say "hi"', "", "  padded"])
def test_quoting_round_trips_awkward_values(value):
    skill = Skill(name="x", description="d", extra={"note": value})
    assert Skill.parse(skill.to_markdown()).extra["note"] == value


@pytest.mark.parametrize(
    "text, match",
    [
        ("no frontmatter", "must start"),
        ("---\nname: a\ndescription: b\n", "unterminated"),
        ("---\nname: a\n---\nbody", "description"),
        ("---\nname: Bad_Name\ndescription: b\n---\n", "invalid skill name"),
        ("---\nname: a\nname: b\ndescription: c\n---\n", "duplicate"),
        ("---\nname: a\ndescription: b\n- item\n---\n", "expected 'key: value'"),
        ("---\nname: a\ndescription: b\n  orphan: x\n---\n", "unsupported"),
        ("---\nname: a\ndescription: ''\n---\n", "description"),
    ],
)
def test_invalid_documents_raise(text, match):
    with pytest.raises(SkillFormatError, match=match):
        Skill.parse(text)


def test_library_add_get_list_and_history(tmp_path):
    lib = SkillLibrary(LineageStore(tmp_path))
    v1 = lib.add(DOC, message="learn pdf")
    lib.add(Skill(name="alpha", description="first"))
    assert [s.name for s in lib.list()] == ["alpha", "pdf-extract"]
    assert lib.get("pdf-extract") == Skill.parse(DOC)
    assert lib.get("missing") is None
    assert lib.get_version(v1.id).name == "pdf-extract"
    # persistence: a fresh library over the same directory sees the same skills
    assert [s.name for s in SkillLibrary(LineageStore(tmp_path)).list()] == ["alpha", "pdf-extract"]


def test_candidates_are_not_active_until_promoted():
    lib = SkillLibrary()
    base = lib.add(Skill(name="greet", description="say hello", body="Say hi."))
    cand = lib.add(Skill(name="greet", description="say hello", body="Say hi warmly."), candidate=True)
    assert cand.parent == base.id
    assert lib.get("greet").body == "Say hi."
    assert [v.id for v in lib.candidates("greet")] == [cand.id]
    lib.store.promote(cand.id, reason="gate passed")
    assert lib.get("greet").body == "Say hi warmly."
    assert lib.candidates("greet") == []


def test_new_skill_candidate_is_invisible_and_remove_retires():
    lib = SkillLibrary()
    cand = lib.add(Skill(name="new-one", description="d"), candidate=True)
    assert lib.get("new-one") is None and lib.list() == []
    lib.store.promote(cand.id)
    assert [s.name for s in lib.list()] == ["new-one"]
    lib.remove("new-one")
    assert lib.get("new-one") is None and lib.list() == []
    with pytest.raises(SkillFormatError):
        lib.get_version(lib.store.head("skill", "new-one").id)


def test_candidates_hide_versions_whose_latest_verdict_rejects():
    lib = SkillLibrary()
    lib.add(Skill(name="greet", description="d", body="Hi."))
    cand = lib.add(Skill(name="greet", description="d", body="Yo."), candidate=True)
    lib.store.annotate(cand.id, "gate_verdict", {"decision": "reject"})
    assert lib.candidates("greet") == [] and lib.is_rejected(cand.id)
    lib.store.annotate(cand.id, "gate_verdict", {"decision": "promote", "applied": False})
    assert [v.id for v in lib.candidates("greet")] == [cand.id]
