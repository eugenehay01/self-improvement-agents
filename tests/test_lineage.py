import itertools
import json

import pytest

from ratchet import LineageError, LineageStore


def make_clock():
    counter = itertools.count(1000)
    return lambda: float(next(counter))


@pytest.fixture
def store():
    return LineageStore(clock=make_clock())


def test_commit_creates_head_and_lineage(store):
    v1 = store.commit("skill", "search", "v1 body", message="create")
    v2 = store.commit("skill", "search", "v2 body", message="refine")
    assert store.head("skill", "search") == v2
    assert store.content("skill", "search") == "v2 body"
    assert v2.parent == v1.id and v1.parent is None
    assert [v.id for v in store.history("skill", "search")] == [v2.id, v1.id]
    assert len(v1.id) == 64 and v1.short_id == v1.id[:12]


def test_identical_commit_is_idempotent(store):
    a = store.commit("prompt", "system", "hello", parent=None, message="m")
    b = store.commit("prompt", "system", "hello", parent=None, message="m")
    assert a == b
    assert len(store) == 1
    assert len(store.reflog("prompt", "system")) == 1


def test_candidate_does_not_move_head_until_promoted(store):
    base = store.commit("skill", "s", "stable")
    cand = store.commit("skill", "s", "experimental", move_head=False, message="proposal")
    assert store.head("skill", "s") == base
    assert cand.parent == base.id
    assert [v.id for v in store.versions("skill", "s")] == [base.id, cand.id]
    store.promote(cand.id, reason="gate passed")
    assert store.head("skill", "s") == cand
    assert store.reflog("skill", "s")[-1].reason == "gate passed"


def test_rollback_by_steps_and_to_ancestor_preserves_history(store):
    v1 = store.commit("skill", "s", "1")
    v2 = store.commit("skill", "s", "2")
    v3 = store.commit("skill", "s", "3")
    assert store.rollback("skill", "s") == v2
    assert store.head("skill", "s") == v2
    store.promote(v3.id)
    assert store.rollback("skill", "s", to=v1.id[:8]) == v1
    assert v3.id in store and len(store) == 3  # nothing deleted
    reasons = [r.reason for r in store.reflog("skill", "s")]
    assert reasons[-1].startswith("rollback from")


def test_rollback_errors(store):
    with pytest.raises(LineageError):
        store.rollback("skill", "missing")
    v1 = store.commit("skill", "s", "1")
    with pytest.raises(LineageError):
        store.rollback("skill", "s")  # no parent
    side = store.commit("skill", "s", "side", parent=None, move_head=False, message="unrelated root")
    store.commit("skill", "s", "2")
    with pytest.raises(LineageError):
        store.rollback("skill", "s", to=side.id)
    with pytest.raises(LineageError):
        store.rollback("skill", "s", steps=0)
    assert store.rollback("skill", "s", to=v1.id) == v1


def test_parent_must_belong_to_same_artifact(store):
    other = store.commit("skill", "a", "x")
    with pytest.raises(LineageError):
        store.commit("skill", "b", "y", parent=other.id)


def test_retire_creates_tombstone(store):
    store.commit("memory", "fact1", "sky is blue")
    store.commit("memory", "fact2", "grass is green")
    tomb = store.retire("memory", "fact1")
    assert tomb.is_tombstone
    assert store.content("memory", "fact1") is None
    assert [v.name for v in store.artifacts("memory")] == ["fact2"]
    assert len(store.artifacts("memory", include_retired=True)) == 2
    store.rollback("memory", "fact1")
    assert store.content("memory", "fact1") == "sky is blue"
    with pytest.raises(LineageError):
        store.retire("memory", "nope")


def test_artifacts_filter_by_kind(store):
    store.commit("skill", "a", "1")
    store.commit("prompt", "system", "p")
    store.commit("skill", "b", "2")
    assert [v.key for v in store.artifacts()] == ["prompt/system", "skill/a", "skill/b"]
    assert [v.name for v in store.artifacts("skill")] == ["a", "b"]


def test_get_by_prefix_and_errors(store):
    v = store.commit("skill", "s", "x")
    assert store.get(v.id[:6]) == v
    with pytest.raises(LineageError):
        store.get("zzzz")
    with pytest.raises(LineageError):
        store.get(v.id[:3])  # too short


def test_invalid_names_rejected(store):
    for kind, name in [("", "x"), ("skill", ""), ("skill", "a/b"), ("skill", " pad")]:
        with pytest.raises(LineageError):
            store.commit(kind, name, "c")


def test_children_and_ancestry(store):
    root = store.commit("skill", "s", "root")
    a = store.commit("skill", "s", "a", move_head=False)
    b = store.commit("skill", "s", "b", move_head=False)
    assert {c.id for c in store.children(root.id)} == {a.id, b.id}
    assert store.is_ancestor(root.id, a.id)
    assert not store.is_ancestor(a.id, b.id)


def test_snapshot_restore_and_stable_id(store):
    store.commit("skill", "a", "a1")
    store.commit("prompt", "system", "p1")
    snap = store.snapshot()
    sid = LineageStore.snapshot_id(snap)
    store.commit("skill", "a", "a2")
    store.commit("skill", "new", "n1")
    assert LineageStore.snapshot_id(store.snapshot()) != sid
    store.restore(snap)
    assert store.content("skill", "a") == "a1"
    assert store.head("skill", "new") is None
    assert LineageStore.snapshot_id(store.snapshot()) == sid


def test_restore_rejects_mismatched_snapshot(store):
    v = store.commit("skill", "a", "a1")
    with pytest.raises(LineageError):
        store.restore({"skill/b": v.id})


def test_diff_between_versions(store):
    v1 = store.commit("skill", "s", "line one\nline two\n")
    v2 = store.commit("skill", "s", "line one\nline 2\n")
    d = store.diff(v1.id, v2.id)
    assert "-line two" in d and "+line 2" in d
    assert f"skill/s@{v1.short_id}" in d


def test_annotations_are_append_only(store):
    v = store.commit("skill", "s", "x")
    store.annotate(v.id, "gate", {"verdict": "rejected", "regressions": 2})
    store.annotate(v.id, "gate", {"verdict": "promoted", "regressions": 0})
    store.annotate(v.id, "note", "manual review ok")
    assert [n.value["verdict"] for n in store.notes(v.id, "gate")] == ["rejected", "promoted"]
    assert len(store.notes(v.id)) == 3
    with pytest.raises(TypeError):
        store.annotate(v.id, "bad", object())


def test_persistence_round_trip(tmp_path):
    root = tmp_path / "lineage"
    s1 = LineageStore(root, clock=make_clock())
    v1 = s1.commit("skill", "s", "one", message="create")
    v2 = s1.commit("skill", "s", "two", message="refine")
    cand = s1.commit("skill", "s", "three", move_head=False)
    s1.annotate(cand.id, "gate", {"verdict": "rejected"})
    s1.rollback("skill", "s")

    s2 = LineageStore(root)
    assert s2.head("skill", "s") == v1
    assert len(s2) == 3
    assert s2.get(v2.id) == v2
    assert s2.notes(cand.id, "gate")[0].value == {"verdict": "rejected"}
    assert [r.reason for r in s2.reflog()] == [r.reason for r in s1.reflog()]
    assert json.loads((root / "refs.json").read_text()) == {"skill/s": v1.id}


def test_tampered_object_fails_integrity_check(tmp_path):
    root = tmp_path / "lineage"
    v = LineageStore(root).commit("skill", "s", "honest")
    path = root / "objects" / f"{v.id}.json"
    data = json.loads(path.read_text())
    data["content"] = "tampered"
    path.write_text(json.dumps(data))
    with pytest.raises(LineageError, match="integrity"):
        LineageStore(root)
