"""Content-addressed lineage store for agent artifacts.

This is the substrate of the Improvement Ratchet. Every self-modifiable
artifact (a skill, a prompt, a memory entry) is stored as an immutable,
content-addressed :class:`Version` that points at its parent, forming a
lineage graph per artifact. A *ref* (``HEAD``) per artifact names the version
the agent currently uses.

Key properties:

* **Append-only.** Versions are never mutated or deleted. Rollback moves a ref;
  it does not erase history.
* **Candidates are first-class.** ``commit(..., move_head=False)`` records a
  proposed version without activating it, so the improvement gate can evaluate
  it and later ``promote`` or leave it rejected.
* **Auditable.** Every ref move is appended to a reflog with a reason, and
  versions can carry append-only annotations (e.g. gate verdicts).
* **Snapshots.** The set of all heads is a configuration that can be hashed
  (for eval caching) and restored atomically.

Storage is in-memory by default, or persisted under a directory::

    root/
      objects/<id>.json   # one immutable file per version
      refs.json           # {"skill/foo": "<version id>", ...}
      reflog.jsonl        # one JSON record per ref move
      notes.jsonl         # one JSON record per annotation
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class _Unset:
    def __repr__(self) -> str:
        return "<head>"


_HEAD = _Unset()


class LineageError(Exception):
    """Raised for invalid lineage operations (unknown ids, foreign refs, ...)."""


def _canonical(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def artifact_key(kind: str, name: str) -> str:
    for part, label in ((kind, "kind"), (name, "name")):
        if not part or "/" in part or part != part.strip():
            raise LineageError(f"invalid artifact {label}: {part!r}")
    return f"{kind}/{name}"


@dataclass(frozen=True)
class Version:
    """An immutable version of one artifact.

    ``content`` is ``None`` for a tombstone (the artifact was retired).
    The ``id`` is the SHA-256 of the canonical identity fields, so committing
    identical content with the same parent and provenance is idempotent.
    """

    id: str
    kind: str
    name: str
    content: str | None
    parent: str | None
    author: str
    message: str
    created_at: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.kind}/{self.name}"

    @property
    def is_tombstone(self) -> bool:
        return self.content is None

    @property
    def short_id(self) -> str:
        return self.id[:12]

    @staticmethod
    def compute_id(
        kind: str,
        name: str,
        content: str | None,
        parent: str | None,
        author: str,
        message: str,
        metadata: dict[str, Any],
    ) -> str:
        return _sha256(
            _canonical(
                {
                    "kind": kind,
                    "name": name,
                    "content": content,
                    "parent": parent,
                    "author": author,
                    "message": message,
                    "metadata": metadata,
                }
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "name": self.name,
            "content": self.content,
            "parent": self.parent,
            "author": self.author,
            "message": self.message,
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Version":
        version = cls(
            id=data["id"],
            kind=data["kind"],
            name=data["name"],
            content=data["content"],
            parent=data["parent"],
            author=data["author"],
            message=data["message"],
            created_at=data["created_at"],
            metadata=dict(data.get("metadata", {})),
        )
        expected = cls.compute_id(
            version.kind,
            version.name,
            version.content,
            version.parent,
            version.author,
            version.message,
            version.metadata,
        )
        if expected != version.id:
            raise LineageError(f"version {version.id[:12]} failed integrity check")
        return version


@dataclass(frozen=True)
class RefUpdate:
    """One entry in the reflog: a ref moved from ``old`` to ``new``."""

    key: str
    old: str | None
    new: str | None
    reason: str
    at: float

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "old": self.old, "new": self.new, "reason": self.reason, "at": self.at}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RefUpdate":
        return cls(key=data["key"], old=data["old"], new=data["new"], reason=data["reason"], at=data["at"])


@dataclass(frozen=True)
class Note:
    """An append-only annotation on a version (e.g. an eval verdict)."""

    version_id: str
    key: str
    value: Any
    at: float

    def to_dict(self) -> dict[str, Any]:
        return {"version_id": self.version_id, "key": self.key, "value": self.value, "at": self.at}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Note":
        return cls(version_id=data["version_id"], key=data["key"], value=data["value"], at=data["at"])


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class LineageStore:
    """Versioned, append-only storage of agent artifacts with named heads."""

    def __init__(self, root: str | os.PathLike[str] | None = None, *, clock: Any = time.time):
        self.root = Path(root) if root is not None else None
        self._clock = clock
        self._objects: dict[str, Version] = {}
        self._refs: dict[str, str] = {}
        self._reflog: list[RefUpdate] = []
        self._notes: list[Note] = []
        if self.root is not None:
            self._load()

    # ------------------------------------------------------------------ persistence
    def _load(self) -> None:
        assert self.root is not None
        objects = self.root / "objects"
        if objects.is_dir():
            for path in sorted(objects.glob("*.json")):
                version = Version.from_dict(json.loads(path.read_text(encoding="utf-8")))
                self._objects[version.id] = version
        refs = self.root / "refs.json"
        if refs.exists():
            self._refs = dict(json.loads(refs.read_text(encoding="utf-8")))
            for key, vid in self._refs.items():
                if vid not in self._objects:
                    raise LineageError(f"ref {key} points at missing version {vid[:12]}")
        for name, target, cls in (("reflog.jsonl", self._reflog, RefUpdate), ("notes.jsonl", self._notes, Note)):
            path = self.root / name
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        target.append(cls.from_dict(json.loads(line)))  # type: ignore[attr-defined]

    def _persist_object(self, version: Version) -> None:
        if self.root is None:
            return
        path = self.root / "objects" / f"{version.id}.json"
        if not path.exists():
            _atomic_write(path, _canonical(version.to_dict()))

    def _append_jsonl(self, name: str, record: dict[str, Any]) -> None:
        if self.root is None:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / name, "a", encoding="utf-8") as fh:
            fh.write(_canonical(record) + "\n")

    def _persist_refs(self) -> None:
        if self.root is not None:
            _atomic_write(self.root / "refs.json", json.dumps(self._refs, indent=2, sort_keys=True))

    # ------------------------------------------------------------------ lookup
    def get(self, version_id: str) -> Version:
        """Return a version by full id or unique prefix (min 4 chars)."""
        if version_id in self._objects:
            return self._objects[version_id]
        if len(version_id) >= 4:
            matches = [v for vid, v in self._objects.items() if vid.startswith(version_id)]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise LineageError(f"ambiguous version prefix {version_id!r}")
        raise LineageError(f"unknown version {version_id!r}")

    def __contains__(self, version_id: object) -> bool:
        return version_id in self._objects

    def __len__(self) -> int:
        return len(self._objects)

    def head(self, kind: str, name: str) -> Version | None:
        vid = self._refs.get(artifact_key(kind, name))
        return self._objects[vid] if vid else None

    def content(self, kind: str, name: str) -> str | None:
        """Current content of an artifact, or ``None`` if absent or retired."""
        head = self.head(kind, name)
        return head.content if head else None

    def artifacts(self, kind: str | None = None, *, include_retired: bool = False) -> list[Version]:
        """Head versions of all artifacts, optionally filtered by kind, sorted by key."""
        heads = [self._objects[vid] for _, vid in sorted(self._refs.items())]
        return [
            v
            for v in heads
            if (kind is None or v.kind == kind) and (include_retired or not v.is_tombstone)
        ]

    def ancestors(self, version_id: str) -> Iterator[Version]:
        """Yield a version and then each ancestor, newest first."""
        current: Version | None = self.get(version_id)
        while current is not None:
            yield current
            current = self._objects[current.parent] if current.parent else None

    def history(self, kind: str, name: str) -> list[Version]:
        """The lineage of the current head, newest first (empty if no head)."""
        head = self.head(kind, name)
        return list(self.ancestors(head.id)) if head else []

    def versions(self, kind: str, name: str) -> list[Version]:
        """All versions of an artifact including unpromoted candidates, oldest first."""
        key = artifact_key(kind, name)
        return sorted((v for v in self._objects.values() if v.key == key), key=lambda v: (v.created_at, v.id))

    def children(self, version_id: str) -> list[Version]:
        vid = self.get(version_id).id
        return sorted((v for v in self._objects.values() if v.parent == vid), key=lambda v: (v.created_at, v.id))

    def is_ancestor(self, ancestor_id: str, version_id: str) -> bool:
        target = self.get(ancestor_id).id
        return any(v.id == target for v in self.ancestors(version_id))

    # ------------------------------------------------------------------ writes
    def commit(
        self,
        kind: str,
        name: str,
        content: str | None,
        *,
        author: str = "agent",
        message: str = "",
        metadata: dict[str, Any] | None = None,
        parent: str | None | _Unset = _HEAD,
        move_head: bool = True,
    ) -> Version:
        """Record a new version of an artifact.

        ``parent`` defaults to the current head. With ``move_head=False`` the
        version is stored as a *candidate*: it exists in the lineage but the
        agent keeps using the current head until :meth:`promote` is called.
        Re-committing an identical version is idempotent and returns the
        existing one.
        """
        key = artifact_key(kind, name)
        if isinstance(parent, _Unset):
            parent_id = self._refs.get(key)
        elif parent is None:
            parent_id = None
        else:
            parent_version = self.get(parent)
            if parent_version.key != key:
                raise LineageError(f"parent {parent_version.short_id} belongs to {parent_version.key}, not {key}")
            parent_id = parent_version.id
        meta = dict(metadata or {})
        vid = Version.compute_id(kind, name, content, parent_id, author, message, meta)
        version = self._objects.get(vid)
        if version is None:
            version = Version(
                id=vid,
                kind=kind,
                name=name,
                content=content,
                parent=parent_id,
                author=author,
                message=message,
                created_at=float(self._clock()),
                metadata=meta,
            )
            self._objects[vid] = version
            self._persist_object(version)
        if move_head:
            self._move_ref(key, vid, reason=f"commit: {message}" if message else "commit")
        return version

    def retire(self, kind: str, name: str, *, author: str = "agent", message: str = "retire") -> Version:
        """Commit a tombstone so the artifact disappears from :meth:`artifacts`."""
        if self.head(kind, name) is None:
            raise LineageError(f"cannot retire unknown artifact {artifact_key(kind, name)}")
        return self.commit(kind, name, None, author=author, message=message)

    def promote(self, version_id: str, *, reason: str = "promote") -> Version:
        """Point the artifact's head at ``version_id`` (e.g. after the gate passes it)."""
        version = self.get(version_id)
        self._move_ref(version.key, version.id, reason=reason)
        return version

    def rollback(
        self, kind: str, name: str, *, steps: int = 1, to: str | None = None, reason: str | None = None
    ) -> Version:
        """Move the head back along its lineage, by ``steps`` or to ancestor ``to``.

        History is preserved: the abandoned versions remain in the store and
        the move is recorded in the reflog.
        """
        head = self.head(kind, name)
        if head is None:
            raise LineageError(f"cannot roll back unknown artifact {artifact_key(kind, name)}")
        if to is not None:
            target = self.get(to)
            if not self.is_ancestor(target.id, head.id):
                raise LineageError(f"{target.short_id} is not an ancestor of head {head.short_id}")
        else:
            if steps < 1:
                raise LineageError("steps must be >= 1")
            lineage = list(self.ancestors(head.id))
            if steps >= len(lineage):
                raise LineageError(f"cannot roll back {steps} step(s); lineage has {len(lineage)} version(s)")
            target = lineage[steps]
        self._move_ref(head.key, target.id, reason=reason or f"rollback from {head.short_id}")
        return target

    def annotate(self, version_id: str, key: str, value: Any) -> Note:
        """Attach an append-only note (must be JSON-serializable) to a version."""
        version = self.get(version_id)
        _canonical(value)  # validate serializability early
        note = Note(version_id=version.id, key=key, value=value, at=float(self._clock()))
        self._notes.append(note)
        self._append_jsonl("notes.jsonl", note.to_dict())
        return note

    def notes(self, version_id: str, key: str | None = None) -> list[Note]:
        vid = self.get(version_id).id
        return [n for n in self._notes if n.version_id == vid and (key is None or n.key == key)]

    def reflog(self, kind: str | None = None, name: str | None = None) -> list[RefUpdate]:
        if kind is None:
            return list(self._reflog)
        key = artifact_key(kind, name or "")
        return [r for r in self._reflog if r.key == key]

    def _move_ref(self, key: str, new: str | None, *, reason: str) -> None:
        old = self._refs.get(key)
        if old == new:
            return
        if new is None:
            self._refs.pop(key, None)
        else:
            self._refs[key] = new
        update = RefUpdate(key=key, old=old, new=new, reason=reason, at=float(self._clock()))
        self._reflog.append(update)
        self._persist_refs()
        self._append_jsonl("reflog.jsonl", update.to_dict())

    # ------------------------------------------------------------------ snapshots & diffs
    def snapshot(self) -> dict[str, str]:
        """The full configuration: a copy of every artifact head."""
        return dict(self._refs)

    @staticmethod
    def snapshot_id(snapshot: dict[str, str]) -> str:
        """A stable hash of a configuration, used to cache evaluations."""
        return _sha256(_canonical(snapshot))

    def restore(self, snapshot: dict[str, str], *, reason: str = "restore snapshot") -> None:
        """Atomically reset all heads to a previous snapshot."""
        for key, vid in snapshot.items():
            version = self.get(vid)
            if version.key != key:
                raise LineageError(f"snapshot maps {key} to a version of {version.key}")
        for key in sorted(set(self._refs) | set(snapshot)):
            self._move_ref(key, snapshot.get(key), reason=reason)

    def diff(self, a: str, b: str, *, context: int = 3) -> str:
        """Unified diff between the contents of two versions."""
        va, vb = self.get(a), self.get(b)
        lines = difflib.unified_diff(
            (va.content or "").splitlines(keepends=True),
            (vb.content or "").splitlines(keepends=True),
            fromfile=f"{va.key}@{va.short_id}",
            tofile=f"{vb.key}@{vb.short_id}",
            n=context,
        )
        return "".join(lines)
