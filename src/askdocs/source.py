"""Where documents come from. A Source lists documents with a version and reads their bytes.

Sync (later) compares versions: new id = added, different version = changed, missing id = deleted.
FolderSource uses the SHA-256 of the file as the version. The S3 source will use the ETag.
"""
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class DocRef:
    id: str       # stable name inside the source, e.g. "policies/shipping-policy.md"
    version: str  # changes when the content changes


class Source(Protocol):
    def list(self) -> list[DocRef]: ...
    def read(self, doc_id: str) -> bytes: ...


class FolderSource:
    def __init__(self, root: str | Path, ignore_dirs: tuple[str, ...] = ("_notes",)):
        self.root = Path(root)
        self.ignore_dirs = ignore_dirs

    def list(self) -> list[DocRef]:
        refs = []
        for p in sorted(self.root.rglob("*")):
            rel = p.relative_to(self.root)
            if not p.is_file() or p.name.startswith(".") or rel.parts[0] in self.ignore_dirs:
                continue
            refs.append(DocRef(rel.as_posix(), hashlib.sha256(p.read_bytes()).hexdigest()))
        return refs

    def read(self, doc_id: str) -> bytes:
        return (self.root / doc_id).read_bytes()


class MultiSource:
    """Several sources in one index. Ids get the source's name as a prefix: 'tarang/policies/x.pdf'."""

    def __init__(self, sources: dict[str, Source]):
        self.sources = sources

    def list(self) -> list[DocRef]:
        return [DocRef(f"{n}/{r.id}", r.version) for n, s in self.sources.items() for r in s.list()]

    def read(self, doc_id: str) -> bytes:
        name, rest = doc_id.split("/", 1)
        return self.sources[name].read(rest)
