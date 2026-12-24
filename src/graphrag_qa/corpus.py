"""Load markdown documents and split them into paragraph chunks with stable ids."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

MAX_CHUNK_WORDS = 90


@dataclass
class Chunk:
    id: str  # "<doc_id>#<n>"
    doc_id: str
    title: str
    text: str

    @property
    def hash(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def _split_paragraphs(body: str) -> list[str]:
    paras = [" ".join(p.split()) for p in body.split("\n\n")]
    return [p for p in paras if p]


def chunk_document(doc_id: str, raw: str) -> list[Chunk]:
    lines = raw.strip().splitlines()
    title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else doc_id
    body = "\n".join(lines[1:]) if lines and lines[0].startswith("#") else raw
    chunks: list[Chunk] = []
    buf: list[str] = []
    words = 0
    for para in _split_paragraphs(body):
        n = len(para.split())
        if buf and words + n > MAX_CHUNK_WORDS:
            chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, title, " ".join(buf)))
            buf, words = [], 0
        buf.append(para)
        words += n
    if buf:
        chunks.append(Chunk(f"{doc_id}#{len(chunks) + 1}", doc_id, title, " ".join(buf)))
    return chunks


def load_corpus(corpus_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        chunks.extend(chunk_document(path.stem, path.read_text(encoding="utf-8")))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(c) for c in chunks], indent=1, ensure_ascii=False), encoding="utf-8")


def read_chunks(path: Path) -> list[Chunk]:
    return [Chunk(**c) for c in json.loads(path.read_text(encoding="utf-8"))]
