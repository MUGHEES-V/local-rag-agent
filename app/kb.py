"""The knowledge base: read a file, cut it into chunks, embed them, store them
in ChromaDB, and search them with a similarity threshold."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .errors import DocumentParseError, KBIngestionError, KBRetrievalError, RagError, UnsupportedDocument

TEXT_TYPES = {".md", ".txt"}
SUPPORTED = TEXT_TYPES | {".pdf"}
Embedder = Callable[[list[str]], list[list[float]]]


@dataclass
class KBHit:
    text: str
    source: str
    score: float  # cosine similarity, 1.0 is identical


@dataclass
class IngestResult:
    source: str
    sha256: str
    chunks: int
    already_existed: bool


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise UnsupportedDocument(f"{path.name}: only {', '.join(sorted(SUPPORTED))} files are read")
    try:
        if suffix in TEXT_TYPES:
            text = path.read_text(encoding="utf-8", errors="replace")
        else:
            from pypdf import PdfReader

            text = "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    except RagError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"{path.name} could not be read: {type(exc).__name__}") from exc
    if not text.strip():
        raise DocumentParseError(f"{path.name} has no text in it")
    return text


def chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    """Cut on paragraph breaks where possible. A paragraph longer than `size`
    is cut on sentence ends. Each chunk after the first starts with the tail of
    the one before it, so a fact that straddles a cut is still found."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= size:
            pieces.append(paragraph)
            continue
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            while len(sentence) > size:  # one very long sentence: cut it hard
                pieces.append(sentence[:size])
                sentence = sentence[size:]
            if current and len(current) + 1 + len(sentence) > size:
                pieces.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if current:
            pieces.append(current)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + 2 + len(piece) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail}\n\n{piece}" if tail else piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


class KnowledgeBase:
    def __init__(
        self,
        collection,
        embed: Embedder,
        threshold: float = 0.5,
        top_k: int = 4,
        chunk_chars: int = 900,
        chunk_overlap: int = 120,
    ):
        self._collection = collection
        self._embed = embed
        self.threshold = threshold
        self.top_k = top_k
        self._chunk_chars = chunk_chars
        self._chunk_overlap = chunk_overlap

    @classmethod
    def open(cls, path: Path, name: str, embed: Embedder, **kwargs) -> "KnowledgeBase":
        import chromadb

        path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(path))
        return cls(make_collection(client, name), embed, **kwargs)

    # -- writing ------------------------------------------------------------
    def ingest_file(self, path: Path, source: str | None = None) -> IngestResult:
        source = source or path.name
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise KBIngestionError(f"{source} could not be opened") from exc
        text = read_document(path)
        try:
            if self._collection.get(where={"sha256": digest}, limit=1)["ids"]:
                count = len(self._collection.get(where={"sha256": digest})["ids"])
                return IngestResult(source, digest, count, already_existed=True)
            chunks = chunk_text(text, self._chunk_chars, self._chunk_overlap)
            vectors: list[list[float]] = []
            for start in range(0, len(chunks), 16):
                vectors.extend(self._embed(chunks[start : start + 16]))
            # A changed file with the same name replaces its old chunks.
            self._collection.delete(where={"source": source})
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._collection.upsert(
                ids=[f"{digest[:16]}-{i}" for i in range(len(chunks))],
                documents=chunks,
                embeddings=vectors,
                metadatas=[
                    {"source": source, "sha256": digest, "chunk": i, "ingested_at": now} for i in range(len(chunks))
                ],
            )
        except RagError:
            raise
        except Exception as exc:
            raise KBIngestionError(f"{source} could not be stored: {type(exc).__name__}: {exc}") from exc
        return IngestResult(source, digest, len(chunks), already_existed=False)

    # -- reading ------------------------------------------------------------
    def scores(self, query: str, top_k: int | None = None) -> list[KBHit]:
        """Nearest chunks with their similarity, before the threshold is applied."""
        try:
            if self._collection.count() == 0:
                return []
            found = self._collection.query(
                query_embeddings=self._embed([query]),
                n_results=top_k or self.top_k,
                include=["documents", "metadatas", "distances"],
            )
        except RagError as exc:
            raise KBRetrievalError(f"the query could not be embedded: {exc}") from exc
        except Exception as exc:
            raise KBRetrievalError(f"the knowledge base could not be searched: {type(exc).__name__}: {exc}") from exc
        hits = [
            KBHit(text=doc, source=str((meta or {}).get("source", "?")), score=round(1.0 - float(dist), 4))
            for doc, meta, dist in zip(found["documents"][0], found["metadatas"][0], found["distances"][0])
        ]
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def search(self, query: str) -> list[KBHit]:
        """Only chunks at or above the threshold. An empty list means 'not in the knowledge base'."""
        return [hit for hit in self.scores(query) if hit.score >= self.threshold]

    def documents(self) -> list[dict]:
        try:
            metas = self._collection.get(include=["metadatas"])["metadatas"]
        except Exception as exc:
            raise KBRetrievalError(f"the knowledge base could not be listed: {exc}") from exc
        by_source: dict[str, dict] = {}
        for meta in metas:
            entry = by_source.setdefault(
                meta["source"],
                {"source": meta["source"], "sha256": meta["sha256"], "chunks": 0, "ingested_at": meta["ingested_at"]},
            )
            entry["chunks"] += 1
        return sorted(by_source.values(), key=lambda d: d["source"])

    def writable(self) -> bool:
        try:
            self._collection.count()
            return True
        except Exception:
            return False


def make_collection(client, name: str):
    """Cosine distance, and no embedding function: vectors always come from the caller."""
    return client.get_or_create_collection(name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
