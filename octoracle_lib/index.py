"""Local SQLite/FTS5 knowledge index: ingestion and retrieval."""
from __future__ import annotations

import fnmatch
import re
import sqlite3
from typing import Any

from .config import priority_weight, resolve_path
from .documents import chunk_text, discover_files, extract_pages, strip_repeated_lines

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on",
    "or", "so", "that", "the", "this", "to", "use", "what", "when", "where",
    "which", "with", "you", "your", "please", "want", "tell", "about",
}


def ensure_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY,
            doc TEXT NOT NULL,
            page INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            text,
            doc UNINDEXED,
            page UNINDEXED,
            chunk_id UNINDEXED,
            tokenize='porter unicode61'
        );
        """
    )
    conn.commit()


def ingest(cfg: dict[str, Any]) -> Path:
    """Rebuild the local index from every supported file in docs_dir."""
    docs_dir = resolve_path(cfg, cfg["docs_dir"])
    index_path = resolve_path(cfg, cfg["index_path"])
    index_path.parent.mkdir(parents=True, exist_ok=True)
    files = discover_files(docs_dir, cfg.get("exclude_patterns"))
    if not files:
        raise SystemExit(
            f"No supported knowledge-base files found in {docs_dir} "
            "(expected .pdf, .txt, .md or files with no extension)."
        )

    conn = sqlite3.connect(str(index_path))
    ensure_db(conn)
    conn.execute("DELETE FROM chunks")
    conn.execute("DELETE FROM chunks_fts")
    conn.commit()

    total_chunks = 0
    for path in files:
        rel = path.relative_to(docs_dir).as_posix()
        is_pdf = path.suffix.lower() == ".pdf"
        pages = strip_repeated_lines(extract_pages(path))
        doc_chunks = 0
        for page_num, page_text in enumerate(pages, start=1):
            # PDFs keep their page number; plain text files use page=0 (no pages).
            page = page_num if is_pdf else 0
            for ci, chunk in enumerate(chunk_text(page_text, cfg["chunk_size"], cfg["chunk_overlap"])):
                cur = conn.execute(
                    "INSERT INTO chunks(doc, page, chunk_index, text) VALUES (?, ?, ?, ?)",
                    (rel, page, ci, chunk),
                )
                conn.execute(
                    "INSERT INTO chunks_fts(text, doc, page, chunk_id) VALUES (?, ?, ?, ?)",
                    (chunk, rel, str(page), str(cur.lastrowid)),
                )
                doc_chunks += 1
        total_chunks += doc_chunks
        page_desc = f"{len(pages)} pages" if is_pdf else "text"
        print(f"Indexed {rel}: {page_desc}, {doc_chunks} chunks")

    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('docs_dir', ?)", (str(docs_dir),))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('file_count', ?)", (str(len(files)),))
    conn.commit()
    conn.close()
    print(f"Index written to {index_path} ({total_chunks} chunks from {len(files)} files)")
    return index_path


def tokenize_query(question: str, synonyms: dict[str, list[str]] | None = None) -> tuple[list[str], list[str]]:
    """Return (core_tokens, tokens_with_synonym_expansion)."""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9+\-_/]*", question.lower())
    core: list[str] = []
    seen: set[str] = set()
    for word in words:
        if len(word) >= 2 and word not in STOPWORDS and word not in seen:
            seen.add(word)
            core.append(word)
    expanded = list(core)
    for word in list(core):
        for syn in (synonyms or {}).get(word, []):
            syn = str(syn).lower()
            if syn not in seen:
                seen.add(syn)
                expanded.append(syn)
    return core, expanded


def build_fts_query(tokens: list[str]) -> str:
    """OR-of-prefix query for high recall; reranking handles relevance."""
    parts = []
    for token in tokens[:24]:
        safe = token.replace('"', "")
        parts.append(f'"{safe}"*' if re.fullmatch(r"[a-z0-9]+", safe) else f'"{safe}"')
    return " OR ".join(parts)


def search(cfg: dict[str, Any], question: str, top_k: int | None = None) -> list[dict[str, Any]]:
    index_path = resolve_path(cfg, cfg["index_path"])
    if not index_path.exists():
        raise SystemExit(f"Index not found at {index_path}. Run: ./octoracle ingest")
    k = top_k or int(cfg.get("top_k", 5))

    conn = sqlite3.connect(str(index_path))
    conn.row_factory = sqlite3.Row
    ensure_db(conn)

    core, tokens = tokenize_query(question, cfg.get("synonyms"))
    if not tokens:
        rows = conn.execute(
            "SELECT id, doc, page, chunk_index, text FROM chunks ORDER BY doc, page, chunk_index LIMIT ?",
            (k,),
        ).fetchall()
        conn.close()
        return [dict(r) | {"score": 0.0} for r in rows]

    limit = max(60, k * 10)
    rows = conn.execute(
        """
        SELECT c.id, c.doc, c.page, c.chunk_index, c.text, bm25(chunks_fts) AS bm25
        FROM chunks_fts
        JOIN chunks c ON c.id = chunks_fts.chunk_id
        WHERE chunks_fts MATCH ?
        ORDER BY bm25
        LIMIT ?
        """,
        (build_fts_query(tokens), limit),
    ).fetchall()

    qlower = question.lower()
    boost_phrases = [str(p).lower() for p in (cfg.get("boost_phrases") or [])]
    section_phrases = [str(p).lower() for p in (cfg.get("section_boost_phrases") or [])]
    shortcut_words = ("button", "combo", "press", "hold", "shortcut", "key", "toggle")
    shortcut_question = any(w in qlower for w in shortcut_words)
    shortcut_patterns = [str(p).lower() for p in (cfg.get("shortcut_boost_patterns") or [])]
    scored: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        text_lower = d["text"].lower()
        # FTS5 bm25 is negative for better matches; invert it.
        base = -float(d.get("bm25") or 0.0)
        weight = priority_weight(cfg, d["doc"])
        coverage = sum(1 for t in core if t in text_lower) / max(1, len(core))
        score = base * weight * (0.35 + 1.3 * coverage)
        for t in core:
            if t in text_lower:
                score += 0.35
        for t in tokens[len(core):]:
            if t in text_lower:
                score += 0.1
        # Proximity bonus for query terms found near each other.
        positions = {
            t: [m.start() for m in re.finditer(re.escape(t), text_lower)]
            for t in core
        }
        keys = [t for t, locs in positions.items() if locs]
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                if any(abs(pa - pb) <= 60 for pa in positions[a] for pb in positions[b]):
                    score += 0.6
        for phrase in boost_phrases:
            if phrase in qlower and phrase in text_lower:
                score += 2.0
        for phrase in section_phrases:
            if phrase in text_lower:
                score += 2.0
        if shortcut_question:
            doc_lower = d["doc"].lower()
            name_lower = doc_lower.rsplit("/", 1)[-1]
            if any(fnmatch.fnmatch(doc_lower, p) or fnmatch.fnmatch(name_lower, p) for p in shortcut_patterns):
                score += 3.0
        d["score"] = score
        scored.append(d)

    best: dict[tuple[str, int, int], dict[str, Any]] = {}
    for d in scored:
        key = (d["doc"], d["page"], d["chunk_index"])
        if key not in best or d["score"] > best[key]["score"]:
            best[key] = d
    conn.close()
    return sorted(best.values(), key=lambda x: x["score"], reverse=True)[:k]


def format_context(chunks: list[dict[str, Any]]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        location = f" (page {c['page']})" if c["page"] else ""
        parts.append(f"[{i}] Source: {c['doc']}{location}\n{c['text']}")
    return "\n\n---\n\n".join(parts)
