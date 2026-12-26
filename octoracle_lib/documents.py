"""Knowledge-base file discovery, text extraction, boilerplate removal, and chunking."""
from __future__ import annotations

import fnmatch
import re
import subprocess
from collections import Counter
from pathlib import Path

PDF_SUFFIX = ".pdf"
TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".text"}
PAGE_NUMBER_RE = re.compile(r"^\s*\d+\s*$")
PAGE_FRACTION_RE = re.compile(r"\s+\d+\s*/\s*\d+\s*$")


def is_supported(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix == PDF_SUFFIX or suffix in TEXT_SUFFIXES or suffix == ""


def is_excluded(rel_path: str, patterns: list[str]) -> bool:
    rel = rel_path.lower()
    name = Path(rel_path).name.lower()
    for pattern in patterns or []:
        pat = str(pattern).lower().rstrip("/")
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(name, pat):
            return True
    return False


def discover_files(docs_dir: Path, exclude_patterns: list[str] | None = None) -> list[Path]:
    """Find all supported knowledge-base files recursively, sorted by relative path."""
    if not docs_dir.exists():
        raise SystemExit(f"Knowledge base directory not found: {docs_dir}")
    excludes = exclude_patterns or []
    files = [
        p for p in docs_dir.rglob("*")
        if p.is_file()
        and is_supported(p)
        and not is_excluded(p.relative_to(docs_dir).as_posix(), excludes)
    ]
    return sorted(files, key=lambda p: p.relative_to(docs_dir).as_posix().lower())


def pdf_to_pages(pdf_path: Path) -> list[str]:
    """Extract one text string per page using pdftotext."""
    try:
        res = subprocess.run(
            ["pdftotext", "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        raise SystemExit("pdftotext not found. Install poppler-utils to index PDF files.")
    if res.returncode != 0:
        raise SystemExit(f"pdftotext failed for {pdf_path}: {res.stderr.strip()}")
    pages = res.stdout.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    return pages


def text_to_pages(path: Path) -> list[str]:
    """Read plain text / markdown / extensionless files as a single untagged section."""
    content = path.read_text(encoding="utf-8", errors="replace")
    return [content] if content.strip() else []


def extract_pages(path: Path) -> list[str]:
    return pdf_to_pages(path) if path.suffix.lower() == PDF_SUFFIX else text_to_pages(path)


def _normalize_line(line: str) -> str:
    """Normalize whitespace and page markers for repeated-header detection."""
    s = re.sub(r"\s+", " ", line.strip())
    s = PAGE_FRACTION_RE.sub("", s)
    return s.strip()


def strip_repeated_lines(pages: list[str]) -> list[str]:
    """Remove headers/footers that repeat across most pages of a document."""
    if len(pages) < 3:
        return pages
    counts: Counter[str] = Counter()
    for page in pages:
        seen = {
            norm
            for line in page.splitlines()
            if (norm := _normalize_line(line)) and len(norm) < 120 and not PAGE_NUMBER_RE.match(norm)
        }
        counts.update(seen)
    threshold = max(2, int(len(pages) * 0.5))
    boilerplate = {line for line, count in counts.items() if count >= threshold}
    if not boilerplate:
        return pages
    cleaned = []
    for page in pages:
        lines = [
            line
            for line in page.splitlines()
            if not (norm := _normalize_line(line))
            or (norm not in boilerplate and not PAGE_NUMBER_RE.match(norm))
        ]
        cleaned.append("\n".join(lines))
    return cleaned


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving line structure for step-by-step text."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.splitlines() if not PAGE_NUMBER_RE.match(line)]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_text(
    text: str,
    max_chars: int = 1400,
    overlap: int = 200,
) -> list[str]:
    """Split text into overlapping chunks along paragraph boundaries."""
    text = clean_text(text)
    if not text:
        return []
    max_chars = max(200, int(max_chars))
    overlap = max(0, min(int(overlap), max_chars // 2))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            buf = ""
            for line in para.splitlines():
                line = line.strip()
                if not line:
                    continue
                if len(buf) + len(line) + 1 > max_chars and buf:
                    chunks.append(buf)
                    tail = buf[-overlap:] if overlap else ""
                    buf = (tail + "\n" + line).strip()
                else:
                    buf = (buf + "\n" + line).strip()
            current = buf
            continue
        candidate = (current + "\n\n" + para).strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)

    merged: list[str] = []
    for chunk in chunks:
        if merged and len(chunk) < 200 and len(merged[-1]) + len(chunk) + 2 <= max_chars:
            merged[-1] = merged[-1] + "\n\n" + chunk
        else:
            merged.append(chunk)
    return merged
