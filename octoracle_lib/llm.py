"""LLM backends, grounded prompt construction, and the thinking heartbeat."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .index import format_context

ANSWER_START = "<<<OCTORACLE_ANSWER>>>"


class Heartbeat:
    """Animated progress indicator shown on stderr while the LLM generates."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

    def __init__(self, label: str = "Thinking", enabled: bool = True, interval: float = 0.2) -> None:
        self.label = label
        self.enabled = enabled
        self.interval = max(0.05, float(interval))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tty = sys.stderr.isatty()

    def _run(self) -> None:
        start = time.monotonic()
        i = 0
        if self._tty:
            while not self._stop.is_set():
                elapsed = time.monotonic() - start
                frame = self.FRAMES[i % len(self.FRAMES)]
                sys.stderr.write(f"\r{frame} {self.label}... {elapsed:.1f}s\033[K")
                sys.stderr.flush()
                i += 1
                self._stop.wait(self.interval)
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
        else:
            sys.stderr.write(f"{self.label}...\n")
            sys.stderr.flush()
            self._stop.wait()
            elapsed = time.monotonic() - start
            sys.stderr.write(f"done in {elapsed:.1f}s\n")
            sys.stderr.flush()

    def start(self) -> None:
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._thread = None


def build_prompt(question: str, chunks: list[dict[str, Any]], cfg: dict[str, Any]) -> str:
    context = format_context(chunks)
    name = cfg.get("assistant_name") or "Octoracle"
    domain = (cfg.get("domain") or "").strip()
    domain_line = f"This knowledge base is about {domain}.\n" if domain else ""
    return f"""You are {name}.
{domain_line}Answer the user's question using ONLY the reference excerpts below. Do not use outside knowledge.
If the answer is not in the excerpts, say clearly: "I couldn't find this in the local manuals." and suggest the closest related info you did find.

Rules:
- Be short and practical.
- Answer as numbered step-by-step instructions, one step per distinct action; never repeat the same action twice even if two excerpts state it differently.
- Include exact button/key combinations in brackets when relevant (e.g. [FUNCTION] + [REC]).
- Copy button/key combinations verbatim from the single line/excerpt that states the exact action asked. Only include keys explicitly shown on that same line: never add [FUNCTION] to a combination that does not include it.
- Mention names of menus, modes, commands and settings exactly as written in the excerpts.
- End with a "Sources:" line listing the exact source filename(s) and page number(s) copied from the "Source:" headers (e.g. "Sources: manual.pdf, page 72" or "Sources: manual.pdf, pages 72, 73"). Include the filename every time; if you cite multiple pages from the same source, list the filename once and do not repeat it. Omit page numbers for sources without pages. Never cite chunk numbers like [1] or [2] and never invent page numbers.
- Start your reply with the exact marker {ANSWER_START} on its own line.

REFERENCE EXCERPTS:
{context}

REMINDER: In "Sources:", write exact filenames and page numbers from the "Source:" headers above — never [1] or [2]. Never repeat the same filename.

USER QUESTION:
{question}

Reply starting with {ANSWER_START}:
"""


def _clean_output(out: str) -> str:
    """Strip llama.cpp banners, prompt echo, and trailing perf stats."""
    if ANSWER_START in out:
        out = out.rsplit(ANSWER_START, 1)[-1]
    else:
        marker = "ANSWER:\n"
        if marker in out:
            out = out.rsplit(marker, 1)[-1]
    out = out.strip()
    out = re.sub(r"^(>\s*)+", "", out).strip()
    out = re.sub(r"\n\[ Prompt:.*$", "", out, flags=re.S).strip()
    out = re.sub(r"\nExiting\.\.\.\s*$", "", out, flags=re.S).strip()
    return out


def format_sources(chunks: list[dict[str, Any]]) -> str:
    """Build a canonical Sources line from retrieved chunks, grouped by filename."""
    by_doc: dict[str, list[int]] = {}
    order: list[str] = []
    for chunk in chunks:
        doc = str(chunk["doc"])
        page = int(chunk.get("page") or 0)
        if doc not in by_doc:
            by_doc[doc] = []
            order.append(doc)
        if page and page not in by_doc[doc]:
            by_doc[doc].append(page)
    parts = []
    for doc in order:
        pages = sorted(by_doc[doc])
        if not pages:
            parts.append(doc)
        elif len(pages) == 1:
            parts.append(f"{doc}, page {pages[0]}")
        else:
            parts.append(f"{doc}, pages {', '.join(str(p) for p in pages)}")
    return "Sources: " + "; ".join(parts)


def normalize_sources(text: str, chunks: list[dict[str, Any]]) -> str:
    """Replace/append a deterministic Sources line so filenames are always included."""
    canonical = format_sources(chunks)
    match = re.search(r"(?im)^\s*sources\s*:.*$", text)
    if match:
        text = text[: match.start()].rstrip() + "\n\n" + canonical
    else:
        text = text.rstrip() + "\n\n" + canonical
    return text.strip()


def run_llama_cli(cfg: dict[str, Any], prompt: str) -> str:
    llm = cfg.get("llm", {})
    model_path = str(llm.get("model_path") or "").strip()
    hf_model = str(llm.get("hf_model") or "").strip()
    llama_bin = str(llm.get("llama_bin") or "llama").strip()

    cmd = [llama_bin, "cli"]
    if model_path:
        cmd += ["-m", model_path]
    elif hf_model:
        cmd += ["-hf", hf_model]
    else:
        raise SystemExit("llm.model_path or llm.hf_model must be set for llama-cli backend")
    if llm.get("ctx_size"):
        cmd += ["-c", str(int(llm["ctx_size"]))]
    if llm.get("n_predict"):
        cmd += ["-n", str(int(llm["n_predict"]))]
    if llm.get("temp") is not None:
        cmd += ["--temp", str(float(llm["temp"]))]
    cmd += [str(x) for x in (llm.get("extra_args") or [])]
    cmd += ["-p", prompt]

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stderr or "").strip() or (res.stdout or "").strip()
        raise SystemExit(f"llama-cli failed (exit {res.returncode}):\n{msg[-2000:]}")
    return _clean_output(res.stdout)


def run_openai_backend(cfg: dict[str, Any], prompt: str) -> str:
    llm = cfg.get("llm", {})
    base_url = str(llm.get("base_url") or "http://127.0.0.1:8080/v1").rstrip("/")
    payload = {
        "model": llm.get("model") or "local-model",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": float(llm.get("temperature", 0.2)),
        "max_tokens": int(llm.get("n_predict") or 450),
    }
    headers = {"Content-Type": "application/json"}
    api_key = llm.get("api_key") or os.environ.get("OPENAI_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(llm.get("timeout") or 600)) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"OpenAI-compatible endpoint unreachable at {base_url}: {e}")
    try:
        out = body["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        raise SystemExit(f"Unexpected response from endpoint: {body}")
    return _clean_output(out)


def run_command_backend(cfg: dict[str, Any], prompt: str) -> str:
    command = cfg.get("llm", {}).get("command")
    if not command or not isinstance(command, list):
        raise SystemExit("llm.command must be a non-empty list for the 'command' backend")
    cmd = [str(x).replace("{prompt}", prompt) for x in command]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        msg = (res.stderr or "").strip() or (res.stdout or "").strip()
        raise SystemExit(f"LLM command failed (exit {res.returncode}):\n{msg[-2000:]}")
    return _clean_output(res.stdout)


def answer(
    cfg: dict[str, Any],
    question: str,
    chunks: list[dict[str, Any]],
    heartbeat: bool | None = None,
) -> str:
    prompt = build_prompt(question, chunks, cfg)
    backend = (cfg.get("llm") or {}).get("backend", "llama-cli")
    hb = Heartbeat(
        label="Thinking",
        enabled=bool(cfg.get("heartbeat", True)) if heartbeat is None else heartbeat,
        interval=float(cfg.get("heartbeat_interval", 0.2)),
    )
    hb.start()
    try:
        if backend == "llama-cli":
            result = run_llama_cli(cfg, prompt)
        elif backend == "openai":
            result = run_openai_backend(cfg, prompt)
        elif backend == "command":
            result = run_command_backend(cfg, prompt)
        else:
            raise SystemExit(f"Unknown llm.backend: {backend!r} (use 'llama-cli', 'openai' or 'command')")
        return normalize_sources(result, chunks)
    finally:
        hb.stop()
