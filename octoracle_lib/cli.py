"""Command-line interface for Octoracle."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from . import llm
from .config import CONFIG_NAME, load_config, write_default_config
from .index import format_context, ingest, search


def eprint(*args: object) -> None:
    print(*args, file=sys.stderr)


def cmd_init(args: argparse.Namespace) -> None:
    path = Path.cwd() / CONFIG_NAME
    if path.exists() and not args.force:
        raise SystemExit(f"{path} already exists (use --force to overwrite)")
    write_default_config(path)
    print(f"Wrote {path}")


def cmd_ingest(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    ingest(cfg)


def cmd_search(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    question = " ".join(args.question).strip()
    chunks = search(cfg, question, top_k=args.top_k)
    if not chunks:
        print("No results.")
        return
    for i, chunk in enumerate(chunks, start=1):
        preview = re.sub(r"\s+", " ", chunk["text"]).strip()
        if len(preview) > 220:
            preview = preview[:220] + "..."
        page = f" p.{chunk['page']}" if chunk["page"] else ""
        print(f"[{i}] {chunk['doc']}{page} (score={chunk['score']:.2f})")
        print(f"    {preview}")


def cmd_ask(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    question = " ".join(args.question).strip()
    if not question:
        raise SystemExit("Please provide a question.")
    chunks = search(cfg, question, top_k=args.top_k)
    if not chunks:
        print("I couldn't find this in the local knowledge base (no matching indexed chunks). "
              "Try rephrasing or run ./octoracle ingest.")
        return
    if args.show_context:
        eprint(format_context(chunks))
        eprint("\n" + "=" * 60 + "\n")
    print(llm.answer(cfg, question, chunks, heartbeat=False if args.no_heartbeat else None))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="octoracle",
        description="Ask questions about a local PDF/TXT/MD knowledge base (local retrieval + configurable LLM).",
    )
    parser.add_argument("--config", help=f"Path to config JSON (default: ./{CONFIG_NAME})")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Write a default octoracle.config.json in the current directory")
    p_init.add_argument("--force", action="store_true", help="Overwrite existing config")
    p_init.set_defaults(func=cmd_init)

    p_ingest = sub.add_parser("ingest", help="Index the knowledge base into SQLite")
    p_ingest.set_defaults(func=cmd_ingest)

    p_ask = sub.add_parser("ask", help="Ask a question (retrieves local excerpts, then calls the LLM)")
    p_ask.add_argument("question", nargs="+", help="Your question")
    p_ask.add_argument("-k", "--top-k", type=int, default=None, help="Number of chunks to retrieve")
    p_ask.add_argument("--show-context", action="store_true", help="Print retrieved chunks to stderr")
    p_ask.add_argument("--no-heartbeat", action="store_true", help="Disable the 'Thinking...' progress spinner")
    p_ask.set_defaults(func=cmd_ask)

    p_search = sub.add_parser("search", help="Show retrieved chunks without calling the LLM")
    p_search.add_argument("question", nargs="+", help="Your question")
    p_search.add_argument("-k", "--top-k", type=int, default=None, help="Number of chunks to retrieve")
    p_search.set_defaults(func=cmd_search)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)
