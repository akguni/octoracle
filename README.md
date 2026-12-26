# Octoracle

Local question-answering CLI for any folder of documents. Answers are grounded **only** in the
files indexed from `docs_dir` — no internet lookup. By default it runs `llama.cpp` one-shot via
the installed `llama` command (no server required) with a cached GGUF model.

Supported knowledge-base formats: **`.pdf`**, **`.txt`**, **`.md`** (and `.markdown`/`.text`),
and **files with no extension** (treated as plain text). Subdirectories are indexed recursively.

## Quick start

```bash
cp octoracle.config.example.json octoracle.config.json   # optional; defaults work as-is
./octoracle ingest                       # index the knowledge base (one-time / after doc changes)
./octoracle ask "How do I copy a pattern?"
./octoracle search "how do I resample"   # preview retrieved excerpts without calling the LLM
```

Run from another directory using the absolute path — the config and index next to `octoracle`
are found automatically:

```bash
/data/projects/own/octoracle/octoracle ask "How do I save a project?"
```

## How it works

1. `ingest` extracts PDFs page-by-page with `pdftotext` (stripping repeated headers/footers)
   and reads text/markdown/extensionless files as untagged sections. It chunks the text and
   stores it in `.octoracle/index.sqlite` with an FTS5 index.
2. `ask` retrieves the most relevant excerpts, weighting them by the configured document
   priorities, and sends only those excerpts plus your question to the LLM.
3. The prompt explicitly forbids outside knowledge, asks for short numbered steps with exact
   bracketed button combinations when present, and requires filename + page citations.
4. `*.pdf`, `.octoracle/`, `__pycache__/` and local `octoracle.config.json` are gitignored;
   commit `octoracle.config.example.json` as the template instead.

## Configuration

`octoracle.config.json` (created by `./octoracle init`) controls everything. A config in the
current working directory overrides the one next to `octoracle`, or pass
`--config /path/to/config.json` to any command.

### Document priority (3 categories)

Patterns are globs matched against both the path relative to `docs_dir` and the bare filename.
Categories are checked in order: `high` → `medium` → `low`; unmatched files get `medium`.
**Leave all three lists empty (the default) and every document has the same priority.**

```json
"priority": {
  "weights": { "high": 1.5, "medium": 1.0, "low": 0.6 },
  "high": ["Octatrack-User-Manual_ENG-OS1.40A_220204.pdf"],
  "medium": ["OT Button Combinations.pdf", "*.md"],
  "low": ["Elektron Octatrack Master Reference.pdf"]
}
```

Optional topic-specific tuning:
- `synonyms`: map of query terms to extra search terms, e.g. `{"resample": ["sampling", "src3"]}`
- `boost_phrases`: phrases that boost a chunk if they appear in both the question and the chunk
- `section_boost_phrases`: phrases that boost any chunk containing them (e.g. a summary table heading)
- `shortcut_boost_patterns`: document globs boosted for button/shortcut questions
- `domain`: short description inserted into the prompt, e.g. `"the Elektron Octatrack"` (empty by default)
- `assistant_name`: name used in the prompt (default `"Octoracle"`)
- `chunk_size`, `chunk_overlap`, `top_k`, `exclude_patterns` (glob patterns to skip when indexing)

### Heartbeat

While the LLM generates, an animated spinner with elapsed seconds (`⠋ Thinking... 3.2s`) is shown
on stderr and cleared before the answer prints. When stderr is not a terminal, it prints
`Thinking...` and `done in X.Xs` instead. Disable it with `"heartbeat": false` or
`--no-heartbeat` on `ask`; change speed with `heartbeat_interval` (seconds).

### Switching LLM backends

**1. `llama-cli` (default)** — runs `llama cli` per question using `llama.cpp` directly:
- `llm.llama_bin`: executable name/path (default `llama`)
- `llm.hf_model`: HuggingFace repo:quant (default `ggml-org/gemma-3-4b-it-GGUF:Q4_K_M`, cached here)
- `llm.model_path`: path to a local `.gguf` file (takes precedence over `hf_model`)
- `llm.ctx_size`, `llm.n_predict`, `llm.temp`, `llm.extra_args`

**2. `openai`** — any OpenAI-compatible HTTP API (e.g. `llama-server`, Ollama, OpenAI):
```json
"llm": {
  "backend": "openai",
  "base_url": "http://127.0.0.1:8080/v1",
  "model": "local-model",
  "api_key": ""
}
```

**3. `command`** — any custom CLI; `{prompt}` is replaced with the full grounded prompt:
```json
"llm": {
  "backend": "command",
  "command": ["my-llm-wrapper", "--prompt", "{prompt}"]
}
```

## Code layout

| File | Purpose |
| --- | --- |
| `octoracle` | Executable entry point (calls `octoracle_lib.cli.main`) |
| `octoracle_lib/config.py` | Defaults, config loading/merging, path resolution, priority categories |
| `octoracle_lib/documents.py` | File discovery, PDF/text extraction, boilerplate removal, chunking |
| `octoracle_lib/index.py` | SQLite/FTS5 schema, ingestion, retrieval and scoring |
| `octoracle_lib/llm.py` | Prompt building, heartbeat, LLM backends |
| `octoracle_lib/cli.py` | Argument parser and `init`/`ingest`/`ask`/`search` commands |

## Accuracy tips

- The default cached 4B model can occasionally mix similar button combinations. For stricter
  grounding, set `llm.model_path` to a larger GGUF (8B–14B) in the config.
- Use `./octoracle search "<question>"` or `ask --show-context` to inspect the exact excerpts used.
- Lower `top_k` (e.g. 3) if answers include unrelated material; raise it for broader questions.

## Requirements

- Python 3.10+ (standard library only)
- `pdftotext` (poppler-utils) for PDFs
- `llama` (llama.cpp) only for the default backend; no Python packages need to be installed.
