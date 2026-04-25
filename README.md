# Chatbot 2 — StrategyWiki Kreia dialogue scraper

Browser-based scraping with [Crawl4AI](https://docs.crawl4ai.com/) (no cloud LLM API keys required for the crawl). Extracts `Kreia:` dialogue lines from Star Wars: Knights of the Old Republic II pages on StrategyWiki, with **HTML-aware** pairing (section headings, table cells, lists) plus a **legacy** linear mode for comparison.

## Prerequisites

- Python 3.10+ recommended
- Install dependencies:

  ```bash
  cd "Chatbot 2"
  python -m pip install -r requirements.txt
  ```

- Complete Crawl4AI **browser setup** (Playwright/Chromium): [Installation](https://docs.crawl4ai.com/core/installation/)

## Usage

```bash
python scrape_strategywiki_kreia.py
```

### Environment

| Variable | Meaning |
|----------|---------|
| `STRATEGYWIKI_URLS` | Comma-separated URLs (overrides built-in defaults) |

### CLI flags

| Flag | Meaning |
|------|---------|
| `--headed` | Show the browser window |
| `--verbose-browser` | Verbose Crawl4AI / browser logs |
| `--dump-html DIR` | Save `raw` and `cleaned` HTML per URL under `DIR` (for DOM tuning) |
| `-o PATH` | JSON output path (default: `kreia_crawl4ai_output.json` in this folder) |

Example with dumps:

```bash
python scrape_strategywiki_kreia.py --dump-html ./html_dumps -o ./out.json
```

## Output JSON (`schema_version` 1.6)

| Field | Description |
|-------|-------------|
| `all_pairs` | Primary list: HTML-aware records (see below) |
| `all_pairs_legacy` | Legacy linear pairs (`page_hint`, `dialogue`, `previous_speaker_line`, `kreia_line`) |
| `pages` | Per-URL results: `pairs`, `pairs_legacy`, status fields |

**Primary pair object:**

| Key | Description |
|-----|-------------|
| `source_url` | Page URL |
| `kreia_line` | Kreia line with **non-empty** text after `Kreia:`; consecutive `Kreia:` lines in the same block are **merged** into one string |
| `dialogue` | Prior `Speaker: …` line in the same block, or **`""`** if Kreia is not answering another line |
| `prompt_or_context` | Same value as `dialogue` (kept for compatibility) |
| `branch_labels` | Section headings (h2–h4 stack) + inline markers on merged Kreia lines |
| `container_hint` | Where the block was found (e.g. `table>tr>td[0]`, `p`, `legacy_fallback`) |

Rows inside the table of contents (`#toc`) are skipped. Label-only `Kreia:` lines (nothing after the colon) are not recorded.

**Lead-in dialogue (`dialogue`):** Any line that looks like **`OtherSpeaker: …`** (where the speaker is not Kreia) or a **numbered player line** (`1. …`, `2. …`) updates the prompt for the **next** Kreia line. **Whole `<table>` blocks** are read as **one stream** (all rows), so a line in an **earlier row** can be the lead-in to Kreia in a **later row**.

**Why text was missing before:** StrategyWiki often splits `Kreia:` and spoken text across cells or lines; the scraper joins table rows, continues Kreia text until another named speaker, and prefers **raw `html`** for parsing.

See [`DOM_STRUCTURE_NOTES.md`](DOM_STRUCTURE_NOTES.md) for DOM assumptions.

## Export to Spreadsheet

Convert crawler JSON into two-column spreadsheet files (`prompt`, `kreia_line`):

```bash
python export_kreia_pairs.py --input ./kreia_run_test.json --output-stem ./kreia_pairs
```

This writes:
- `./kreia_pairs.csv`
- `./kreia_pairs.xlsx`

### Export options

| Flag | Meaning |
|------|---------|
| `--input PATH` | Input JSON path (expects `all_pairs`) |
| `--output-stem PATH` | Base output path; script writes `.csv` and `.xlsx` |
| `--dedupe` | Remove duplicate rows by cleaned `prompt + kreia_line` |

### Cleaning rules applied

- `prompt` comes from `prompt_or_context`
- `kreia_line` comes from `kreia_line`
- Remove leading `Kreia:` from Kreia lines
- Remove leading numbered option markers from prompts (e.g. `2. `)
- Remove any bracketed text like `[Repair (1)]` in either column
- Normalize whitespace and skip rows where both cleaned fields are empty

## Discord Bot (Local Ollama + Chroma)

This repo includes a baseline local Discord chatbot that uses:
- `discord.py` for bot runtime
- `Ollama` for local LLM inference
- `ChromaDB` for retrieval over `rag_dataset/documents.jsonl`

### 1) Prepare env

```bash
copy .env.example .env
```

Set at least:
- `DISCORD_BOT_TOKEN`
- `OLLAMA_MODEL` (default: `llama3.1:8b-instruct`)

Optional memory knobs:
- `MEMORY_ENABLED` (default `true`)
- `MEMORY_TURNS` (default `4`)
- `MEMORY_MAX_CHARS` (default `900`)
- `MEMORY_DECAY_INTERVAL_SECONDS` (default `1800`)

Memory behavior:
- The bot keeps up to 4 recent turns (user + Kreia pairs) per user/channel conversation.
- If a conversation is idle, memory decays by age: each full 30-minute interval drops one oldest memory entry.
- Long idle gaps eventually empty memory, after which replies behave like a fresh conversation.

### 2) Build RAG artifacts (if needed)

```bash
python build_kreia_rag_dataset.py --input-csv ./kreia_pairs_export.csv --output-dir ./rag_dataset
```

### 3) Build Chroma index

```bash
python build_chroma_index.py --docs ./rag_dataset/documents.jsonl --chroma-dir ./.chroma --collection kreia_docs
```

### 4) Run Discord bot

```bash
python discord_kreia_bot.py
```

Trigger with:
- Prefix command: `!kreia <message>`
- Or by mentioning the bot.

### Qwen14B upgrade checklist

- Change `OLLAMA_MODEL` to a Qwen 14B instruct tag (for example `qwen2.5:14b-instruct`).
- Re-tune generation settings (`temperature`, `top_p`, max token budget).
- Re-tune retrieval `TOP_K` and evaluate grounding quality.
- Re-measure latency/VRAM and Discord response timing before making it default.

## Validation checklist (manual)

After a crawl, spot-check a sample of `all_pairs` against the live wiki:

1. Open `source_url` in a browser.
2. Search for the `kreia_line` text.
3. Confirm `dialogue` / `prompt_or_context` and `branch_labels` match the intended branch/section.
4. If tables split dialogue oddly, adjust extraction in `extract_kreia_pairs_from_soup` and re-run with `--dump-html`.

## Limitations

- Respect [StrategyWiki](https://strategywiki.org/) terms of use and robots guidance; use reasonable rate limits if you expand crawling.
- Cross-cell or cross-table prompts may not pair correctly; see DOM notes.

## Future: CSS extraction (optional)

If dialogue always appears in stable CSS structures, [Crawl4AI `JsonCssExtractionStrategy`](https://docs.crawl4ai.com/core/quickstart/) can pre-extract cell text without an LLM. This repo uses BeautifulSoup on full HTML first; add CSS strategy only after selectors are confirmed from `--dump-html` samples.

## Changelog

See [`CHANGELOG.md`](CHANGELOG.md).
