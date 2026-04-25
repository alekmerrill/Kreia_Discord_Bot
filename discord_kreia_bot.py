"""Discord Kreia bot using Chroma retrieval + local Ollama generation."""

from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import chromadb
import discord
import requests
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from prompt_templates import (
    build_kreia_system_prompt,
    build_user_prompt,
)


@dataclass
class BotConfig:
    discord_bot_token: str
    ollama_base_url: str
    ollama_model: str
    chroma_dir: str
    chroma_collection: str
    top_k: int
    command_prefix: str
    channel_allowlist: set[int]
    request_timeout_s: int
    response_max_chars: int
    max_reply_chars: int
    memory_enabled: bool
    memory_turns: int
    memory_max_chars: int
    memory_decay_interval_seconds: int


def _parse_bool(raw: str, default: bool) -> bool:
    if raw is None:
        return default
    value = raw.strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _parse_allowlist(raw: str) -> set[int]:
    out: set[int] = set()
    for part in (raw or "").split(","):
        p = part.strip()
        if p.isdigit():
            out.add(int(p))
    return out


def load_config() -> BotConfig:
    load_dotenv()
    token = os.getenv("DISCORD_BOT_TOKEN", "").strip()
    placeholder = "replace_with_discord_bot_token"
    if not token or token == placeholder:
        raise RuntimeError(
            "Set DISCORD_BOT_TOKEN in Chatbot 2/.env to your bot token (see Discord Developer Portal)."
        )

    cfg = BotConfig(
        discord_bot_token=token,
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip(),
        ollama_model=os.getenv("OLLAMA_MODEL", "llama3.1:8b-instruct").strip(),
        # For Qwen 14B, use discord_kreia_bot_qwen14b.py (see OLLAMA_MODEL_QWEN in .env.example).
        chroma_dir=os.getenv("CHROMA_DIR", ".chroma").strip(),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "kreia_docs").strip(),
        top_k=int(os.getenv("TOP_K", "4")),
        command_prefix=os.getenv("COMMAND_PREFIX", "!kreia").strip(),
        channel_allowlist=_parse_allowlist(os.getenv("CHANNEL_ALLOWLIST", "")),
        request_timeout_s=int(os.getenv("REQUEST_TIMEOUT_S", "120")),
        response_max_chars=int(os.getenv("RESPONSE_MAX_CHARS", "300")),
        max_reply_chars=int(os.getenv("MAX_REPLY_CHARS", "1900")),
        memory_enabled=_parse_bool(os.getenv("MEMORY_ENABLED", "true"), True),
        memory_turns=int(os.getenv("MEMORY_TURNS", "4")),
        memory_max_chars=int(os.getenv("MEMORY_MAX_CHARS", "900")),
        memory_decay_interval_seconds=int(os.getenv("MEMORY_DECAY_INTERVAL_SECONDS", "1800")),
    )
    if cfg.top_k <= 0:
        raise RuntimeError("TOP_K must be > 0.")
    if cfg.response_max_chars <= 0:
        raise RuntimeError("RESPONSE_MAX_CHARS must be > 0.")
    if cfg.memory_turns <= 0:
        raise RuntimeError("MEMORY_TURNS must be > 0.")
    if cfg.memory_max_chars <= 0:
        raise RuntimeError("MEMORY_MAX_CHARS must be > 0.")
    if cfg.memory_decay_interval_seconds <= 0:
        raise RuntimeError("MEMORY_DECAY_INTERVAL_SECONDS must be > 0.")
    return cfg


def _truncate_reply(text: str, limit: int) -> str:
    """
    Hard cap at `limit` characters. Prefer ending after a full sentence; otherwise
    after a full word (never split mid-word). Avoids trailing half-started sentences
    when a sentence boundary fits in the window.
    """
    t = (text or "").strip()
    if not t or limit <= 0:
        return ""
    if len(t) <= limit:
        return t
    cut = limit
    # Do not end mid-word when more text follows
    if cut < len(t) and t[cut - 1].isalnum() and t[cut].isalnum():
        sp = t.rfind(" ", 0, cut)
        if sp > 0:
            cut = sp
    head = t[:cut].rstrip()
    if not head:
        return t[:limit]
    # Prefer last complete sentence within head (space after punctuation)
    best = -1
    for sep in (". ", "! ", "? "):
        i = head.rfind(sep)
        if i > best:
            best = i
    if best != -1:
        cand = head[: best + 1].rstrip()
        if len(cand) >= min(24, max(8, limit // 8)):
            return cand
    return head


def _apply_name_rules(text: str) -> str:
    """Apply canonical character naming rules to the final response."""
    t = (text or "").strip()
    if not t:
        return ""

    def _at_sentence_start(full_text: str, start_idx: int) -> bool:
        i = start_idx - 1
        while i >= 0 and full_text[i].isspace():
            i -= 1
        if i < 0:
            return True
        return full_text[i] in ".!?"

    def _replace_atton(m: re.Match[str]) -> str:
        sentence_start = _at_sentence_start(t, m.start())
        base = "The Fool" if sentence_start else "the Fool"
        raw = m.group(0)
        if raw.lower().endswith("'s"):
            return f"{base}'s"
        return base

    # Always refer to Atton as "the Fool", using "The Fool" only at sentence start.
    # Handle full name first so no surname fragments remain.
    t = re.sub(r"\bAtton\s+Rand(?:'s)?\b", _replace_atton, t, flags=re.IGNORECASE)
    # Then handle first-name-only mentions.
    t = re.sub(r"\bAtton(?:'s)?\b", _replace_atton, t, flags=re.IGNORECASE)

    def _replace_handmaiden(m: re.Match[str]) -> str:
        sentence_start = _at_sentence_start(t, m.start())
        base = "The Servant of Atris" if sentence_start else "the Servant of Atris"
        raw = m.group(0)
        if raw.lower().endswith("'s"):
            return f"{base}'s"
        return base

    # Normalize Handmaiden aliases to a single canonical title in one pass.
    handmaiden_alias = (
        r"\b(?:the\s+)?(?:"
        r"Handmaiden|"
        r"Brianna(?:\s+Kae)?|"
        r"Last\s+of\s+the\s+Handmaidens|"
        r"Servant\s+of\s+Atris"
        r")(?:'s)?\b"
    )
    t = re.sub(handmaiden_alias, _replace_handmaiden, t, flags=re.IGNORECASE)

    def _replace_visas(m: re.Match[str]) -> str:
        sentence_start = _at_sentence_start(t, m.start())
        base = "The Seer" if sentence_start else "the Seer"
        raw = m.group(0)
        rl = raw.lower()
        if rl.endswith("'s") or rl.endswith("'"):
            return f"{base}'s"
        return base

    # Visas -> the Seer (full name first). Possessive: Visas's, Visas' (apostrophe cannot use \b before space).
    t = re.sub(r"\bVisas\s+Marr(?:'s)?(?=\s|$|[,.!?;:])", _replace_visas, t, flags=re.IGNORECASE)
    t = re.sub(r"\bVisas's\b", _replace_visas, t, flags=re.IGNORECASE)
    t = re.sub(r"\bVisas'(?=\s|$|[,.!?;:])", _replace_visas, t, flags=re.IGNORECASE)
    t = re.sub(r"\bVisas\b", _replace_visas, t, flags=re.IGNORECASE)

    def _replace_mira(m: re.Match[str]) -> str:
        sentence_start = _at_sentence_start(t, m.start())
        base = "The Huntress" if sentence_start else "the Huntress"
        raw = m.group(0)
        if raw.lower().endswith("'s"):
            return f"{base}'s"
        return base

    # Mira -> the Huntress
    t = re.sub(r"\bMira(?:'s)?\b", _replace_mira, t, flags=re.IGNORECASE)

    def _replace_bao_dur(m: re.Match[str]) -> str:
        sentence_start = _at_sentence_start(t, m.start())
        base = "The Alien" if sentence_start else "the Alien"
        raw = m.group(0)
        if raw.lower().endswith("'s"):
            return f"{base}'s"
        return base

    # Bao-Dur -> the Alien (hyphen or space; possessive Bao-Dur's)
    t = re.sub(r"\bBao-Dur(?:'s)?\b", _replace_bao_dur, t, flags=re.IGNORECASE)
    t = re.sub(r"\bBao\s+Dur(?:'s)?\b", _replace_bao_dur, t, flags=re.IGNORECASE)
    return t


def _split_message(text: str, limit: int) -> list[str]:
    t = text.strip()
    if len(t) <= limit:
        return [t]
    chunks: list[str] = []
    cur = t
    while len(cur) > limit:
        idx = cur.rfind("\n", 0, limit)
        if idx < 0:
            idx = cur.rfind(" ", 0, limit)
        if idx < 0:
            idx = limit
        chunks.append(cur[:idx].strip())
        cur = cur[idx:].strip()
    if cur:
        chunks.append(cur)
    return chunks


def _extract_prompt(message: discord.Message, prefix: str) -> str:
    content = message.content.strip()
    if content.lower().startswith(prefix.lower()):
        return content[len(prefix) :].strip()
    mention_forms = {f"<@{message.guild.me.id}>", f"<@!{message.guild.me.id}>"} if message.guild and message.guild.me else set()
    for m in mention_forms:
        if content.startswith(m):
            return content[len(m) :].strip()
    return ""


def _retrieve_context(collection: Any, query: str, top_k: int) -> list[dict[str, Any]]:
    res = collection.query(query_texts=[query], n_results=top_k)
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    ids = (res.get("ids") or [[]])[0]
    out: list[dict[str, Any]] = []
    for doc_id, doc_text, meta in zip(ids, docs, metas):
        out.append(
            {
                "doc_id": doc_id,
                "kreia_response": doc_text,
                "persona_tag": (meta or {}).get("persona_tag", "unknown"),
            }
        )
    return out


def _generate_ollama(cfg: BotConfig, system_prompt: str, user_prompt: str) -> str:
    url = f"{cfg.ollama_base_url.rstrip('/')}/api/generate"
    # Rough token budget for short replies (num_predict is in tokens, not chars)
    num_predict = min(300, max(64, int(cfg.response_max_chars * 0.75)))
    payload = {
        "model": cfg.ollama_model,
        "prompt": f"System: {system_prompt}\n\n{user_prompt}",
        "stream": False,
        "options": {"temperature": 0.7, "top_p": 0.9, "num_predict": num_predict},
    }
    # TODO(model-upgrade): Re-tune temperature/top_p and max tokens for Qwen14B if upgraded.
    resp = requests.post(url, json=payload, timeout=cfg.request_timeout_s)
    resp.raise_for_status()
    data = resp.json()
    return str(data.get("response", "")).strip()


def _json_log(event: str, payload: dict[str, Any]) -> None:
    rec = {"event": event, **payload}
    print(json.dumps(rec, ensure_ascii=False))


def _conversation_key(message: discord.Message) -> tuple[int, int, int]:
    guild_id = message.guild.id if message.guild else 0
    return (guild_id, message.channel.id, message.author.id)


def _decay_memory_on_idle(
    entries: deque[dict[str, Any]], idle_seconds: float, decay_interval_seconds: int
) -> int:
    if idle_seconds < decay_interval_seconds:
        return 0
    drops = int(idle_seconds // decay_interval_seconds)
    dropped = 0
    while entries and dropped < drops:
        entries.popleft()
        dropped += 1
    return dropped


def _append_memory(entries: deque[dict[str, Any]], role: str, text: str, ts: float) -> None:
    t = (text or "").strip()
    if not t:
        return
    entries.append({"role": role, "text": t, "ts": ts})


def _serialize_memory(
    entries: deque[dict[str, Any]], max_turns: int, max_chars: int
) -> tuple[str, int, int]:
    if not entries or max_turns <= 0 or max_chars <= 0:
        return "", 0, 0
    max_entries = max_turns * 2
    normalized: list[dict[str, str]] = []
    for item in list(entries)[-max_entries:]:
        role = str(item.get("role", "")).strip().lower()
        text = str(item.get("text", "")).strip()
        if role not in {"user", "assistant"} or not text:
            continue
        normalized.append({"role": role, "text": text})
    if not normalized:
        return "", 0, 0

    header = "Recent dialog (oldest->newest):"
    lines_reversed: list[str] = []
    used_entries = 0
    used_chars = len(header)
    for item in reversed(normalized):
        speaker = "User" if item["role"] == "user" else "Kreia"
        line = f"{speaker}: {item['text']}"
        projected = used_chars + 1 + len(line)
        if projected > max_chars:
            break
        lines_reversed.append(line)
        used_entries += 1
        used_chars = projected

    if not lines_reversed:
        return "", 0, 0
    lines = list(reversed(lines_reversed))
    block = f"{header}\n" + "\n".join(lines)
    return block, used_entries, len(block)


def create_bot(cfg: BotConfig) -> discord.Client:
    intents = discord.Intents.default()
    intents.message_content = True
    client = discord.Client(intents=intents)

    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    chroma_client = chromadb.PersistentClient(path=cfg.chroma_dir)
    collection = chroma_client.get_or_create_collection(
        name=cfg.chroma_collection, embedding_function=embed_fn
    )
    system_prompt = build_kreia_system_prompt()
    conversation_memory: dict[tuple[int, int, int], deque[dict[str, Any]]] = {}
    memory_last_activity: dict[tuple[int, int, int], float] = {}

    @client.event
    async def on_ready() -> None:
        _json_log(
            "bot_ready",
            {
                "user": str(client.user),
                "collection": cfg.chroma_collection,
                "collection_count": collection.count(),
                "model": cfg.ollama_model,
            },
        )

    @client.event
    async def on_message(message: discord.Message) -> None:
        if message.author.bot:
            return
        if cfg.channel_allowlist and message.channel.id not in cfg.channel_allowlist:
            return

        prompt = _extract_prompt(message, cfg.command_prefix)
        mentioned = client.user in message.mentions if client.user else False
        if not prompt and not mentioned:
            return
        if mentioned and not prompt:
            prompt = message.content.replace(f"<@{client.user.id}>", "").replace(f"<@!{client.user.id}>", "").strip()
        if not prompt:
            await message.reply("State your question plainly, and I will answer.")
            return

        start = time.perf_counter()
        now_ts = time.time()
        memory_entries_used = 0
        memory_chars_used = 0
        memory_decayed_entries = 0
        try:
            convo_key = _conversation_key(message)
            mem_entries = conversation_memory.get(convo_key)
            if mem_entries is None:
                mem_entries = deque(maxlen=cfg.memory_turns * 2)
                conversation_memory[convo_key] = mem_entries
            elif mem_entries.maxlen != cfg.memory_turns * 2:
                mem_entries = deque(mem_entries, maxlen=cfg.memory_turns * 2)
                conversation_memory[convo_key] = mem_entries

            if cfg.memory_enabled:
                last_seen = memory_last_activity.get(convo_key)
                if last_seen is not None:
                    idle_seconds = max(0.0, now_ts - last_seen)
                    memory_decayed_entries = _decay_memory_on_idle(
                        mem_entries, idle_seconds, cfg.memory_decay_interval_seconds
                    )

            chunks = _retrieve_context(collection, prompt, cfg.top_k)
            user_prompt = build_user_prompt(prompt, chunks)
            if cfg.memory_enabled:
                try:
                    memory_block, memory_entries_used, memory_chars_used = _serialize_memory(
                        mem_entries, cfg.memory_turns, cfg.memory_max_chars
                    )
                    if memory_block:
                        user_prompt = f"{user_prompt}\n\n{memory_block}"
                except Exception as mem_exc:
                    _json_log(
                        "memory_warning",
                        {
                            "error": str(mem_exc),
                            "channel_id": message.channel.id,
                            "user_id": message.author.id,
                        },
                    )
            if re.search(r"\bAtton\b", prompt, flags=re.IGNORECASE):
                user_prompt = (
                    f"{user_prompt}\n\n"
                    "Style note: when referring to Atton, keep a slightly dismissive tone "
                    "befitting Kreia's view of him, while remaining concise and controlled."
                )
            user_prompt = (
                f"{user_prompt}\n\n"
                f"Keep your answer to at most {cfg.response_max_chars} characters. "
                "Write only complete sentences that fit within that limit."
            )
            response = _generate_ollama(cfg, system_prompt, user_prompt)
            if not response:
                response = "The echoes here are faint. Ask again, with greater clarity."
            response = _apply_name_rules(response)
            response = _truncate_reply(response, cfg.response_max_chars)

            if cfg.memory_enabled:
                _append_memory(mem_entries, "user", prompt, now_ts)
                _append_memory(mem_entries, "assistant", response, now_ts)
            memory_last_activity[convo_key] = now_ts

            latency_ms = int((time.perf_counter() - start) * 1000)
            _json_log(
                "bot_reply",
                {
                    "user_id": message.author.id,
                    "channel_id": message.channel.id,
                    "prompt": prompt,
                    "retrieved_doc_ids": [c["doc_id"] for c in chunks],
                    "latency_ms": latency_ms,
                    "memory_enabled": cfg.memory_enabled,
                    "memory_entries_used": memory_entries_used,
                    "memory_chars_used": memory_chars_used,
                    "memory_decayed_entries": memory_decayed_entries,
                },
            )
            for part in _split_message(response, cfg.max_reply_chars):
                await message.reply(part, mention_author=False)
        except Exception as exc:  # broad catch to keep bot alive
            _json_log(
                "bot_error",
                {
                    "error": str(exc),
                    "prompt": prompt,
                    "memory_enabled": cfg.memory_enabled,
                    "memory_entries_used": memory_entries_used,
                    "memory_chars_used": memory_chars_used,
                    "memory_decayed_entries": memory_decayed_entries,
                },
            )
            await message.reply(
                "The currents are unclear at the moment. Try again shortly.",
                mention_author=False,
            )

    return client


def main() -> int:
    cfg = load_config()
    bot = create_bot(cfg)
    bot.run(cfg.discord_bot_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
