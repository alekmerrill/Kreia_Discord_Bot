"""Build a persistent Chroma index from rag_dataset/documents.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

DEFAULT_DOCS = Path(__file__).resolve().parent / "rag_dataset" / "documents.jsonl"
DEFAULT_CHROMA_DIR = Path(__file__).resolve().parent / ".chroma"
DEFAULT_COLLECTION = "kreia_docs"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _chunks(seq: list[Any], size: int) -> list[list[Any]]:
    return [seq[i : i + size] for i in range(0, len(seq), size)]


def build_index(docs_path: Path, chroma_dir: Path, collection_name: str) -> dict[str, Any]:
    records = _read_jsonl(docs_path)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict[str, Any]] = []
    for r in records:
        doc_id = str(r.get("doc_id", "")).strip()
        text = str(r.get("kreia_response", "")).strip()
        if not doc_id or not text:
            continue
        ids.append(doc_id)
        documents.append(text)
        metadatas.append(
            {
                "doc_id": doc_id,
                "dialogue": str(r.get("dialogue", "")),
                "persona_tag": str(r.get("persona_tag", "unknown")),
                "style_markers": ",".join(r.get("style_markers", [])),
                "source": str(r.get("source", "")),
            }
        )

    existing = set(collection.get(include=[], limit=100000).get("ids", []))
    filtered = [
        (i, d, m) for i, d, m in zip(ids, documents, metadatas) if i not in existing
    ]
    added = 0
    for batch in _chunks(filtered, 128):
        b_ids = [x[0] for x in batch]
        b_docs = [x[1] for x in batch]
        b_meta = [x[2] for x in batch]
        collection.add(ids=b_ids, documents=b_docs, metadatas=b_meta)
        added += len(b_ids)

    count = collection.count()
    return {"input_records": len(records), "added": added, "collection_count": count}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Chroma index for Kreia RAG docs")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.docs.exists():
        raise FileNotFoundError(f"documents.jsonl not found: {args.docs}")
    stats = build_index(args.docs, args.chroma_dir, args.collection)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
