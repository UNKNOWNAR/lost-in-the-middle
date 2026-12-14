"""
rebuild_contexts.py

Reconstructs full MS MARCO v2.1 passage titles, text, and prompt strings for
the `k20`, `k40`, and `k60` configs of `UnknownAR/lost-in-the-middle-nonfactoid-rag`.

Why this script exists:
  MS MARCO v2.1 passage text is governed by Microsoft's non-commercial research
  terms ("without extending any license or other intellectual property rights")
  and TREC corpus agreements prohibit third-party text redistribution. The HF
  dataset therefore distributes document IDs (`docid`), rank/position ordering,
  qrels, extracted nuggets, generated answers, and evaluation scores, while
  this script rebuilds the exact prompt contexts locally from a user-acquired
  copy of `bm25.top1000.raggy-dev.jsonl` (from LDI-lab/trec-rag-2024) or the
  MS MARCO v2.1 segmented corpus (`msmarco_v2.1_doc_segmented`).

Usage:
  # Rebuild k=60 contexts from local bm25.top1000.raggy-dev.jsonl
  python rebuild_contexts.py \\
      --source-bm25 path/to/bm25.top1000.raggy-dev.jsonl \\
      --k 60 \\
      --output-dir rebuilt_contexts/k60

  # Or rebuild from MS MARCO v2.1 segmented JSONL / .json.gz directory
  python rebuild_contexts.py \\
      --source-msmarco-dir path/to/msmarco_v2.1_doc_segmented \\
      --k 20 40 60 \\
      --output-dir rebuilt_contexts
"""

import argparse
import gzip
import json
from pathlib import Path
from datasets import load_dataset


DEFAULT_REPO_ID = "UnknownAR/lost-in-the-middle-nonfactoid-rag"


def get_title_and_text(raw_text: str, explicit_title: str | None = None) -> tuple[str, str]:
    """Matches non_factoid/src/04_context_builder.py title extraction exactly."""
    if explicit_title:
        return explicit_title, raw_text

    lines = raw_text.split("\n")
    if lines:
        extracted_title = lines[0].strip()
        if len(extracted_title) < 200:
            remaining_text = "\n".join(lines[1:]).strip()
            if remaining_text:
                return extracted_title, remaining_text
            return extracted_title, raw_text

    return "Unknown Title", raw_text


def format_rendered_context(context_docs: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[Document {d['position']}]\nTitle: {d['title']}\n{d['text']}"
        for d in context_docs
    )


def load_passages_from_bm25(bm25_path: Path, needed_docids: set[str]) -> dict[str, tuple[str, str]]:
    passage_map: dict[str, tuple[str, str]] = {}
    opener = gzip.open if bm25_path.suffix == ".gz" else open
    with opener(bm25_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            candidates = row.get("top1000") or row.get("candidates") or []
            for cand in candidates:
                docid = cand.get("docid")
                if docid not in needed_docids or docid in passage_map:
                    continue
                if "doc" in cand and isinstance(cand["doc"], dict):
                    title = cand["doc"].get("title")
                    text = cand["doc"].get("segment", "")
                else:
                    title = cand.get("title")
                    text = cand.get("text", "")
                passage_map[docid] = get_title_and_text(text, title)
    return passage_map


def load_passages_from_msmarco_dir(msmarco_dir: Path, needed_docids: set[str]) -> dict[str, tuple[str, str]]:
    passage_map: dict[str, tuple[str, str]] = {}
    files = sorted(
        list(msmarco_dir.rglob("*.jsonl"))
        + list(msmarco_dir.rglob("*.json.gz"))
        + list(msmarco_dir.rglob("*.jsonl.gz"))
    )
    for fp in files:
        opener = gzip.open if fp.suffix == ".gz" else open
        with opener(fp, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                docid = rec.get("docid")
                if docid in needed_docids and docid not in passage_map:
                    passage_map[docid] = get_title_and_text(
                        rec.get("segment", rec.get("text", "")),
                        rec.get("title"),
                    )
        if len(passage_map) == len(needed_docids):
            break
    return passage_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild full MS MARCO v2.1 contexts locally.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID, help="HF dataset repo ID or local staging dir.")
    parser.add_argument("--k", type=int, nargs="+", default=[20, 40, 60], choices=[20, 40, 60], help="Context sizes to rebuild.")
    parser.add_argument("--source-bm25", type=Path, default=None, help="Path to local bm25.top1000.raggy-dev.jsonl(.gz).")
    parser.add_argument("--source-msmarco-dir", type=Path, default=None, help="Path to local msmarco_v2.1_doc_segmented files.")
    parser.add_argument("--output-dir", type=Path, default=Path("rebuilt_contexts"), help="Output directory for JSONL files.")
    parser.add_argument("--include-rendered-context", action="store_true", help="Also include pre-formatted rendered_context string.")
    args = parser.parse_args()

    if not args.source_bm25 and not args.source_msmarco_dir:
        raise SystemExit("Provide either --source-bm25 or --source-msmarco-dir.")

    datasets_by_k = {
        k_val: load_dataset(args.repo_id, name=f"k{k_val}", split="train")
        for k_val in args.k
    }

    needed_docids: set[str] = set()
    for ds in datasets_by_k.values():
        for row in ds:
            for doc in row["context_docs"]:
                needed_docids.add(doc["docid"])

    print(f"Collected {len(needed_docids):,} unique docids across k={args.k}.")

    if args.source_bm25:
        passage_map = load_passages_from_bm25(args.source_bm25, needed_docids)
    else:
        passage_map = load_passages_from_msmarco_dir(args.source_msmarco_dir, needed_docids)

    missing = needed_docids - set(passage_map.keys())
    print(f"Resolved {len(passage_map):,}/{len(needed_docids):,} docids (missing={len(missing)}).")

    for k_val, ds in datasets_by_k.items():
        k_dir = args.output_dir / f"k{k_val}"
        k_dir.mkdir(parents=True, exist_ok=True)
        handlers = {c: (k_dir / f"condition_{c}.jsonl").open("w", encoding="utf-8") for c in range(1, 11)}
        try:
            for row in ds:
                rebuilt_docs = []
                for doc in row["context_docs"]:
                    title, text = passage_map.get(doc["docid"], ("MISSING", ""))
                    rebuilt_docs.append({
                        "position": doc["position"],
                        "docid": doc["docid"],
                        "is_golden": doc["is_golden"],
                        "nugget_count": doc["nugget_count"],
                        "title": title,
                        "text": text,
                    })
                out_obj = {
                    "query_id": row["query_id"],
                    "query_text": row["query_text"],
                    "k": row["k"],
                    "condition": row["condition"],
                    "n_golden": row["n_golden"],
                    "n_distractors": row["n_distractors"],
                    "golden_doc_positions": row["golden_doc_positions"],
                    "golden_doc_ids": row["golden_doc_ids"],
                    "context_docs": rebuilt_docs,
                }
                if args.include_rendered_context:
                    out_obj["rendered_context"] = format_rendered_context(rebuilt_docs)
                handlers[int(row["condition"])].write(json.dumps(out_obj, ensure_ascii=False) + "\n")
        finally:
            for fh in handlers.values():
                fh.close()
        print(f"Rebuilt k={k_val} into {k_dir}")


if __name__ == "__main__":
    main()
