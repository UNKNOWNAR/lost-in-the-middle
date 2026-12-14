"""
build_hf_dataset.py

Converts non_factoid/data/processed/ into a clean, schema-consistent,
Parquet-backed Hugging Face dataset staging directory without modifying any
original repository files.

Licensing compliance:
  Raw MS MARCO v2.1 passage text/titles are omitted from `contexts` and
  `per_query_passages.json` is not redistributed. Document IDs, ranks,
  positions, qrels, extracted nuggets, alignments, Qwen 2.5 7B generated
  answers, and LLM-as-a-judge evaluations are included alongside
  `scripts/rebuild_contexts.py`.
"""

import argparse
import json
import shutil
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq


REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "non_factoid" / "data" / "processed"
DEFAULT_STAGING_DIR = Path(__file__).resolve().parent / "staging"

DEGENERATE_QIDS = {
    "2001908", "2003157", "2003976", "2026150", "2027130", "2027497",
    "2033470", "2034676", "2040352", "2044323", "2046027", "2051782",
    "3010623", "3100188", "3100292", "421946", "818583",
}
SAFETY_BLOCKED_QIDS = {"2001010", "2005952"}

K_VALUES = [20, 40, 60]  # k80 and k100 skipped (0 evaluation files)


def is_clean_100(qid: str) -> bool:
    return qid not in DEGENERATE_QIDS and qid not in SAFETY_BLOCKED_QIDS


def get_exclusion_reason(qid: str) -> str:
    if qid in DEGENERATE_QIDS:
        return "degenerate_qwen_k60"
    if qid in SAFETY_BLOCKED_QIDS:
        return "safety_blocked_eval"
    return "valid"


def is_answer_degenerate(answer: str) -> bool:
    s = (answer or "").strip()
    if not s:
        return False
    return len(set(s[:50])) <= 3 or ("!" * 10) in s


def write_parquet(table: pa.Table, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="zstd")


def build_queries_table(
    queries: dict,
    per_query_passages: dict,
    nuggets: dict,
) -> pa.Table:
    rows = []
    for qid, qtext in queries.items():
        pqp = per_query_passages[qid]
        nug = nuggets[qid]
        rows.append({
            "query_id": str(qid),
            "query_text": qtext,
            "is_clean_100": is_clean_100(str(qid)),
            "exclusion_reason": get_exclusion_reason(str(qid)),
            "n_golden_pool": int(pqp["n_golden"]),
            "n_distractor_pool": int(pqp["n_distractors"]),
            "n_total_nuggets": int(nug["total_count"]),
            "n_vital_nuggets": int(nug["vital_count"]),
            "n_okay_nuggets": int(nug["okay_count"]),
        })

    schema = pa.schema([
        ("query_id", pa.string()),
        ("query_text", pa.string()),
        ("is_clean_100", pa.bool_()),
        ("exclusion_reason", pa.string()),
        ("n_golden_pool", pa.int64()),
        ("n_distractor_pool", pa.int64()),
        ("n_total_nuggets", pa.int64()),
        ("n_vital_nuggets", pa.int64()),
        ("n_okay_nuggets", pa.int64()),
    ])
    return pa.Table.from_pylist(rows, schema=schema)


def build_nuggets_table(nuggets: dict, alignment: dict) -> pa.Table:
    rows = []
    for qid, ninfo in nuggets.items():
        align_sources = alignment.get(qid, {}).get("nugget_sources", {})
        for item in ninfo["all_nuggets"]:
            nid_str = str(item["id"])
            src = align_sources.get(nid_str, {})
            rows.append({
                "query_id": str(qid),
                "query_text": ninfo["query_text"],
                "nugget_id": int(item["id"]),
                "text": item["text"],
                "vitality": item["vitality"],
                "is_clean_100": is_clean_100(str(qid)),
                "n_source_docs_used": int(ninfo["n_source_docs_used"]),
                "n_qrel3_used": int(ninfo["n_qrel3_used"]),
                "n_qrel2_used": int(ninfo["n_qrel2_used"]),
                "aligned_docid": src.get("docid"),
                "alignment_similarity": float(src["similarity"]) if "similarity" in src else None,
            })

    schema = pa.schema([
        ("query_id", pa.string()),
        ("query_text", pa.string()),
        ("nugget_id", pa.int64()),
        ("text", pa.string()),
        ("vitality", pa.string()),
        ("is_clean_100", pa.bool_()),
        ("n_source_docs_used", pa.int64()),
        ("n_qrel3_used", pa.int64()),
        ("n_qrel2_used", pa.int64()),
        ("aligned_docid", pa.string()),
        ("alignment_similarity", pa.float64()),
    ])
    return pa.Table.from_pylist(rows, schema=schema)


def build_alignment_table(alignment: dict, per_query_passages: dict) -> pa.Table:
    rows = []
    for qid, ainfo in alignment.items():
        golden_lookup = {
            p["docid"]: p
            for p in per_query_passages[qid]["golden_passages"]
        }
        ranked_docs = ainfo["golden_docs_ranked_by_concentration"]
        doc_counts = ainfo["doc_nugget_counts"]

        doc_rankings = []
        for rank_idx, docid in enumerate(ranked_docs, start=1):
            meta = golden_lookup.get(docid, {})
            doc_rankings.append({
                "docid": docid,
                "nugget_count": int(doc_counts.get(docid, 0)),
                "concentration_rank": rank_idx,
                "qrel": int(meta["qrel"]) if meta.get("qrel") is not None else None,
                "bm25_rank": int(meta["bm25_rank"]) if meta.get("bm25_rank") is not None else None,
                "bm25_score": float(meta["bm25_score"]) if meta.get("bm25_score") is not None else None,
            })

        nugget_sources = [
            {
                "nugget_id": int(nid),
                "docid": s["docid"],
                "similarity": float(s["similarity"]),
            }
            for nid, s in sorted(ainfo["nugget_sources"].items(), key=lambda kv: int(kv[0]))
        ]

        rows.append({
            "query_id": str(qid),
            "is_clean_100": is_clean_100(str(qid)),
            "n_nuggets": len(nugget_sources),
            "n_golden_docs": len(ranked_docs),
            "golden_docs_ranked_by_concentration": ranked_docs,
            "doc_rankings": doc_rankings,
            "nugget_sources": nugget_sources,
        })

    schema = pa.schema([
        ("query_id", pa.string()),
        ("is_clean_100", pa.bool_()),
        ("n_nuggets", pa.int64()),
        ("n_golden_docs", pa.int64()),
        ("golden_docs_ranked_by_concentration", pa.list_(pa.string())),
        ("doc_rankings", pa.list_(pa.struct([
            ("docid", pa.string()),
            ("nugget_count", pa.int64()),
            ("concentration_rank", pa.int64()),
            ("qrel", pa.int64()),
            ("bm25_rank", pa.int64()),
            ("bm25_score", pa.float64()),
        ]))),
        ("nugget_sources", pa.list_(pa.struct([
            ("nugget_id", pa.int64()),
            ("docid", pa.string()),
            ("similarity", pa.float64()),
        ]))),
    ])
    return pa.Table.from_pylist(rows, schema=schema)


def build_qrels_table(qrels_map: dict, queries: dict) -> pa.Table:
    rows = []
    kept_qids = set(queries.keys())
    for qid, docs in qrels_map.items():
        qid_str = str(qid)
        in_119 = qid_str in kept_qids
        clean_flag = in_119 and is_clean_100(qid_str)
        for docid, grade in docs.items():
            rows.append({
                "query_id": qid_str,
                "docid": docid,
                "qrel": int(grade),
                "in_filtered_119": in_119,
                "is_clean_100": clean_flag,
            })

    schema = pa.schema([
        ("query_id", pa.string()),
        ("docid", pa.string()),
        ("qrel", pa.int64()),
        ("in_filtered_119", pa.bool_()),
        ("is_clean_100", pa.bool_()),
    ])
    return pa.Table.from_pylist(rows, schema=schema)


def build_k_table(k: int) -> pa.Table:
    rows = []
    nugget_judge = (
        "gemma-4-31b-it (with llama-3.3-70b-versatile fallback for 34 safety-blocked queries)"
        if k == 60
        else "gemma-4-31b-it"
    )

    for cond in range(1, 11):
        ctx_path = PROCESSED_DIR / "contexts" / f"k{k}" / f"condition_{cond}.jsonl"
        ans_path = PROCESSED_DIR / "generated_answers" / f"k={k}" / f"k{k}_{cond}.jsonl"
        eval_path = PROCESSED_DIR / "evaluations" / f"k{k}_{cond}_eval.json"
        supp_path = PROCESSED_DIR / "evaluations" / f"k{k}_{cond}_support_eval.json"

        ctx_rows = [json.loads(l) for l in ctx_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        ans_by_qid = {
            str(d["query_id"]): d
            for d in (json.loads(l) for l in ans_path.read_text(encoding="utf-8").splitlines() if l.strip())
        }
        nug_eval = json.loads(eval_path.read_text(encoding="utf-8"))
        supp_eval = json.loads(supp_path.read_text(encoding="utf-8")) if supp_path.exists() else {}

        for crow in ctx_rows:
            qid = str(crow["query_id"])
            arow = ans_by_qid[qid]
            nrow = nug_eval[qid]
            srow = supp_eval.get(qid)

            ans_text = (arow.get("qwen_answer") or "").strip()
            context_docs_ids_only = [
                {
                    "position": int(d["position"]),
                    "docid": d["docid"],
                    "is_golden": bool(d["is_golden"]),
                    "nugget_count": int(d["nugget_count"]),
                }
                for d in crow["context_docs"]
            ]

            nugget_results = [
                {
                    "id": int(nr["id"]),
                    "text": nr["text"],
                    "vitality": nr["vitality"],
                    "covered": bool(nr["covered"]),
                }
                for nr in nrow["nugget_results"]
            ]

            statements = None
            if srow is not None:
                statements = [
                    {
                        "text": st["text"],
                        "support_level": st["support_level"],
                    }
                    for st in srow["statements"]
                ]

            rows.append({
                "query_id": qid,
                "query_text": crow["query_text"],
                "k": int(crow["k"]),
                "condition": int(crow["condition"]),
                "is_clean_100": is_clean_100(qid),
                "exclusion_reason": get_exclusion_reason(qid),
                "n_golden": int(crow["n_golden"]),
                "n_distractors": int(crow["n_distractors"]),
                "golden_doc_positions": [int(p) for p in crow["golden_doc_positions"]],
                "golden_doc_ids": list(crow["golden_doc_ids"]),
                "context_docs": context_docs_ids_only,
                "generator_model": "Qwen/Qwen2.5-7B-Instruct",
                "qwen_answer": ans_text,
                "answer_word_count": len(ans_text.split()) if ans_text else 0,
                "is_empty_answer": not bool(ans_text),
                "is_degenerate_answer": is_answer_degenerate(ans_text),
                "nugget_eval_model": nugget_judge,
                "total_vital": int(nrow["total_vital"]),
                "covered_vital": int(nrow["covered_vital"]),
                "vital_recall": float(nrow["vital_recall"]),
                "total_okay": int(nrow["total_okay"]),
                "covered_okay": int(nrow["covered_okay"]),
                "okay_recall": float(nrow["okay_recall"]),
                "nugget_results": nugget_results,
                "has_support_eval": srow is not None,
                "support_eval_model": "gemma-4-26b-a4b-it" if srow is not None else None,
                "fully_supported": int(srow["fully_supported"]) if srow is not None else None,
                "partially_supported": int(srow["partially_supported"]) if srow is not None else None,
                "unsupported": int(srow["unsupported"]) if srow is not None else None,
                "total_statements": int(srow["total_statements"]) if srow is not None else None,
                "support_score": float(srow["support_score"]) if srow is not None else None,
                "statements": statements,
            })

    schema = pa.schema([
        ("query_id", pa.string()),
        ("query_text", pa.string()),
        ("k", pa.int64()),
        ("condition", pa.int64()),
        ("is_clean_100", pa.bool_()),
        ("exclusion_reason", pa.string()),
        ("n_golden", pa.int64()),
        ("n_distractors", pa.int64()),
        ("golden_doc_positions", pa.list_(pa.int64())),
        ("golden_doc_ids", pa.list_(pa.string())),
        ("context_docs", pa.list_(pa.struct([
            ("position", pa.int64()),
            ("docid", pa.string()),
            ("is_golden", pa.bool_()),
            ("nugget_count", pa.int64()),
        ]))),
        ("generator_model", pa.string()),
        ("qwen_answer", pa.string()),
        ("answer_word_count", pa.int64()),
        ("is_empty_answer", pa.bool_()),
        ("is_degenerate_answer", pa.bool_()),
        ("nugget_eval_model", pa.string()),
        ("total_vital", pa.int64()),
        ("covered_vital", pa.int64()),
        ("vital_recall", pa.float64()),
        ("total_okay", pa.int64()),
        ("covered_okay", pa.int64()),
        ("okay_recall", pa.float64()),
        ("nugget_results", pa.list_(pa.struct([
            ("id", pa.int64()),
            ("text", pa.string()),
            ("vitality", pa.string()),
            ("covered", pa.bool_()),
        ]))),
        ("has_support_eval", pa.bool_()),
        ("support_eval_model", pa.string()),
        ("fully_supported", pa.int64()),
        ("partially_supported", pa.int64()),
        ("unsupported", pa.int64()),
        ("total_statements", pa.int64()),
        ("support_score", pa.float64()),
        ("statements", pa.list_(pa.struct([
            ("text", pa.string()),
            ("support_level", pa.string()),
        ]))),
    ])
    return pa.Table.from_pylist(rows, schema=schema)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build HF Parquet staging dataset.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_STAGING_DIR,
        help="Staging directory to write Parquet files.",
    )
    args = parser.parse_args()
    out_dir: Path = args.output_dir

    queries = json.loads((PROCESSED_DIR / "queries.json").read_text(encoding="utf-8"))
    nuggets = json.loads((PROCESSED_DIR / "nuggets.json").read_text(encoding="utf-8"))
    alignment = json.loads((PROCESSED_DIR / "nugget_doc_alignment.json").read_text(encoding="utf-8"))
    qrels_map = json.loads((PROCESSED_DIR / "qrels_map.json").read_text(encoding="utf-8"))
    per_query_passages = json.loads((PROCESSED_DIR / "per_query_passages.json").read_text(encoding="utf-8"))

    tables = {
        "queries": build_queries_table(queries, per_query_passages, nuggets),
        "nuggets": build_nuggets_table(nuggets, alignment),
        "nugget_doc_alignment": build_alignment_table(alignment, per_query_passages),
        "qrels_map": build_qrels_table(qrels_map, queries),
    }
    for k in K_VALUES:
        tables[f"k{k}"] = build_k_table(k)

    # Verify k20/k40/k60 schemas are identical
    assert tables["k20"].schema.equals(tables["k40"].schema)
    assert tables["k40"].schema.equals(tables["k60"].schema)

    for cfg_name, tbl in tables.items():
        out_file = out_dir / "data" / cfg_name / "train-00000-of-00001.parquet"
        write_parquet(tbl, out_file)
        print(f"Wrote {cfg_name}: {tbl.num_rows} rows -> {out_file} ({out_file.stat().st_size:,} bytes)")

    rebuild_src = Path(__file__).resolve().parent / "rebuild_contexts.py"
    if rebuild_src.exists():
        rebuild_dst = out_dir / "scripts" / "rebuild_contexts.py"
        rebuild_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rebuild_src, rebuild_dst)
        print(f"Copied {rebuild_src.name} -> {rebuild_dst}")


if __name__ == "__main__":
    main()
