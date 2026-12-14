"""
verify_hf_dataset.py

Verifies that every dataset config loads via `datasets.load_dataset(...)`
and prints a truncated sample row per config.
Supports verifying either the local staging directory or the remote HF repo ID.
"""

import argparse
import json
from pathlib import Path
from datasets import load_dataset


CONFIGS = [
    "queries",
    "nuggets",
    "nugget_doc_alignment",
    "qrels_map",
    "k20",
    "k40",
    "k60",
]


def truncate_value(val, max_len: int = 120):
    if isinstance(val, str):
        return val if len(val) <= max_len else val[:max_len] + "..."
    if isinstance(val, list):
        if len(val) > 2:
            return [truncate_value(val[0], 80), f"... ({len(val)} items total)"]
        return [truncate_value(x, 80) for x in val]
    if isinstance(val, dict):
        return {k: truncate_value(v, 80) for k, v in val.items()}
    return val


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify load_dataset across all configs.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(Path(__file__).resolve().parent / "staging"),
        help="Local staging dir path or HF repo ID (<username>/<repo>).",
    )
    args = parser.parse_args()

    for cfg in CONFIGS:
        ds = load_dataset(args.dataset, name=cfg, split="train")
        sample = {k: truncate_value(v) for k, v in ds[0].items()}
        print(f"\n=== Config: {cfg} | rows={len(ds):,} | columns={ds.column_names} ===")
        print(json.dumps(sample, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
