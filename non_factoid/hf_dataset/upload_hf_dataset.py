"""
upload_hf_dataset.py

Uploads the staged Hugging Face dataset folder using `huggingface_hub`.
Authenticates via:
  1. HF_TOKEN environment variable (including `.env` if loaded), or
  2. Cached credentials from `hf auth login`.
Never hardcodes any token.

Defaults to `--dry-run` (prints all files and exact sizes) unless `--upload` is passed.
"""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import HfApi, get_token


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGING_DIR = Path(__file__).resolve().parent / "staging"
DEFAULT_REPO_ID = "UnknownAR/lost-in-the-middle-nonfactoid-rag"


def format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 ** 2:
        return f"{num_bytes / 1024:.2f} KB"
    return f"{num_bytes / (1024 ** 2):.2f} MB"


def collect_staging_files(staging_dir: Path) -> list[Path]:
    return sorted(
        [p for p in staging_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts],
        key=lambda p: p.relative_to(staging_dir).as_posix(),
    )


def resolve_token() -> str | None:
    load_dotenv(REPO_ROOT / ".env", override=False)
    return os.getenv("HF_TOKEN") or get_token()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dry-run or upload HF dataset repo.")
    parser.add_argument("--repo-id", type=str, default=DEFAULT_REPO_ID, help="Target HF dataset repo ID (<user>/<repo>).")
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR, help="Path to staged dataset directory.")
    parser.add_argument("--private", action="store_true", help="Create repo as private (default: public).")
    parser.add_argument("--upload", action="store_true", help="Execute actual upload (default is dry-run only).")
    parser.add_argument("--commit-message", type=str, default="Upload Lost-in-the-Middle Non-Factoid RAG dataset", help="Commit message.")
    args = parser.parse_args()

    staging_dir: Path = args.staging_dir
    if not staging_dir.exists():
        raise SystemExit(f"Staging directory does not exist: {staging_dir}")

    files = collect_staging_files(staging_dir)
    if not files:
        raise SystemExit(f"No files found in staging directory: {staging_dir}")

    total_bytes = sum(p.stat().st_size for p in files)
    print(f"Target Hugging Face Dataset Repo: {args.repo_id} (private={args.private})")
    print(f"Staging Directory: {staging_dir}")
    print("-" * 78)
    print(f"{'Path in Repo':<52} {'Bytes':>12} {'Size':>12}")
    print("-" * 78)
    for fp in files:
        rel = fp.relative_to(staging_dir).as_posix()
        sz = fp.stat().st_size
        print(f"{rel:<52} {sz:>12,} {format_size(sz):>12}")
    print("-" * 78)
    print(f"{'TOTAL (' + str(len(files)) + ' files)':<52} {total_bytes:>12,} {format_size(total_bytes):>12}")

    if not args.upload:
        print("\n[DRY RUN] No files were uploaded and no remote repo was created or modified.")
        return

    token = resolve_token()
    if not token:
        raise SystemExit("No HF token found. Run `hf auth login` or set HF_TOKEN in your environment / .env.")

    api = HfApi(token=token)
    who = api.whoami()
    print(f"\nAuthenticated as: {who.get('name')}")

    api.create_repo(
        repo_id=args.repo_id,
        repo_type="dataset",
        private=args.private,
        exist_ok=True,
    )
    print(f"Uploading folder to https://huggingface.co/datasets/{args.repo_id} ...")
    result = api.upload_folder(
        folder_path=str(staging_dir),
        repo_id=args.repo_id,
        repo_type="dataset",
        commit_message=args.commit_message,
    )
    print(f"Upload complete! Commit URL: {result}")


if __name__ == "__main__":
    main()
