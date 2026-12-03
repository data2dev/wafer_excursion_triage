"""Download WM-811K and print a short summary.

Usage:
    export KAGGLE_API_TOKEN=...   # optional; the dataset is public
    python scripts/download_data.py [--dest data/raw] [--summary]
"""

from __future__ import annotations

import argparse
import os
import sys

from wafer_triage import data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default="data/raw", help="where to link LSWMD.pkl")
    parser.add_argument("--summary", action="store_true", help="load and summarize")
    args = parser.parse_args()

    if not os.environ.get("KAGGLE_API_TOKEN"):
        # WM-811K is public and downloads anonymously; the token only helps with rate limits.
        print("Note: KAGGLE_API_TOKEN is not set; downloading anonymously.", file=sys.stderr)

    path = data.download(args.dest)
    print(f"Dataset ready: {path}")

    if args.summary:
        df = data.load(path)
        n_labeled = int(df["labeled"].sum())
        n_lots = df["lot"].nunique()
        print(f"Wafers: {len(df):,}  |  labeled: {n_labeled:,}  |  lots: {n_lots:,}")
        print("\nFailure type counts (labeled only):")
        print(df.loc[df["labeled"], "failure_type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
