"""
TRACE - Stage A: data preparation.

Loads the raw curated events CSV, cleans and validates it, sorts
chronologically, and builds the combined `text` field that the embedding
model will consume. Deliberately dependency-light (pandas only) so this
stage runs anywhere before any embedding backend is chosen.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

RAW_PATH = Path("data/raw/openai_events.csv")
OUT_PATH = Path("data/processed/events_clean.csv")

REQUIRED_COLUMNS = ["date", "title", "description", "source_type"]


def _clean_text(value: str) -> str:
    """Collapse whitespace, strip stray HTML tags and surrounding spaces."""
    if not isinstance(value, str):
        return ""
    value = re.sub(r"<[^>]+>", " ", value)      # strip any HTML
    value = re.sub(r"\s+", " ", value)           # collapse whitespace
    return value.strip()


def build_embedding_text(row: pd.Series) -> str:
    """Combine title, description and category into one embedding input.

    Giving the model the category as light context tends to sharpen the
    semantic grouping between, say, a 'Research' paper and a 'Product' launch
    that share vocabulary.
    """
    return (
        f"Title: {row['title']}\n"
        f"Description: {row['description']}\n"
        f"Category: {row['source_type']}"
    )


def load_and_clean(raw_path: Path = RAW_PATH) -> pd.DataFrame:
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Run data/raw/build_dataset.py first "
            f"(or point RAW_PATH at your own CSV)."
        )

    df = pd.read_csv(raw_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Parse dates; drop anything unparseable rather than guessing.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = int(df["date"].isna().sum())
    if bad_dates:
        print(f"[warn] dropping {bad_dates} row(s) with unparseable dates")
        df = df.dropna(subset=["date"])

    # Clean free-text fields.
    for col in ["title", "description", "source_type"]:
        df[col] = df[col].map(_clean_text)

    # Handle missing descriptions by falling back to the title.
    empty_desc = df["description"].eq("")
    if empty_desc.any():
        print(f"[info] filling {int(empty_desc.sum())} empty description(s) with the title")
        df.loc[empty_desc, "description"] = df.loc[empty_desc, "title"]

    # Derive / repair the year from the parsed date.
    df["year"] = df["date"].dt.year

    # Remove exact duplicates on the semantically meaningful fields.
    before = len(df)
    df = df.drop_duplicates(subset=["date", "title", "description"])
    if len(df) != before:
        print(f"[info] removed {before - len(df)} duplicate row(s)")

    # Sort chronologically and re-issue clean sequential ids.
    df = df.sort_values("date").reset_index(drop=True)
    df["event_id"] = range(1, len(df) + 1)

    # Build the text used for embeddings.
    df["text"] = df.apply(build_embedding_text, axis=1)

    ordered = ["event_id", "date", "year", "title", "description",
               "source", "source_type", "notes", "text"]
    ordered = [c for c in ordered if c in df.columns]
    return df[ordered]


def main() -> None:
    df = load_and_clean()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print("\n=== TRACE preprocessing summary ===")
    print(f"events:        {len(df)}")
    print(f"date range:    {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"years covered: {df['year'].min()}-{df['year'].max()}")
    print("source_type distribution:")
    for stype, count in df["source_type"].value_counts().items():
        print(f"   {stype:<15} {count}")
    print("\nnull check:")
    print(df[["date", "title", "text"]].isna().sum().to_string())
    print(f"\nsaved -> {OUT_PATH}")
    print("\nexample embedding text (event 1):\n")
    print(df.loc[0, "text"])


if __name__ == "__main__":
    main()
