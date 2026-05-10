"""Prepare Prot2Text CSV files restricted to accessions present in PFUD.json.

The Prot2Text-V2 inference dataloader expects CSV files with at least:
AlphaFoldDB, Full Name, taxon, sequence, function.

This script loads the original Prot2Text dataset from either local CSV files or
the Hugging Face Hub, keeps only rows whose AlphaFoldDB accession appears in
PFUD.json, and writes eval/test CSV files following PFUD's split labels.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

import pandas as pd


REQUIRED_COLUMNS = ["AlphaFoldDB", "Full Name", "taxon", "sequence", "function"]


def normalize_accession(value: object) -> str:
    text = str(value).strip()
    prefixes = (
        "afdb_accesion_",
        "afdb_accession_",
        "AF-",
    )
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):]
    if "-F1-model" in text:
        text = text.split("-F1-model", 1)[0]
    return text


def load_pfud_accessions(path: Path) -> Dict[str, str]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)

    accessions: Dict[str, str] = {}
    for row in rows:
        raw_accession = (
            row.get("accesion")
            or row.get("accession")
            or row.get("AlphaFoldDB")
        )
        if raw_accession is None:
            continue
        accession = normalize_accession(raw_accession)
        split = str(row.get("split", "test")).strip().lower()
        if split in {"valid", "validation", "dev"}:
            split = "eval"
        elif split not in {"train", "eval", "test"}:
            split = "test"
        accessions[accession] = split
    return accessions


def read_local_tables(source_dir: Path) -> pd.DataFrame:
    table_paths = sorted(
        path
        for path in source_dir.rglob("*")
        if path.suffix.lower() in {".csv", ".parquet"}
    )
    if not table_paths:
        raise FileNotFoundError(f"No CSV or Parquet files found under {source_dir}")

    frames: List[pd.DataFrame] = []
    for table_path in table_paths:
        if table_path.suffix.lower() == ".csv":
            frame = pd.read_csv(table_path)
        else:
            frame = pd.read_parquet(table_path)
        frame["source_file"] = str(table_path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def read_huggingface_dataset(dataset_name: str) -> pd.DataFrame:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required for Hugging Face download. "
            "Install it with: pip install datasets"
        ) from exc

    dataset = load_dataset(dataset_name)
    frames: List[pd.DataFrame] = []
    for split_name, split in dataset.items():
        frame = split.to_pandas()
        frame["source_split"] = split_name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def validate_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Original Prot2Text data is missing required columns: "
            + ", ".join(missing)
        )


def filter_to_pfud(frame: pd.DataFrame, pfud_splits: Dict[str, str]) -> pd.DataFrame:
    validate_columns(frame)
    pfud_accessions: Set[str] = set(pfud_splits)

    filtered = frame.copy()
    filtered["AlphaFoldDB"] = filtered["AlphaFoldDB"].map(normalize_accession)
    filtered = filtered[filtered["AlphaFoldDB"].isin(pfud_accessions)].copy()
    filtered = filtered.drop_duplicates(subset=["AlphaFoldDB"], keep="first")
    filtered["pfud_split"] = filtered["AlphaFoldDB"].map(pfud_splits)
    return filtered


def write_outputs(frame: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    export_columns = REQUIRED_COLUMNS
    all_path = output_dir / "pfud_all.csv"
    frame[export_columns + ["pfud_split"]].to_csv(all_path, index=False)
    print(f"Wrote {all_path} ({len(frame)} rows)")

    for split in ["train", "eval", "test"]:
        split_frame = frame[frame["pfud_split"] == split]
        if split_frame.empty:
            continue
        split_path = output_dir / f"{split}.csv"
        split_frame[export_columns].to_csv(split_path, index=False)
        print(f"Wrote {split_path} ({len(split_frame)} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pfud-json",
        default=r"D:\baselines\PFUD.json",
        help="Path to PFUD.json.",
    )
    parser.add_argument(
        "--source-dir",
        default="",
        help="Optional local directory containing original Prot2Text CSV files.",
    )
    parser.add_argument(
        "--dataset-name",
        default="habdine/Prot2Text-Data",
        help="Hugging Face dataset name used when --source-dir is not set.",
    )
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Directory where filtered CSV files will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pfud_splits = load_pfud_accessions(Path(args.pfud_json))
    print(f"Loaded {len(pfud_splits)} PFUD accessions")

    if args.source_dir:
        original = read_local_tables(Path(args.source_dir))
    else:
        original = read_huggingface_dataset(args.dataset_name)

    filtered = filter_to_pfud(original, pfud_splits)
    print(f"Matched {len(filtered)} rows from original Prot2Text data")

    missing_count = len(pfud_splits) - len(filtered)
    if missing_count:
        print(f"Warning: {missing_count} PFUD accessions were not found")

    write_outputs(filtered, Path(args.output_dir))


if __name__ == "__main__":
    main()
