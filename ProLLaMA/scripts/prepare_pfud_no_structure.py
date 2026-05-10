"""Convert PFUD_no_structure.json to ProLLaMA instruction-tuning format.

The source file is already close to Alpaca format, but its prompts often still
mention "structure" even though the structure field has been removed.  This
script extracts only the protein sequence and writes a clean downstream task:

    instruction: [Describe function]
    input:       Seq=<...>
    output:      <function description>

The ProLLaMA instruction_tune.py script trains on every JSON file in
--dataset_dir, so write train and evaluation files to separate directories if
you do not want evaluation data included in training.
"""

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


SEQUENCE_RE = re.compile(
    r"<\s*protein sequence\s*>(.*?)</\s*protein sequence\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)


def extract_sequence(text: str) -> Optional[str]:
    match = SEQUENCE_RE.search(text or "")
    if not match:
        return None
    return "".join(match.group(1).split())


def normalize_accession(value: object) -> str:
    text = str(value).strip()
    for prefix in ("afdb_accesion_", "afdb_accession_"):
        if text.startswith(prefix):
            return text[len(prefix):]
    return text


def convert_row(row: Dict[str, object], instruction: str) -> Optional[Dict[str, str]]:
    sequence = extract_sequence(str(row.get("input", "")))
    output = str(row.get("output", "")).strip()
    if not sequence or not output:
        return None
    return {
        "instruction": instruction,
        "input": f"Seq=<{sequence}>",
        "output": output,
        "accession": normalize_accession(row.get("accesion") or row.get("accession")),
    }


def write_json(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    print(f"Wrote {path} ({len(rows)} rows)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=r"D:\baselines\PFUD_no_structure.json")
    parser.add_argument("--output-dir", default="instruction_tuning_dataset_pfud")
    parser.add_argument("--instruction", default="[Describe function]")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-size", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--keep-accession",
        action="store_true",
        help="Keep accession in output JSON. Disable for strict 3-field Alpaca format.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.input).open("r", encoding="utf-8") as handle:
        source_rows = json.load(handle)

    converted: List[Dict[str, str]] = []
    skipped = 0
    for row in source_rows:
        item = convert_row(row, args.instruction)
        if item is None:
            skipped += 1
            continue
        if not args.keep_accession:
            item.pop("accession", None)
        converted.append(item)
        if args.limit is not None and len(converted) >= args.limit:
            break

    random.Random(args.seed).shuffle(converted)
    eval_size = min(args.eval_size, max(0, len(converted) // 20))
    eval_rows = converted[:eval_size]
    train_rows = converted[eval_size:]

    output_dir = Path(args.output_dir)
    write_json(output_dir / "train" / "pfud_train.json", train_rows)
    write_json(output_dir / "eval" / "pfud_eval.json", eval_rows)
    print(f"Skipped rows without sequence/output: {skipped}")


if __name__ == "__main__":
    main()
