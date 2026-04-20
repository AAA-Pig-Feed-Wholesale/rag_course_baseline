from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.evaluation.rag_quality_eval import evaluate_rag_quality
from raglab.utils.io_utils import load_jsonl


def _load_rows(path: Path) -> List[Dict[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
    raise ValueError(f"Unsupported file format: {path}")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG quality: answer quality + retrieval quality + citation/hallucination metrics."
    )
    parser.add_argument("--predictions", required=True, type=str, help="Path to predictions.jsonl/json.")
    parser.add_argument(
        "--gold",
        required=True,
        type=str,
        help=(
            "Path to gold labels (.jsonl/.json). "
            "Each row should include query and optional fields: answer/gold_answer, "
            "gold_evidence_chunk_ids, gold_evidence_keywords."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Output directory. Default: same folder as predictions file.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pred_path = Path(args.predictions).resolve()
    gold_path = Path(args.gold).resolve()

    predictions = _load_rows(pred_path)
    gold_rows = _load_rows(gold_path)
    result = evaluate_rag_quality(predictions, gold_rows)

    out_dir = Path(args.output_dir).resolve() if args.output_dir else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "rag_quality_summary.json"
    per_query_jsonl_path = out_dir / "rag_quality_per_query.jsonl"
    per_query_csv_path = out_dir / "rag_quality_per_query.csv"

    summary_path.write_text(json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    with per_query_jsonl_path.open("w", encoding="utf-8") as f:
        for row in result["per_query"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _write_csv(per_query_csv_path, result["per_query"])

    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Saved summary: {summary_path}")
    print(f"Saved per-query jsonl: {per_query_jsonl_path}")
    print(f"Saved per-query csv: {per_query_csv_path}")


if __name__ == "__main__":
    main()

