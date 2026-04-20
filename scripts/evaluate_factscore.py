from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.config import load_config
from raglab.evaluation.factscore_lite import evaluate_factscore_lite
from raglab.generation.providers import create_generator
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
        for row in rows:
            clean_row: Dict[str, Any] = {}
            for k, v in row.items():
                if isinstance(v, (dict, list)):
                    clean_row[k] = json.dumps(v, ensure_ascii=False)
                else:
                    clean_row[k] = v
            writer.writerow(clean_row)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute FactScore-style factuality metrics for RAG outputs."
    )
    parser.add_argument("--predictions", required=True, type=str, help="Path to predictions.jsonl/json.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--method", type=str, default="lexical", choices=["lexical", "llm"])
    parser.add_argument("--judge-model", type=str, default="", help="Optional override for LLM judge model.")
    parser.add_argument("--lexical-threshold", type=float, default=0.55)
    parser.add_argument("--top-n-evidence", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pred_path = Path(args.predictions).resolve()
    records = _load_rows(pred_path)

    judge = None
    if args.method == "llm":
        config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
        if args.judge_model:
            config = copy.deepcopy(config)
            config.setdefault("generation", {})["model"] = args.judge_model
        judge = create_generator(config)

    result = evaluate_factscore_lite(
        records=records,
        method=args.method,
        lexical_threshold=float(args.lexical_threshold),
        top_n_evidence=int(args.top_n_evidence),
        judge=judge,
    )

    out_dir = Path(args.output_dir).resolve() if args.output_dir else pred_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = out_dir / "factscore_lite_summary.json"
    per_query_jsonl_path = out_dir / "factscore_lite_per_query.jsonl"
    per_query_csv_path = out_dir / "factscore_lite_per_query.csv"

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

