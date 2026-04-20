from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.config import load_config
from raglab.pipeline.rag_pipeline import RAGPipeline
from raglab.utils.io_utils import append_csv, append_jsonl, load_jsonl


def _load_queries(path: Path) -> List[str]:
    if path.suffix.lower() == ".jsonl":
        return [str(row.get("query", "")) for row in load_jsonl(path) if str(row.get("query", "")).strip()]
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [str(item["query"]) if isinstance(item, dict) else str(item) for item in payload]
    if path.suffix.lower() == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported query file: {path}")


def _parse_list_arg(raw: str) -> List[str]:
    if not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare zero-shot vs instruction-tuned model groups under the same retrieval settings."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--queries-file", type=str, default="")
    parser.add_argument(
        "--zero-shot-models",
        type=str,
        default="",
        help="Comma separated zero-shot model names.",
    )
    parser.add_argument(
        "--instruction-models",
        type=str,
        default="",
        help="Comma separated instruction-tuned model names.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
    exp_cfg = config.get("experiment", {})

    zero_shot_models = _parse_list_arg(args.zero_shot_models) or exp_cfg.get("zero_shot_models", [])
    instruction_models = _parse_list_arg(args.instruction_models) or exp_cfg.get("instruction_tuned_models", [])

    groups: Dict[str, List[str]] = {
        "zero_shot": [m for m in zero_shot_models if m],
        "instruction_tuned": [m for m in instruction_models if m],
    }
    groups = {g: ms for g, ms in groups.items() if ms}
    if not groups:
        raise ValueError("No model groups provided. Set experiment.zero_shot_models / instruction_tuned_models.")

    query_file = args.queries_file or exp_cfg.get("queries_file", "")
    if not query_file:
        raise ValueError("Please provide queries file from config or --queries-file.")
    queries = _load_queries((ROOT / query_file).resolve())

    base_name = exp_cfg.get("name", "compare_model_groups")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(config.get("paths", {}).get("output_dir", "outputs"))
    summary_csv = output_root / f"compare_model_groups_{timestamp}.csv"
    summary_jsonl = output_root / f"compare_model_groups_{timestamp}.jsonl"

    total_runs = sum(len(v) for v in groups.values())
    idx = 0
    for group_name, models in groups.items():
        for model_name in models:
            idx += 1
            exp_name = f"{base_name}_{group_name}_{model_name}"
            cfg = copy.deepcopy(config)
            cfg.setdefault("generation", {})["model"] = model_name
            cfg.setdefault("experiment", {})["name"] = exp_name

            print(f"[{idx}/{total_runs}] {group_name} -> {model_name}")
            pipeline = RAGPipeline(cfg)
            pipeline.prepare()
            records = pipeline.run_queries(queries)

            pred_path = pipeline.logger.output_dir / "predictions.jsonl"
            for rec in records:
                append_jsonl(pred_path, rec)

            success_records = [r for r in records if r.get("run_status") == "success"]
            latencies = [float(r.get("latency_sec", 0.0)) for r in records]
            row: Dict[str, object] = {
                "timestamp": datetime.now().isoformat(),
                "group_name": group_name,
                "model_name": model_name,
                "experiment_name": exp_name,
                "retriever_type": cfg.get("retrieval", {}).get("type", ""),
                "num_queries": len(records),
                "num_success": len(success_records),
                "avg_latency_sec": round(statistics.mean(latencies), 4) if latencies else 0.0,
                "log_jsonl": str(pipeline.logger.jsonl_path),
                "summary_csv": str(pipeline.logger.csv_path),
                "predictions_jsonl": str(pred_path),
            }
            append_csv(summary_csv, row, fieldnames=row.keys())
            append_jsonl(summary_jsonl, row)

    print(f"Saved summary csv: {summary_csv}")
    print(f"Saved summary jsonl: {summary_jsonl}")


if __name__ == "__main__":
    main()

