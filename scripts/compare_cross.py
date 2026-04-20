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
    """读取 query 列表。"""
    if path.suffix.lower() == ".jsonl":
        return [str(row.get("query", "")) for row in load_jsonl(path) if str(row.get("query", "")).strip()]
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [str(item["query"]) if isinstance(item, dict) else str(item) for item in payload]
    if path.suffix.lower() == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported query file: {path}")


def _parse_list_arg(raw: str) -> List[str]:
    """将逗号分隔参数解析为列表。"""
    if not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_args() -> argparse.Namespace:
    """解析 2x2（或 NxM）交叉实验参数。"""
    parser = argparse.ArgumentParser(
        description="Run full cross experiments: retrievers x generation models."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--queries-file", type=str, default="")
    parser.add_argument(
        "--retrievers",
        type=str,
        default="",
        help="Comma separated retrievers. Example: bm25,dense",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Comma separated model names. Example: qwen-plus,deepseek-v3.2",
    )
    return parser.parse_args()


def main() -> None:
    """交叉实验入口：遍历 retrievers x models 并统一汇总结果。"""
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
    exp_cfg = config.get("experiment", {})

    retrievers = _parse_list_arg(args.retrievers) or exp_cfg.get(
        "cross_retrievers",
        exp_cfg.get("compare_retrievers", ["bm25", "dense"]),
    )
    models = _parse_list_arg(args.models) or exp_cfg.get(
        "cross_generators",
        exp_cfg.get("compare_generators", ["qwen-plus", "deepseek-v3.2"]),
    )
    if not retrievers or not models:
        raise ValueError("retrievers/models list is empty. Please check config or CLI args.")
    base_name = exp_cfg.get("name", "cross_experiment")

    query_file = args.queries_file or exp_cfg.get("queries_file", "")
    if not query_file:
        raise ValueError("Please provide queries file from config or --queries-file.")
    queries = _load_queries((ROOT / query_file).resolve())

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(config.get("paths", {}).get("output_dir", "outputs"))
    summary_csv = output_root / f"compare_cross_{timestamp}.csv"
    summary_jsonl = output_root / f"compare_cross_{timestamp}.jsonl"

    total_runs = len(retrievers) * len(models)
    current_run = 0
    print(f"Start cross run: {len(retrievers)} retrievers x {len(models)} models = {total_runs} experiments")

    for retriever_type in retrievers:
        for model_name in models:
            current_run += 1
            exp_name = f"{base_name}_retr_{retriever_type}_gen_{model_name}"
            cfg = copy.deepcopy(config)
            cfg.setdefault("retrieval", {})["type"] = retriever_type
            cfg.setdefault("generation", {})["model"] = model_name
            cfg.setdefault("experiment", {})["name"] = exp_name

            print(f"[{current_run}/{total_runs}] running {exp_name}")
            pipeline = RAGPipeline(cfg)
            pipeline.prepare()
            records = pipeline.run_queries(queries)

            pred_path = pipeline.logger.output_dir / "predictions.jsonl"
            for rec in records:
                append_jsonl(pred_path, rec)

            success_records = [r for r in records if r.get("run_status") == "success"]
            latency = [float(r.get("latency_sec", 0.0)) for r in records]
            row: Dict[str, object] = {
                "timestamp": datetime.now().isoformat(),
                "experiment_name": exp_name,
                "retriever_type": retriever_type,
                "generation_model": model_name,
                "num_queries": len(records),
                "num_success": len(success_records),
                "avg_latency_sec": round(statistics.mean(latency), 4) if latency else 0.0,
                "log_jsonl": str(pipeline.logger.jsonl_path),
                "summary_csv": str(pipeline.logger.csv_path),
                "predictions_jsonl": str(pred_path),
            }
            append_csv(summary_csv, row, fieldnames=row.keys())
            append_jsonl(summary_jsonl, row)

    print(f"Cross summary csv: {summary_csv}")
    print(f"Cross summary jsonl: {summary_jsonl}")


if __name__ == "__main__":
    main()
