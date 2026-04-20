from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.config import load_config
from raglab.pipeline.rag_pipeline import RAGPipeline
from raglab.utils.io_utils import append_jsonl, load_jsonl


def _load_queries(path: Path) -> List[str]:
    """从 jsonl/json/txt 读取 query 列表。"""
    if not path.exists():
        raise FileNotFoundError(f"Query file not found: {path}")

    if path.suffix.lower() == ".jsonl":
        rows = load_jsonl(path)
        queries: List[str] = []
        for row in rows:
            if isinstance(row, dict) and "query" in row:
                queries.append(str(row["query"]))
            elif isinstance(row, str):
                queries.append(row)
        return queries

    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [str(item["query"]) if isinstance(item, dict) else str(item) for item in payload]
        raise ValueError("JSON query file must be a list.")

    if path.suffix.lower() == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    raise ValueError(f"Unsupported query file type: {path.suffix}")


def _parse_args() -> argparse.Namespace:
    """解析单跑/批跑实验参数。"""
    parser = argparse.ArgumentParser(description="Run a RAG experiment.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Base config path.")
    parser.add_argument(
        "--override",
        type=str,
        nargs="*",
        default=[],
        help="Optional override config path(s), later file has higher priority.",
    )
    parser.add_argument("--query", type=str, default="", help="Single query text.")
    parser.add_argument("--queries-file", type=str, default="", help="Path to batch query file.")
    parser.add_argument("--experiment-name", type=str, default="", help="Override experiment name.")
    return parser.parse_args()


def main() -> None:
    """实验入口：准备 pipeline -> 执行 query -> 落盘预测与日志。"""
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / path for path in args.override])

    if args.experiment_name:
        config.setdefault("experiment", {})["name"] = args.experiment_name

    pipeline = RAGPipeline(config=config)
    pipeline.prepare()

    if args.query:
        queries = [args.query]
    else:
        # 未显式传 --query 时，默认走配置中的批量 query 文件。
        query_file = args.queries_file or config.get("experiment", {}).get("queries_file", "")
        if not query_file:
            raise ValueError("No query provided. Use --query or set experiment.queries_file in config.")
        queries = _load_queries((ROOT / query_file).resolve())

    results = pipeline.run_queries(queries)
    pred_path = pipeline.logger.output_dir / "predictions.jsonl"
    for item in results:
        append_jsonl(pred_path, item)

    success = sum(1 for item in results if item.get("run_status") == "success")
    print(f"Finished {len(results)} queries, success={success}.")
    print(f"Predictions: {pred_path}")
    print(f"Detailed logs: {pipeline.logger.jsonl_path}")
    print(f"Summary CSV: {pipeline.logger.csv_path}")


if __name__ == "__main__":
    main()
