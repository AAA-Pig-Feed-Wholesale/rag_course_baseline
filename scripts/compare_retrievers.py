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
    """读取评测 query 列表。"""
    if path.suffix.lower() == ".jsonl":
        return [str(row.get("query", "")) for row in load_jsonl(path) if str(row.get("query", "")).strip()]
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return [str(item["query"]) if isinstance(item, dict) else str(item) for item in payload]
    if path.suffix.lower() == ".txt":
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise ValueError(f"Unsupported query file: {path}")


def _parse_args() -> argparse.Namespace:
    """解析“固定模型、对比检索器”的参数。"""
    parser = argparse.ArgumentParser(description="Compare retrieval methods under the same generation model.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--queries-file", type=str, default="")
    return parser.parse_args()


def main() -> None:
    """
    检索器对比入口：
    - 固定 generation.model
    - 遍历 compare_retrievers
    """
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
    retrievers = config.get("experiment", {}).get("compare_retrievers", ["bm25", "dense"])
    base_name = config.get("experiment", {}).get("name", "compare_retrievers")
    query_file = args.queries_file or config.get("experiment", {}).get("queries_file", "")
    if not query_file:
        raise ValueError("Please provide queries file from config or --queries-file.")
    queries = _load_queries((ROOT / query_file).resolve())

    out_csv = Path(config.get("paths", {}).get("output_dir", "outputs")) / (
        f"compare_retrievers_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    for retriever_type in retrievers:
        cfg = copy.deepcopy(config)
        cfg.setdefault("retrieval", {})["type"] = retriever_type
        cfg.setdefault("experiment", {})["name"] = f"{base_name}_retr_{retriever_type}"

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
            "experiment_name": cfg["experiment"]["name"],
            "retriever_type": retriever_type,
            "generation_model": cfg.get("generation", {}).get("model", ""),
            "num_queries": len(records),
            "num_success": len(success_records),
            "avg_latency_sec": round(statistics.mean(latency), 4) if latency else 0.0,
            "log_jsonl": str(pipeline.logger.jsonl_path),
            "summary_csv": str(pipeline.logger.csv_path),
        }
        append_csv(out_csv, row, fieldnames=row.keys())
        print(f"[{retriever_type}] done: success={len(success_records)}/{len(records)}")

    print(f"Comparison summary: {out_csv}")


if __name__ == "__main__":
    main()
