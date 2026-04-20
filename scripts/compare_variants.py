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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare vanilla RAG vs advanced generation variants.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--queries-file", type=str, default="")
    parser.add_argument(
        "--variants",
        type=str,
        default="",
        help="Comma separated variants. Example: vanilla,self_rag_lite",
    )
    return parser.parse_args()


def _parse_variants(raw: str) -> List[str]:
    if not raw.strip():
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def main() -> None:
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
    exp_cfg = config.get("experiment", {})
    variants = _parse_variants(args.variants) or exp_cfg.get("compare_variants", ["vanilla", "self_rag_lite"])
    if not variants:
        raise ValueError("No variants found. Set experiment.compare_variants or --variants.")

    query_file = args.queries_file or exp_cfg.get("queries_file", "")
    if not query_file:
        raise ValueError("Please provide queries file from config or --queries-file.")
    queries = _load_queries((ROOT / query_file).resolve())

    base_name = exp_cfg.get("name", "compare_variants")
    out_csv = Path(config.get("paths", {}).get("output_dir", "outputs")) / (
        f"compare_variants_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )

    for variant in variants:
        cfg = copy.deepcopy(config)
        cfg.setdefault("generation", {})["variant"] = variant
        cfg.setdefault("experiment", {})["name"] = f"{base_name}_variant_{variant}"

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
            "generation_variant": variant,
            "retriever_type": cfg.get("retrieval", {}).get("type", ""),
            "generation_model": cfg.get("generation", {}).get("model", ""),
            "num_queries": len(records),
            "num_success": len(success_records),
            "avg_latency_sec": round(statistics.mean(latency), 4) if latency else 0.0,
            "log_jsonl": str(pipeline.logger.jsonl_path),
            "summary_csv": str(pipeline.logger.csv_path),
            "predictions_jsonl": str(pred_path),
        }
        append_csv(out_csv, row, fieldnames=row.keys())
        print(f"[{variant}] done: success={len(success_records)}/{len(records)}")

    print(f"Comparison summary: {out_csv}")


if __name__ == "__main__":
    main()

