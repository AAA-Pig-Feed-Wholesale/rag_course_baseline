from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.config import load_config
from raglab.pipeline.rag_pipeline import RAGPipeline


def _parse_args() -> argparse.Namespace:
    """解析命令行参数（仅保留必要入口参数）。"""
    parser = argparse.ArgumentParser(description="Build and persist retrieval index.")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--override", type=str, nargs="*", default=[])
    parser.add_argument("--retriever", type=str, default="all", choices=["bm25", "dense", "all"])
    parser.add_argument("--force-rebuild", action="store_true")
    return parser.parse_args()


def _build_one(config: dict, retriever_type: str) -> None:
    """
    构建单一检索类型的索引。
    这里显式关闭 generation，避免构建索引时误触发外部 LLM API 调用。
    """
    cfg = copy.deepcopy(config)
    cfg.setdefault("generation", {})["enabled"] = False
    cfg.setdefault("retrieval", {})["type"] = retriever_type
    if retriever_type == "bm25":
        cfg.setdefault("experiment", {})["name"] = "build_index_bm25"
    else:
        cfg.setdefault("experiment", {})["name"] = "build_index_dense"

    pipeline = RAGPipeline(cfg)
    pipeline.prepare()
    print(f"Index ready for retriever={retriever_type}")


def main() -> None:
    """脚本入口：支持 bm25 / dense / all 三种模式。"""
    args = _parse_args()
    config = load_config(ROOT / args.config, [ROOT / item for item in args.override])
    if args.force_rebuild:
        config.setdefault("index", {})["rebuild"] = True

    if args.retriever == "all":
        for retriever_type in ("bm25", "dense"):
            _build_one(config, retriever_type)
    else:
        _build_one(config, args.retriever)


if __name__ == "__main__":
    main()
