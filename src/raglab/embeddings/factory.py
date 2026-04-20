from __future__ import annotations

from typing import Any, Dict

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings


def create_embeddings(config: Dict[str, Any]) -> Embeddings:
    """
    统一创建 embedding 模型实例。
    当前默认使用 HuggingFace + BAAI/bge-m3（质量优先，多语言表现好）。
    """
    emb_cfg = config.get("embedding", {})
    provider = str(emb_cfg.get("provider", "huggingface")).lower()

    if provider != "huggingface":
        raise ValueError(f"Unsupported embedding provider: {provider}")

    model_name = emb_cfg.get("model_name", "BAAI/bge-m3")
    device = emb_cfg.get("device", "cpu")
    normalize = bool(emb_cfg.get("normalize_embeddings", True))
    batch_size = int(emb_cfg.get("batch_size", 16))

    # 质量优先默认：BAAI/bge-m3（跨语言检索效果较稳）。
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={
            "normalize_embeddings": normalize,
            "batch_size": batch_size,
        },
    )
