from __future__ import annotations

from typing import Any, List

from raglab.schemas import RetrievedChunk


class Retriever:
    """
    统一检索器：屏蔽 BM25 和 Dense(FAISS) 的调用差异。

    注意：
    - 这里不直接 import BM25Index / FaissIndex，避免在只跑 dense 时
      因未安装 BM25 依赖而在导入阶段报错。
    """

    def __init__(self, retrieval_type: str, bm25_index: Any | None = None, faiss_index: Any | None = None):
        self.retrieval_type = retrieval_type.lower()
        self.bm25_index = bm25_index
        self.faiss_index = faiss_index

        if self.retrieval_type == "bm25" and bm25_index is None:
            raise ValueError("BM25 retriever requires bm25_index.")
        if self.retrieval_type == "dense" and faiss_index is None:
            raise ValueError("Dense retriever requires faiss_index.")

    def retrieve(self, query: str, top_k: int) -> List[RetrievedChunk]:
        if self.retrieval_type == "bm25":
            assert self.bm25_index is not None
            return self.bm25_index.search(query=query, top_k=top_k)
        if self.retrieval_type == "dense":
            assert self.faiss_index is not None
            return self.faiss_index.search(query=query, top_k=top_k)
        raise ValueError(f"Unsupported retrieval type: {self.retrieval_type}")

