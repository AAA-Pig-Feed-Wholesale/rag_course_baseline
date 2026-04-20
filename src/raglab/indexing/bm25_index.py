from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import List

import numpy as np
from rank_bm25 import BM25Okapi
from tqdm.auto import tqdm

from raglab.schemas import ChunkRecord, RetrievedChunk


def simple_tokenize(text: str) -> List[str]:
    """
    轻量中英混合分词：
    - 英文按词切
    - 中文按单字切
    作为课程 baseline 足够稳定，后续可替换为更强 tokenizer。
    """
    return re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())


class BM25Index:
    """BM25 索引封装：负责 build/search/save/load 全流程。"""

    def __init__(self) -> None:
        self.bm25: BM25Okapi | None = None
        self.chunks: List[ChunkRecord] = []

    def build(self, chunks: List[ChunkRecord], show_progress: bool = False) -> None:
        """根据 chunk 语料构建 BM25 倒排统计。"""
        self.chunks = chunks
        iterator = chunks
        if show_progress:
            iterator = tqdm(chunks, desc="BM25 tokenizing", unit="chunk")
        tokenized_corpus = [simple_tokenize(chunk.text) for chunk in iterator]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        """检索 top_k，并返回统一结构（含 chunk/doc/text/metadata）。"""
        if self.bm25 is None:
            raise RuntimeError("BM25 index is not initialized.")
        if top_k <= 0:
            return []

        query_tokens = simple_tokenize(query)
        scores = self.bm25.get_scores(query_tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: List[RetrievedChunk] = []
        for idx in top_indices:
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    score=float(scores[int(idx)]),
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    metadata=chunk.metadata,
                )
            )
        return results

    def save(self, index_dir: Path) -> None:
        """保存 BM25 模型与 chunks 映射（防止索引和原文对应关系丢失）。"""
        index_dir.mkdir(parents=True, exist_ok=True)
        if self.bm25 is None:
            raise RuntimeError("Cannot save uninitialized BM25 index.")

        with (index_dir / "bm25.pkl").open("wb") as f:
            pickle.dump(self.bm25, f)

        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunks:
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: Path) -> "BM25Index":
        """从磁盘恢复 BM25 与 chunk 映射。"""
        obj = cls()
        with (index_dir / "bm25.pkl").open("rb") as f:
            obj.bm25 = pickle.load(f)

        chunks: List[ChunkRecord] = []
        with (index_dir / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunks.append(ChunkRecord.from_dict(json.loads(line)))
        obj.chunks = chunks
        return obj
