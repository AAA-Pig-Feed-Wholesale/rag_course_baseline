from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from tqdm.auto import tqdm

from raglab.schemas import ChunkRecord, RetrievedChunk


class FaissIndex:
    """FAISS 向量索引封装：支持构建、检索、持久化、加载。"""

    def __init__(self, embeddings: Embeddings):
        self.embeddings = embeddings
        self.vectorstore: FAISS | None = None
        self.chunk_store: Dict[str, ChunkRecord] = {}

    def build(
        self,
        chunks: List[ChunkRecord],
        show_progress: bool = False,
        embedding_batch_size: int = 32,
    ) -> None:
        """
        根据 chunks 建立向量库，并同时维护 chunk_id -> chunk 的映射表。

        为了显示“embedding 进度条”，这里采用手动分 batch 编码，再构建 FAISS。
        """
        if not chunks:
            raise ValueError("Cannot build FAISS index from empty chunks.")

        if embedding_batch_size <= 0:
            embedding_batch_size = 32

        ids = [chunk.chunk_id for chunk in chunks]
        texts = [chunk.text for chunk in chunks]
        metadatas = []
        for chunk in chunks:
            metadata = dict(chunk.metadata)
            metadata["chunk_id"] = chunk.chunk_id
            metadata["doc_id"] = chunk.doc_id
            metadatas.append(metadata)

        embeddings: List[List[float]] = []
        batch_starts = range(0, len(texts), embedding_batch_size)
        iterator = batch_starts
        if show_progress:
            iterator = tqdm(batch_starts, desc="Embedding chunks", unit="batch")

        for start in iterator:
            end = min(start + embedding_batch_size, len(texts))
            batch_texts = texts[start:end]
            batch_vectors = self.embeddings.embed_documents(batch_texts)
            embeddings.extend(batch_vectors)

        text_embeddings = list(zip(texts, embeddings))
        self.vectorstore = FAISS.from_embeddings(
            text_embeddings=text_embeddings,
            embedding=self.embeddings,
            metadatas=metadatas,
            ids=ids,
        )
        self.chunk_store = {chunk.chunk_id: chunk for chunk in chunks}

    def search(self, query: str, top_k: int) -> List[RetrievedChunk]:
        """执行语义检索；返回分值统一转换为“越大越相关”的方向。"""
        if self.vectorstore is None:
            raise RuntimeError("FAISS index is not initialized.")
        if top_k <= 0:
            return []

        # similarity_search_with_score 返回的是距离（越小越相似）。
        # 为了与 BM25 一致，这里取负值作为 score（越大越好）。
        raw = self.vectorstore.similarity_search_with_score(query, k=top_k)
        results: List[RetrievedChunk] = []
        for doc, distance in raw:
            chunk_id = str(doc.metadata.get("chunk_id", "unknown_chunk"))
            doc_id = str(doc.metadata.get("doc_id", "unknown_doc"))
            base_chunk = self.chunk_store.get(chunk_id)
            text = base_chunk.text if base_chunk else doc.page_content
            metadata = base_chunk.metadata if base_chunk else dict(doc.metadata)
            results.append(
                RetrievedChunk(
                    score=float(-distance),
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    text=text,
                    metadata=metadata,
                )
            )
        return results

    def save(self, index_dir: Path) -> None:
        """保存 FAISS 索引文件 + chunk 元数据映射。"""
        if self.vectorstore is None:
            raise RuntimeError("Cannot save uninitialized FAISS index.")

        index_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore.save_local(str(index_dir / "faiss_store"))
        with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for chunk in self.chunk_store.values():
                f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, index_dir: Path, embeddings: Embeddings) -> "FaissIndex":
        """从磁盘加载 FAISS 索引与 chunk 映射。"""
        obj = cls(embeddings=embeddings)
        obj.vectorstore = FAISS.load_local(
            str(index_dir / "faiss_store"),
            embeddings=embeddings,
            allow_dangerous_deserialization=True,
        )
        with (index_dir / "chunks.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunk = ChunkRecord.from_dict(json.loads(line))
                obj.chunk_store[chunk.chunk_id] = chunk
        return obj
