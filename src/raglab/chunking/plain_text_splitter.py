from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from raglab.chunking.base import BaseChunker
from raglab.schemas import ChunkRecord


class PlainTextSplitter(BaseChunker):
    """
    通用纯文本切块器（用于 txt/json/jsonl 等非 Markdown 文本）。

    设计原则：
    - 简洁稳定：直接基于字符长度窗口进行切分
    - 可配置：chunk_size / overlap / min_chunk_chars 都在配置中可调
    - 可追溯：每个 chunk 都带 doc_id 与 chunk_index
    """

    def __init__(self, chunk_cfg: Dict[str, Any]):
        self.chunk_size_chars = int(chunk_cfg.get("chunk_size_chars", 1800))
        overlap_ratio = float(chunk_cfg.get("plain_overlap_ratio", 0.15))
        self.chunk_overlap_chars = int(self.chunk_size_chars * overlap_ratio)
        self.min_chunk_chars = int(chunk_cfg.get("min_chunk_chars", 20))
        self.deduplicate = bool(chunk_cfg.get("deduplicate", True))

        # 分隔符优先级：段落 -> 换行 -> 中英文句末 -> 空格 -> 字符。
        # 这样可以尽量保持语义完整，同时保证在极端情况下仍能切开。
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size_chars,
            chunk_overlap=self.chunk_overlap_chars,
            separators=["\n\n", "\n", "。", "！", "？", ".", " ", ""],
            length_function=len,
        )

        # 记录已出现 chunk，做“完全重复文本去重”。
        # 注意：该去重是跨文档级别的，有助于减少重复内容对检索分数的干扰。
        self._seen_texts: set[str] = set()

    def split_document(self, doc: Document) -> List[ChunkRecord]:
        """将单个 Document 切分为多个 ChunkRecord。"""
        raw_chunks = self.text_splitter.split_text(doc.page_content)
        out: List[ChunkRecord] = []
        doc_id = str(doc.metadata.get("doc_id", "unknown_doc"))

        for idx, text in enumerate(raw_chunks):
            clean_text = text.strip()
            if len(clean_text) < self.min_chunk_chars:
                continue
            if self.deduplicate and clean_text in self._seen_texts:
                continue
            self._seen_texts.add(clean_text)

            digest = hashlib.md5(f"{doc_id}::{idx}::{clean_text}".encode("utf-8")).hexdigest()[:8]
            chunk_id = f"{doc_id}_p_{idx}_{digest}"
            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "chunk_strategy": "plain_text",
                    "chunk_index_in_doc": idx,
                }
            )
            out.append(ChunkRecord(chunk_id=chunk_id, doc_id=doc_id, text=clean_text, metadata=metadata))
        return out

