from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.documents import Document

from raglab.chunking.base import BaseChunker
from raglab.chunking.markdown_splitter import MarkdownSplitter
from raglab.chunking.plain_text_splitter import PlainTextSplitter
from raglab.schemas import ChunkRecord


class AutoChunker(BaseChunker):
    """按文件类型自动路由到 markdown/plain_text 切块器。"""

    def __init__(self, chunk_cfg: Dict[str, Any]):
        self.markdown_splitter = MarkdownSplitter(chunk_cfg)
        self.plain_splitter = PlainTextSplitter(chunk_cfg)

    def split_document(self, doc: Document) -> List[ChunkRecord]:
        file_type = str(doc.metadata.get("file_type", "")).lower()
        if file_type in {"md", "markdown"}:
            return self.markdown_splitter.split_document(doc)
        return self.plain_splitter.split_document(doc)


class ChunkerFactory:
    @staticmethod
    def create(config: Dict[str, Any]) -> BaseChunker:
        """根据 chunking.strategy 创建对应切块器实例。"""
        chunk_cfg = config.get("chunking", {})
        strategy = str(chunk_cfg.get("strategy", "auto")).lower()

        if strategy == "markdown":
            return MarkdownSplitter(chunk_cfg)
        if strategy == "plain_text":
            return PlainTextSplitter(chunk_cfg)
        if strategy == "auto":
            return AutoChunker(chunk_cfg)
        raise ValueError(f"Unknown chunking strategy: {strategy}")
