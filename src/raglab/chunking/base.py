from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from langchain_core.documents import Document

from raglab.schemas import ChunkRecord


class BaseChunker(ABC):
    """切块器抽象基类，统一 split_document / split_documents 接口。"""

    @abstractmethod
    def split_document(self, doc: Document) -> List[ChunkRecord]:
        raise NotImplementedError

    def split_documents(self, docs: List[Document]) -> List[ChunkRecord]:
        """批量切块：逐文档调用 split_document 并汇总结果。"""
        chunks: List[ChunkRecord] = []
        for doc in docs:
            chunks.extend(self.split_document(doc))
        return chunks
