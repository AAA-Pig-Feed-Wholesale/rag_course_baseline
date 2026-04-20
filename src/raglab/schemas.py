from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from langchain_core.documents import Document


@dataclass
class ChunkRecord:
    """统一 chunk 结构：在切块、索引、检索之间共享。"""

    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_document(self) -> Document:
        metadata = dict(self.metadata)
        metadata["chunk_id"] = self.chunk_id
        metadata["doc_id"] = self.doc_id
        return Document(page_content=self.text, metadata=metadata)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ChunkRecord":
        return cls(
            chunk_id=str(payload["chunk_id"]),
            doc_id=str(payload["doc_id"]),
            text=str(payload["text"]),
            metadata=dict(payload.get("metadata", {})),
        )


@dataclass
class RetrievedChunk:
    """统一检索返回结构，便于 prompt 拼接与日志落盘。"""

    score: float
    chunk_id: str
    doc_id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": float(self.score),
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "metadata": self.metadata,
        }


@dataclass
class RunResult:
    """单次 query 运行结果结构（当前主要用于类型表达）。"""

    query: str
    answer: str
    retrieved_results: List[RetrievedChunk]
    final_prompt: str
    run_status: str
    latency_sec: float
    error_message: str = ""
