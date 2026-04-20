from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from raglab.utils.io_utils import load_jsonl


DEFAULT_EXTENSIONS = {".md", ".markdown", ".txt", ".json", ".jsonl"}


class DocumentLoader:
    """
    将本地多格式数据加载为统一的 LangChain Document。

    设计目标：
    1. 输入格式不写死（md/markdown/txt/json/jsonl）
    2. 输出结构统一（text + metadata）
    3. metadata 中保留可追溯字段，便于实验复现与证据定位
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.paths_cfg = config.get("paths", {})
        self.data_cfg = config.get("data", {})
        # 历史字段名叫 data_dir，但这里实际兼容“目录或单文件路径”。
        self.data_dir = Path(self.paths_cfg.get("data_dir", "data/sample")).resolve()
        self.extensions = set(self.data_cfg.get("extensions", list(DEFAULT_EXTENSIONS)))
        self.json_text_field = self.data_cfg.get("json_text_field", "text")
        self.json_id_field = self.data_cfg.get("json_id_field", "id")

    def load(self) -> List[Document]:
        """扫描数据目录并按后缀分派到对应加载逻辑。"""
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data path not found: {self.data_dir}")

        documents: List[Document] = []
        for path in self._iter_candidate_files():
            suffix = path.suffix.lower()
            if suffix in {".md", ".markdown", ".txt"}:
                documents.extend(self._load_text_file(path))
            elif suffix == ".json":
                documents.extend(self._load_json_file(path))
            elif suffix == ".jsonl":
                documents.extend(self._load_jsonl_file(path))
        return documents

    def _iter_candidate_files(self) -> Iterable[Path]:
        """
        枚举候选文件，受 extensions 配置控制。

        支持两种输入：
        1) 目录：递归扫描
        2) 单文件：直接返回该文件（如果后缀在白名单内）
        """
        if self.data_dir.is_file():
            if self.data_dir.suffix.lower() in self.extensions:
                yield self.data_dir
            return

        for path in self.data_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in self.extensions:
                yield path

    def _load_text_file(self, path: Path) -> List[Document]:
        """读取纯文本类文件（包含 markdown），每个文件可产生多个 Document。"""
        loaded_docs = TextLoader(
            str(path),
            encoding="utf-8",
            autodetect_encoding=True,
        ).load()
        documents: List[Document] = []
        for idx, item in enumerate(loaded_docs):
            doc_id = self._build_doc_id(path, idx)
            metadata = {
                # doc_id 在后续切块、索引、检索阶段都会传递，属于主键字段之一。
                "doc_id": doc_id,
                "source_path": str(path.resolve()),
                "file_type": path.suffix.lower().lstrip("."),
                "relative_path": str(path.relative_to(self.data_dir)),
            }
            documents.append(Document(page_content=item.page_content, metadata=metadata))
        return documents

    def _load_json_file(self, path: Path) -> List[Document]:
        """读取 JSON，并递归抽取 text 字段。"""
        payload = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        records = self._extract_text_records(payload)
        return self._records_to_documents(records, path)

    def _load_jsonl_file(self, path: Path) -> List[Document]:
        """读取 JSONL，每行视为独立记录，再统一抽取 text 字段。"""
        lines = load_jsonl(path)
        records: List[Dict[str, Any]] = []
        for line in lines:
            records.extend(self._extract_text_records(line))
        return self._records_to_documents(records, path)

    def _extract_text_records(self, payload: Any) -> List[Dict[str, Any]]:
        """
        从任意层级结构中递归抽取可用文本记录。

        规则：
        - dict: 若存在 text 字段则收集；同时继续下钻子节点
        - list: 遍历子元素
        - str: 非空字符串视为一个最小记录
        """
        records: List[Dict[str, Any]] = []

        def _walk(node: Any) -> None:
            if isinstance(node, dict):
                value = node.get(self.json_text_field)
                if isinstance(value, str) and value.strip():
                    records.append(node)
                for child in node.values():
                    _walk(child)
            elif isinstance(node, list):
                for child in node:
                    _walk(child)
            elif isinstance(node, str) and node.strip():
                records.append({self.json_text_field: node})

        _walk(payload)
        return records

    def _records_to_documents(self, records: List[Dict[str, Any]], path: Path) -> List[Document]:
        """将抽取出的记录标准化为 Document 对象。"""
        docs: List[Document] = []
        for idx, record in enumerate(records):
            text = str(record.get(self.json_text_field, "")).strip()
            if not text:
                continue

            raw_doc_id = record.get(self.json_id_field)
            doc_id = str(raw_doc_id) if raw_doc_id else self._build_doc_id(path, idx)

            extra_meta = {
                k: v for k, v in record.items() if k not in {self.json_text_field, self.json_id_field}
            }
            metadata = {
                "doc_id": doc_id,
                "source_path": str(path.resolve()),
                "file_type": path.suffix.lower().lstrip("."),
                "relative_path": str(path.relative_to(self.data_dir)),
                # 将原记录中的其他字段一并保留，便于后续分析/过滤。
                **extra_meta,
            }
            docs.append(Document(page_content=text, metadata=metadata))
        return docs

    @staticmethod
    def _build_doc_id(path: Path, idx: int) -> str:
        """构造稳定 doc_id：文件名 + 序号 + 路径哈希前缀。"""
        digest = hashlib.md5(f"{path.resolve()}::{idx}".encode("utf-8")).hexdigest()[:10]
        return f"{path.stem}_{idx}_{digest}"
