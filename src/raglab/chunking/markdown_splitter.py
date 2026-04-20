from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from langchain_core.documents import Document

from raglab.chunking.base import BaseChunker
from raglab.schemas import ChunkRecord


HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.*\S)\s*$")
REFERENCE_TITLES = {"references", "bibliography", "参考文献", "参考资料"}
EN_ABBREVIATIONS = {
    "e.g",
    "i.e",
    "etc",
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "vs",
    "fig",
    "al",
    "inc",
    "u.s",
    "u.k",
}


@dataclass
class MarkdownSection:
    level: int
    title: str
    path: List[str]
    content: str
    section_index: int


class MarkdownSplitter(BaseChunker):
    """
    Markdown 两级切块器：
    1) 先按标题（# / ## / ###）切 section
    2) 再在 section 内按“句子边界 + 最大长度”切 chunk

    这个类是课程项目里最关键的切块逻辑，重点保证：
    - 行为可解释（便于报告描述）
    - 参数可控（便于消融实验）
    - 元数据可追溯（便于证据回查）
    """

    def __init__(self, chunk_cfg: Dict[str, Any]):
        self.chunk_size_chars = int(chunk_cfg.get("chunk_size_chars", 1800))
        self.overlap_sentences = int(chunk_cfg.get("overlap_sentences", 2))
        self.min_chunk_chars = int(chunk_cfg.get("min_chunk_chars", 20))
        self.remove_reference_sections = bool(chunk_cfg.get("remove_reference_sections", True))
        self.deduplicate = bool(chunk_cfg.get("deduplicate", True))
        self._seen_texts: set[str] = set()

    def split_document(self, doc: Document) -> List[ChunkRecord]:
        """对单个文档执行完整切块流程，并产出可索引 ChunkRecord。"""
        sections = self._split_into_sections(doc.page_content)
        if self.remove_reference_sections:
            sections = self._drop_reference_sections(sections)

        doc_id = str(doc.metadata.get("doc_id", "unknown_doc"))
        chunks: List[ChunkRecord] = []

        for section in sections:
            sentences = self._split_into_sentences(section.content)
            section_chunks = self._sentence_chunks(sentences)

            for local_idx, (text, sent_start, sent_end) in enumerate(section_chunks):
                cleaned = text.strip()
                if len(cleaned) < self.min_chunk_chars:
                    continue
                if self.deduplicate and cleaned in self._seen_texts:
                    continue
                self._seen_texts.add(cleaned)

                digest = hashlib.md5(
                    f"{doc_id}::{section.section_index}::{local_idx}::{cleaned}".encode("utf-8")
                ).hexdigest()[:8]
                chunk_id = f"{doc_id}_m_{section.section_index}_{local_idx}_{digest}"

                # metadata 追踪字段说明：
                # - section_path: 标题路径（如 ["Method", "Retriever"]）
                # - sentence_start/end_in_section: chunk 在该 section 的句子范围
                # 这些字段用于后续 evidence 展示和人工核查。
                metadata = dict(doc.metadata)
                metadata.update(
                    {
                        "chunk_strategy": "markdown",
                        "section_index": section.section_index,
                        "section_title": section.title,
                        "section_path": section.path,
                        "chunk_index_in_section": local_idx,
                        "sentence_start_in_section": sent_start,
                        "sentence_end_in_section": sent_end,
                    }
                )
                chunks.append(ChunkRecord(chunk_id=chunk_id, doc_id=doc_id, text=cleaned, metadata=metadata))

        return chunks

    # ----------------------------
    # 第一级：按 Markdown 标题切段
    # ----------------------------
    def _split_into_sections(self, text: str) -> List[MarkdownSection]:
        """
        标题切段规则：
        - 识别 # / ## / ### 行
        - 用 heading_stack 维护层级路径
        - 每遇到新标题，先 flush 当前 section
        """
        lines = text.splitlines()
        sections: List[MarkdownSection] = []

        heading_stack: List[Tuple[int, str]] = []
        current_level = 0
        current_title = "ROOT"
        current_path = ["ROOT"]
        current_lines: List[str] = []

        def flush() -> None:
            content = "\n".join(current_lines).strip()
            if content:
                sections.append(
                    MarkdownSection(
                        level=current_level,
                        title=current_title,
                        path=list(current_path),
                        content=content,
                        section_index=len(sections),
                    )
                )

        for line in lines:
            matched = HEADING_PATTERN.match(line.strip())
            if not matched:
                current_lines.append(line)
                continue

            flush()
            current_lines = []

            level = len(matched.group(1))
            title = matched.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))

            current_level = level
            current_title = title
            current_path = [item[1] for item in heading_stack]

        flush()
        return sections

    def _drop_reference_sections(self, sections: List[MarkdownSection]) -> List[MarkdownSection]:
        """
        去噪规则：移除参考文献区块。

        原因：参考文献通常不携带任务知识，保留会污染检索结果。
        判断方式：只要标题路径中出现 references / bibliography / 参考文献 / 参考资料 即剔除。
        """
        out: List[MarkdownSection] = []
        for section in sections:
            normalized_path = {part.strip().lower() for part in section.path}
            if normalized_path.intersection(REFERENCE_TITLES):
                continue
            out.append(section)
        return out

    # ---------------------------------
    # 第二级：句子切分 + 长度约束组块
    # ---------------------------------
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        句子边界规则：
        - 中文标点（。！？）直接断句
        - 英文标点（.?!）在“后继字符像句首”的条件下断句
        - 对 '.' 做缩写保护，避免在 e.g. / Dr. / U.S. 处误切
        - 空行（段落边界）也会触发一次 flush
        """
        sentences: List[str] = []
        buffer: List[str] = []
        text_len = len(text)

        for i, ch in enumerate(text):
            buffer.append(ch)
            next_char = self._next_visible_char(text, i + 1)

            if ch in "。！？":
                self._flush_buffer_as_sentence(buffer, sentences)
                continue

            if ch in ".?!":
                if self._is_english_sentence_end(buffer, ch, next_char):
                    self._flush_buffer_as_sentence(buffer, sentences)
                    continue

            # paragraph boundary: split on blank lines
            if ch == "\n" and i + 1 < text_len and text[i + 1] == "\n":
                self._flush_buffer_as_sentence(buffer, sentences)

        self._flush_buffer_as_sentence(buffer, sentences)
        return [s for s in sentences if s.strip()]

    @staticmethod
    def _next_visible_char(text: str, start: int) -> str:
        for i in range(start, len(text)):
            if not text[i].isspace():
                return text[i]
        return ""

    def _is_english_sentence_end(self, buffer: List[str], punctuation: str, next_char: str) -> bool:
        """
        判断英文标点是否构成句末。

        核心启发式：
        - ?! 基本可断
        - . 先检查缩写，再看后继字符是否像新句开始
        """
        if punctuation in "?!":
            return not next_char or next_char.isupper() or not next_char.islower()

        # 对 '.' 先做缩写判定，命中则不切。
        tail = "".join(buffer).strip()
        token_match = re.search(r"([A-Za-z][A-Za-z\.]{0,15})\.$", tail)
        if token_match:
            token = token_match.group(1).lower().strip(".")
            if token in EN_ABBREVIATIONS or len(token) == 1:
                return False

        # 其余情况：后继字符符合句首特征则切分。
        return not next_char or next_char.isupper() or not next_char.islower()

    @staticmethod
    def _flush_buffer_as_sentence(buffer: List[str], sentences: List[str]) -> None:
        sentence = "".join(buffer).strip()
        if sentence:
            sentences.append(sentence)
        buffer.clear()

    def _sentence_chunks(self, sentences: List[str]) -> List[Tuple[str, int, int]]:
        """
        组块逻辑（核心）：
        1. 按 chunk_size_chars 逐句累加，达到上限则结束当前 chunk
        2. overlap 按句子数回退，而不是字符回退
        3. overlap 文本长度上限为 chunk_size_chars 的一半

        返回值：
        - chunk_text
        - sentence_start_index
        - sentence_end_index
        """
        if not sentences:
            return []

        chunks: List[Tuple[str, int, int]] = []
        start = 0

        while start < len(sentences):
            current: List[str] = []
            current_len = 0
            end = start

            while end < len(sentences):
                candidate = sentences[end]
                extra = len(candidate) + (1 if current else 0)
                if current and current_len + extra > self.chunk_size_chars:
                    break
                current.append(candidate)
                current_len += extra
                end += 1
                if current_len >= self.chunk_size_chars:
                    break

            if not current:
                # 保护分支：单句超长时仍要强制前进，避免死循环。
                current = [sentences[start]]
                end = start + 1

            chunk_text = " ".join(current).strip()
            chunks.append((chunk_text, start, end - 1))

            if end >= len(sentences):
                break

            overlap = self._effective_overlap_sentence_count(current)
            # 确保前进：避免下一块把当前所有句子都完全复用。
            start = end - overlap if overlap < len(current) else end - (len(current) - 1)

        return chunks

    def _effective_overlap_sentence_count(self, current_sentences: List[str]) -> int:
        """
        计算有效 overlap 句子数。
        先按配置给定上限，再根据“不能超过半块长度”的规则下调。
        """
        overlap = min(self.overlap_sentences, max(0, len(current_sentences) - 1))
        while overlap > 0:
            overlap_text = " ".join(current_sentences[-overlap:])
            if len(overlap_text) <= self.chunk_size_chars // 2:
                break
            overlap -= 1
        return overlap
