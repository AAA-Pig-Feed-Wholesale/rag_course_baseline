from __future__ import annotations

from typing import Dict, List

from langchain_core.prompts import PromptTemplate

from raglab.schemas import RetrievedChunk


RAG_QA_CN = """你是一个面向课程项目问答的 RAG 助手。请只基于给定证据回答问题。

规则：
1. 必须优先使用给定上下文中的事实。
2. 如果证据不足，请明确说明“根据当前检索证据无法确定”。
3. 回答中尽量给出引用标记，格式如 [chunk_id]。
4. 不要编造来源之外的具体事实。

问题：
{query}

证据上下文：
{context}

请给出简洁、可核验的答案："""


PROMPT_REGISTRY = {
    "rag_qa_cn": PromptTemplate.from_template(RAG_QA_CN),
}


def build_context(retrieved_results: List[RetrievedChunk], max_context_chars: int) -> str:
    """
    将检索结果拼接为上下文字符串，并做长度截断。
    每条证据都保留 chunk_id/doc_id/score，方便模型输出可引用答案。
    """
    lines: List[str] = []
    total = 0
    for item in retrieved_results:
        block = (
            f"[{item.chunk_id}] (doc={item.doc_id}, score={item.score:.4f})\n"
            f"{item.text.strip()}\n"
        )
        if total + len(block) > max_context_chars:
            break
        lines.append(block)
        total += len(block)
    return "\n".join(lines).strip()


def render_prompt(query: str, retrieved_results: List[RetrievedChunk], prompt_cfg: Dict) -> str:
    """根据模板名渲染最终 prompt。"""
    template_name = prompt_cfg.get("template_name", "rag_qa_cn")
    template = PROMPT_REGISTRY.get(template_name)
    if template is None:
        raise ValueError(f"Unknown prompt template: {template_name}")

    max_context_chars = int(prompt_cfg.get("max_context_chars", 8000))
    context = build_context(retrieved_results, max_context_chars=max_context_chars)
    return template.format(query=query, context=context)


SELF_RAG_REFINE_TEMPLATE = """你是 RAG 事实核查助手。你将收到问题、初稿答案和证据。

任务：
1. 仅根据给定证据判断初稿是否可信。
2. 如果初稿不严谨，请修订答案并保留引用标记 [chunk_id]。
3. 如果证据不足，请明确输出“根据当前检索证据无法确定”。
4. 不要编造证据之外的事实。

请严格输出 JSON（不要输出其他文本）：
{{
  "decision": "keep | revise | abstain",
  "final_answer": "...",
  "reason": "..."
}}

问题：
{query}

初稿答案：
{draft_answer}

证据上下文：
{context}
"""


def render_self_rag_refine_prompt(
    query: str,
    draft_answer: str,
    retrieved_results: List[RetrievedChunk],
    prompt_cfg: Dict,
) -> str:
    """Render the second-pass self-rag refinement prompt."""
    max_context_chars = int(prompt_cfg.get("max_context_chars", 8000))
    context = build_context(retrieved_results, max_context_chars=max_context_chars)
    return SELF_RAG_REFINE_TEMPLATE.format(
        query=query,
        draft_answer=draft_answer.strip(),
        context=context,
    )
