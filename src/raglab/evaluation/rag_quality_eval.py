from __future__ import annotations

import re
from statistics import mean
from typing import Any, Dict, List, Tuple

from raglab.evaluation.basic_eval import exact_match, token_f1


CITATION_PATTERN = re.compile(r"\[([^\[\]\n]+)\]")


def _to_str_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    return []


def parse_citations(answer: str) -> List[str]:
    """从答案文本中提取 citation，格式默认为 [chunk_id]。"""
    raw = CITATION_PATTERN.findall(answer or "")
    citations: List[str] = []
    for cid in raw:
        cleaned = cid.strip()
        if cleaned:
            citations.append(cleaned)
    return citations


def is_abstain_answer(answer: str) -> bool:
    """
    判断是否属于“证据不足/无法判断”类型回答。
    这类回答在 hallucination proxy 中不计为幻觉。
    """
    lowered = (answer or "").lower()
    patterns = [
        "无法确定",
        "证据不足",
        "cannot determine",
        "not enough evidence",
        "insufficient evidence",
    ]
    return any(p in lowered for p in patterns)


def _keyword_relevance(
    retrieved_results: List[Dict[str, Any]],
    keywords: List[str],
) -> Tuple[List[bool], int, float]:
    """
    基于 gold 关键词判断检索相关性：
    - relevance_flags: 每个检索结果是否命中任一关键词
    - matched_target_count: 被命中的关键词数量
    - mrr: 首个命中检索结果的倒数排名
    """
    keywords_lower = [k.lower() for k in keywords]
    flags: List[bool] = []
    matched_keywords: set[str] = set()
    first_rank: int | None = None

    for idx, item in enumerate(retrieved_results, start=1):
        text = str(item.get("text", "")).lower()
        hit = False
        for kw, kw_lower in zip(keywords, keywords_lower):
            if kw_lower and kw_lower in text:
                hit = True
                matched_keywords.add(kw)
        flags.append(hit)
        if hit and first_rank is None:
            first_rank = idx

    mrr = 1.0 / first_rank if first_rank else 0.0
    return flags, len(matched_keywords), mrr


def _id_relevance(
    retrieved_results: List[Dict[str, Any]],
    gold_chunk_ids: List[str],
) -> Tuple[List[bool], int, float]:
    """基于 gold chunk_id 判断检索相关性。"""
    gold_set = set(gold_chunk_ids)
    flags: List[bool] = []
    matched_ids: set[str] = set()
    first_rank: int | None = None

    for idx, item in enumerate(retrieved_results, start=1):
        cid = str(item.get("chunk_id", ""))
        hit = cid in gold_set
        flags.append(hit)
        if hit:
            matched_ids.add(cid)
            if first_rank is None:
                first_rank = idx

    mrr = 1.0 / first_rank if first_rank else 0.0
    return flags, len(matched_ids), mrr


def evaluate_rag_quality(records: List[Dict[str, Any]], gold_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    综合评测：
    1) Answer quality: EM/F1（若有 gold answer）
    2) Retrieval quality: hit@k / precision@k / recall@k / MRR（若有 gold evidence）
    3) Citation quality: citation precision/recall 与 grounded rate
    4) Hallucination proxy: 基于 citation 与 gold answer 的可解释代理指标

    gold 格式（建议）：
    - query: str
    - answer 或 gold_answer: str (可选)
    - gold_evidence_chunk_ids: List[str] (可选)
    - gold_evidence_keywords: List[str] (可选)
    """
    gold_by_query: Dict[str, Dict[str, Any]] = {}
    for row in gold_rows:
        query = str(row.get("query", "")).strip()
        if query:
            gold_by_query[query] = row

    per_query: List[Dict[str, Any]] = []

    em_scores: List[float] = []
    f1_scores: List[float] = []
    retrieval_hit_scores: List[float] = []
    retrieval_precision_scores: List[float] = []
    retrieval_recall_scores: List[float] = []
    retrieval_mrr_scores: List[float] = []
    citation_grounded_scores: List[float] = []
    citation_precision_scores: List[float] = []
    citation_recall_scores: List[float] = []
    hallucination_proxy_scores: List[float] = []

    for record in records:
        query = str(record.get("query", "")).strip()
        answer = str(record.get("answer", ""))
        retrieved = record.get("retrieved_results", [])
        retrieved_results = retrieved if isinstance(retrieved, list) else []
        k = len(retrieved_results)

        gold = gold_by_query.get(query, {})
        gold_answer = str(gold.get("gold_answer", gold.get("answer", ""))).strip()
        gold_chunk_ids = _to_str_list(gold.get("gold_evidence_chunk_ids"))
        gold_keywords = _to_str_list(gold.get("gold_evidence_keywords"))

        row: Dict[str, Any] = {
            "query": query,
            "run_status": record.get("run_status", ""),
            "top_k": k,
            "has_gold_answer": bool(gold_answer),
            "has_gold_evidence_ids": bool(gold_chunk_ids),
            "has_gold_evidence_keywords": bool(gold_keywords),
        }

        # ---------- Answer quality ----------
        if gold_answer:
            em = exact_match(answer, gold_answer)
            f1 = token_f1(answer, gold_answer)
            row["exact_match"] = em
            row["token_f1"] = f1
            em_scores.append(em)
            f1_scores.append(f1)
        else:
            row["exact_match"] = None
            row["token_f1"] = None

        # ---------- Retrieval quality ----------
        relevance_flags: List[bool] = []
        matched_target_count = 0
        mrr = 0.0
        target_count = 0
        retrieval_metric_available = False

        if gold_chunk_ids:
            relevance_flags, matched_target_count, mrr = _id_relevance(retrieved_results, gold_chunk_ids)
            target_count = len(gold_chunk_ids)
            retrieval_metric_available = True
        elif gold_keywords:
            relevance_flags, matched_target_count, mrr = _keyword_relevance(retrieved_results, gold_keywords)
            target_count = len(gold_keywords)
            retrieval_metric_available = True

        if retrieval_metric_available and k > 0 and target_count > 0:
            overlap = sum(1 for flag in relevance_flags if flag)
            hit_k = 1.0 if overlap > 0 else 0.0
            precision_k = overlap / k
            recall_k = matched_target_count / target_count

            row["retrieval_hit_at_k"] = hit_k
            row["retrieval_precision_at_k"] = precision_k
            row["retrieval_recall_at_k"] = recall_k
            row["retrieval_mrr"] = mrr

            retrieval_hit_scores.append(hit_k)
            retrieval_precision_scores.append(precision_k)
            retrieval_recall_scores.append(recall_k)
            retrieval_mrr_scores.append(mrr)
        else:
            row["retrieval_hit_at_k"] = None
            row["retrieval_precision_at_k"] = None
            row["retrieval_recall_at_k"] = None
            row["retrieval_mrr"] = None

        # ---------- Citation quality ----------
        cited_ids = parse_citations(answer)
        cited_set = set(cited_ids)
        retrieved_id_set = {str(item.get("chunk_id", "")) for item in retrieved_results}

        row["citation_count"] = len(cited_ids)
        if cited_ids:
            grounded_count = sum(1 for cid in cited_ids if cid in retrieved_id_set)
            grounded_rate = grounded_count / len(cited_ids)
            row["citation_grounded_rate"] = grounded_rate
            citation_grounded_scores.append(grounded_rate)
        else:
            row["citation_grounded_rate"] = 0.0
            citation_grounded_scores.append(0.0)

        if gold_chunk_ids and cited_ids:
            gold_id_set = set(gold_chunk_ids)
            overlap_with_gold = len(cited_set & gold_id_set)
            citation_precision = overlap_with_gold / len(cited_set) if cited_set else 0.0
            citation_recall = overlap_with_gold / len(gold_id_set) if gold_id_set else 0.0
            row["citation_precision"] = citation_precision
            row["citation_recall"] = citation_recall
            citation_precision_scores.append(citation_precision)
            citation_recall_scores.append(citation_recall)
        else:
            row["citation_precision"] = None
            row["citation_recall"] = None

        # ---------- Hallucination proxy ----------
        # 规则：
        # - 若为“证据不足”类保守回答，则记为非幻觉
        # - 否则若无 citation 或 citation 未被检索证据支撑，则记为幻觉
        # - 若有 gold answer，再结合低 F1 强化判定
        abstain = is_abstain_answer(answer)
        hallucination_proxy = 0.0
        if not abstain:
            no_citation = len(cited_ids) == 0
            weak_grounding = row["citation_grounded_rate"] < 1.0
            if no_citation or weak_grounding:
                hallucination_proxy = 1.0

            if gold_answer:
                f1_value = row["token_f1"] if row["token_f1"] is not None else 0.0
                if f1_value < 0.15 and row["exact_match"] == 0.0:
                    hallucination_proxy = 1.0

        row["hallucination_proxy"] = hallucination_proxy
        hallucination_proxy_scores.append(hallucination_proxy)

        per_query.append(row)

    summary = {
        "num_predictions": len(records),
        "num_with_gold": len([r for r in per_query if r["has_gold_answer"]]),
        "num_with_retrieval_labels": len(
            [r for r in per_query if r["has_gold_evidence_ids"] or r["has_gold_evidence_keywords"]]
        ),
        "exact_match": mean(em_scores) if em_scores else None,
        "token_f1": mean(f1_scores) if f1_scores else None,
        "retrieval_hit_at_k": mean(retrieval_hit_scores) if retrieval_hit_scores else None,
        "retrieval_precision_at_k": mean(retrieval_precision_scores) if retrieval_precision_scores else None,
        "retrieval_recall_at_k": mean(retrieval_recall_scores) if retrieval_recall_scores else None,
        "retrieval_mrr": mean(retrieval_mrr_scores) if retrieval_mrr_scores else None,
        "citation_grounded_rate": mean(citation_grounded_scores) if citation_grounded_scores else None,
        "citation_precision": mean(citation_precision_scores) if citation_precision_scores else None,
        "citation_recall": mean(citation_recall_scores) if citation_recall_scores else None,
        "hallucination_proxy_rate": mean(hallucination_proxy_scores) if hallucination_proxy_scores else None,
    }
    return {"summary": summary, "per_query": per_query}

