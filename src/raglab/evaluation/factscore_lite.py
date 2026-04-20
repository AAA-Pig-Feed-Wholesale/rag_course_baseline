from __future__ import annotations

import re
from statistics import mean
from typing import Any, Dict, List, Sequence, Tuple

from raglab.generation.base import BaseGenerator


CLAIM_SPLIT_PATTERN = re.compile(r"[。！？!?]+|(?<=[a-zA-Z0-9])[.](?=\s|$)")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def split_claims(answer: str, min_claim_chars: int = 6) -> List[str]:
    """Split answer text into atomic claims using simple Chinese/English sentence boundaries."""
    text = (answer or "").strip()
    if not text:
        return []
    raw_parts = [part.strip() for part in CLAIM_SPLIT_PATTERN.split(text)]
    return [part for part in raw_parts if len(part) >= min_claim_chars]


def tokenize_text(text: str) -> List[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text or "")]


def lexical_claim_supported(claim: str, evidence_texts: Sequence[str], threshold: float) -> bool:
    """
    Determine support by token-overlap ratio:
    support if max_jaccard_recall(claim_tokens in evidence_tokens) >= threshold.
    """
    claim_tokens = set(tokenize_text(claim))
    if not claim_tokens:
        return False

    best_ratio = 0.0
    for evidence in evidence_texts:
        evidence_tokens = set(tokenize_text(evidence))
        if not evidence_tokens:
            continue
        ratio = len(claim_tokens & evidence_tokens) / len(claim_tokens)
        if ratio > best_ratio:
            best_ratio = ratio
    return best_ratio >= threshold


def llm_claim_supported(claim: str, evidence_texts: Sequence[str], judge: BaseGenerator) -> Tuple[bool, str]:
    """
    Ask an LLM judge if a claim is supported by evidence.
    Required output format:
    - First line: SUPPORT or UNSUPPORTED
    - Second line: short reason
    """
    evidence_block = "\n\n".join(evidence_texts)[:8000]
    prompt = f"""You are a strict fact checker.
Determine whether the claim is fully supported by the provided evidence only.

Rules:
1. Output exactly two lines.
2. Line1 must be SUPPORT or UNSUPPORTED.
3. Line2 give a short reason (<=30 words).
4. If evidence is insufficient, output UNSUPPORTED.

Claim:
{claim}

Evidence:
{evidence_block}
"""
    output = judge.generate(prompt=prompt, system_prompt="You are a rigorous factuality evaluator.")
    raw = (output.text or "").strip()
    first_line = raw.splitlines()[0].strip().upper() if raw else "UNSUPPORTED"
    supported = first_line.startswith("SUPPORT")
    return supported, raw


def evaluate_factscore_lite(
    records: List[Dict[str, Any]],
    method: str = "lexical",
    lexical_threshold: float = 0.55,
    top_n_evidence: int = 5,
    judge: BaseGenerator | None = None,
) -> Dict[str, Any]:
    """
    Compute FactScore-style factuality metrics.
    - factscore_lite_per_query = supported_claims / total_claims
    - hallucination_rate_lite = 1 - avg_factscore_lite
    """
    method = method.strip().lower()
    if method not in {"lexical", "llm"}:
        raise ValueError("method must be one of: lexical, llm")
    if method == "llm" and judge is None:
        raise ValueError("judge generator is required when method=llm")

    per_query: List[Dict[str, Any]] = []
    fact_scores: List[float] = []
    claim_counts: List[int] = []
    supported_counts: List[int] = []

    for rec in records:
        query = str(rec.get("query", "")).strip()
        answer = str(rec.get("answer", "")).strip()
        retrieved = rec.get("retrieved_results", [])
        evidence_texts = [
            str(item.get("text", "")).strip()
            for item in (retrieved if isinstance(retrieved, list) else [])
            if str(item.get("text", "")).strip()
        ][:top_n_evidence]

        claims = split_claims(answer)
        supported_claims = 0
        judged_claims: List[Dict[str, Any]] = []

        for claim in claims:
            if method == "lexical":
                supported = lexical_claim_supported(claim, evidence_texts, threshold=lexical_threshold)
                reason = f"lexical_overlap>={lexical_threshold}"
            else:
                supported, reason = llm_claim_supported(claim, evidence_texts, judge=judge)  # type: ignore[arg-type]

            if supported:
                supported_claims += 1
            judged_claims.append({"claim": claim, "supported": supported, "judge_reason": reason})

        total_claims = len(claims)
        factscore = supported_claims / total_claims if total_claims > 0 else 0.0
        fact_scores.append(factscore)
        claim_counts.append(total_claims)
        supported_counts.append(supported_claims)

        per_query.append(
            {
                "query": query,
                "run_status": rec.get("run_status", ""),
                "num_claims": total_claims,
                "num_supported_claims": supported_claims,
                "factscore_lite": factscore,
                "hallucination_rate_lite": 1.0 - factscore,
                "method": method,
                "claims_detail": judged_claims,
            }
        )

    summary = {
        "num_predictions": len(records),
        "method": method,
        "avg_factscore_lite": mean(fact_scores) if fact_scores else 0.0,
        "hallucination_rate_lite": 1.0 - (mean(fact_scores) if fact_scores else 0.0),
        "avg_num_claims": mean(claim_counts) if claim_counts else 0.0,
        "avg_num_supported_claims": mean(supported_counts) if supported_counts else 0.0,
    }
    return {"summary": summary, "per_query": per_query}

