from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(pred: str, gold: str) -> float:
    return 1.0 if normalize_text(pred) == normalize_text(gold) else 0.0


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_text(pred).split()
    gold_tokens = normalize_text(gold).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_records(records: List[Dict], gold_by_query: Dict[str, str]) -> Dict[str, float]:
    em_scores: List[float] = []
    f1_scores: List[float] = []

    for record in records:
        query = record.get("query", "")
        pred = record.get("answer", "")
        gold = gold_by_query.get(query, "")
        if not gold:
            continue
        em_scores.append(exact_match(pred, gold))
        f1_scores.append(token_f1(pred, gold))

    if not em_scores:
        return {"num_eval_samples": 0, "exact_match": 0.0, "token_f1": 0.0}
    return {
        "num_eval_samples": len(em_scores),
        "exact_match": sum(em_scores) / len(em_scores),
        "token_f1": sum(f1_scores) / len(f1_scores),
    }

