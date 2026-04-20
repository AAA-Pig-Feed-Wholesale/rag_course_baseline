from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from raglab.evaluation.basic_eval import evaluate_records
from raglab.utils.io_utils import load_jsonl


def _load_predictions(path: Path) -> List[Dict]:
    """读取预测结果（支持 jsonl / json list）。"""
    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
    raise ValueError("Predictions must be .jsonl or .json list.")


def _load_gold(path: Path) -> Dict[str, str]:
    """读取金标答案并转为 query -> answer 映射。"""
    rows: List[Dict] = []
    if path.suffix.lower() == ".jsonl":
        rows = load_jsonl(path)
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            rows = payload
    else:
        raise ValueError("Gold file must be .jsonl or .json list.")

    gold: Dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        query = str(row.get("query", "")).strip()
        answer = str(row.get("answer", row.get("gold_answer", ""))).strip()
        if query and answer:
            gold[query] = answer
    return gold


def _parse_args() -> argparse.Namespace:
    """解析评测脚本参数。"""
    parser = argparse.ArgumentParser(description="Evaluate RAG outputs with simple EM/F1 baseline.")
    parser.add_argument("--predictions", required=True, type=str, help="Prediction file (.jsonl/.json).")
    parser.add_argument("--gold", required=True, type=str, help="Gold label file (.jsonl/.json).")
    parser.add_argument("--output", type=str, default="", help="Optional metrics output json path.")
    return parser.parse_args()


def main() -> None:
    """评测入口：计算并输出 EM/F1。"""
    args = _parse_args()
    pred_path = Path(args.predictions).resolve()
    gold_path = Path(args.gold).resolve()

    predictions = _load_predictions(pred_path)
    gold = _load_gold(gold_path)
    metrics = evaluate_records(predictions, gold)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.output:
        out_path = Path(args.output).resolve()
    else:
        out_path = pred_path.parent / "evaluation_metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved metrics: {out_path}")


if __name__ == "__main__":
    main()
