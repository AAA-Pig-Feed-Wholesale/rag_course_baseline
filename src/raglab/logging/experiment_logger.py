from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from raglab.utils.io_utils import append_csv, append_jsonl


SUMMARY_FIELDS = [
    "timestamp",
    "experiment_name",
    "query",
    "retriever_type",
    "embedding_model",
    "generation_model",
    "generation_variant",
    "chunk_strategy",
    "chunk_size_chars",
    "overlap_sentences",
    "top_k",
    "run_status",
    "latency_sec",
]


class ExperimentLogger:
    """
    实验日志器：
    - jsonl：完整记录（便于审计和复盘）
    - csv：摘要记录（便于横向对比）
    """

    def __init__(self, config: Dict[str, Any], experiment_name: str):
        paths = config.get("paths", {})
        logging_cfg = config.get("logging", {})
        now = datetime.now()
        run_id = now.strftime("%Y%m%d_%H%M%S")

        self.experiment_name = experiment_name
        self.run_id = run_id
        self.run_timestamp = now.isoformat()

        # 输出目录按 experiment_name/run_id 分层，便于多人协作与结果追溯。
        self.output_dir = Path(paths.get("output_dir", "outputs")) / experiment_name / run_id
        self.log_dir = Path(paths.get("log_dir", "logs")) / experiment_name / run_id
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.jsonl_path = self.log_dir / logging_cfg.get("jsonl_filename", "records.jsonl")
        self.csv_path = self.log_dir / logging_cfg.get("csv_filename", "summary.csv")
        self.prompt_preview_chars = int(logging_cfg.get("save_prompt_preview_chars", 2000))

    def log_record(self, record: Dict[str, Any]) -> None:
        """同一条记录同时落 jsonl 与 csv 摘要。"""
        record = dict(record)
        record["timestamp"] = record.get("timestamp", datetime.now().isoformat())
        append_jsonl(self.jsonl_path, record)

        summary_row = {field: record.get(field, "") for field in SUMMARY_FIELDS}
        append_csv(self.csv_path, summary_row, fieldnames=SUMMARY_FIELDS)
