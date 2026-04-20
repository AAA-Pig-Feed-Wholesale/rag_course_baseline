from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from raglab.chunking.factory import ChunkerFactory
from raglab.config import ensure_runtime_dirs
from raglab.data.document_loader import DocumentLoader
from raglab.embeddings.factory import create_embeddings
from raglab.generation.providers import create_generator
from raglab.logging.experiment_logger import ExperimentLogger
from raglab.prompts.templates import render_prompt, render_self_rag_refine_prompt
from raglab.retrieval.retriever import Retriever
from raglab.schemas import ChunkRecord, RetrievedChunk


def _slug(text: str) -> str:
    """将任意字符串转成可安全用于目录名的形式。"""
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", text)


def _parse_self_rag_refine_json(raw_text: str) -> Dict[str, str]:
    """
    Parse self-rag refine output with a JSON-first strategy.
    Falls back to a safe default when the model output is not valid JSON.
    """
    text = (raw_text or "").strip()
    if not text:
        return {"decision": "revise", "final_answer": "", "reason": "empty_output"}

    # Try direct JSON first.
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return {
                "decision": str(payload.get("decision", "revise")).strip().lower(),
                "final_answer": str(payload.get("final_answer", "")).strip(),
                "reason": str(payload.get("reason", "")).strip(),
            }
    except Exception:  # noqa: BLE001
        pass

    # Try extracting the first JSON object from free-form text.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        snippet = text[start : end + 1]
        try:
            payload = json.loads(snippet)
            if isinstance(payload, dict):
                return {
                    "decision": str(payload.get("decision", "revise")).strip().lower(),
                    "final_answer": str(payload.get("final_answer", "")).strip(),
                    "reason": str(payload.get("reason", "")).strip(),
                }
        except Exception:  # noqa: BLE001
            pass

    # Fallback: treat raw output as revised answer.
    return {
        "decision": "revise",
        "final_answer": text,
        "reason": "non_json_fallback",
    }


class RAGPipeline:
    """
    RAG 主流程编排器：
    load -> chunk -> build/load index -> retrieve -> prompt -> generate -> log
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        ensure_runtime_dirs(config)

        self.experiment_name = config.get("experiment", {}).get("name", "baseline_experiment")
        self.retrieval_type = str(config.get("retrieval", {}).get("type", "bm25")).lower()
        self.top_k = int(config.get("retrieval", {}).get("top_k", 5))

        self.loader = DocumentLoader(config)
        self.chunker = ChunkerFactory.create(config)
        self.logger = ExperimentLogger(config=config, experiment_name=self.experiment_name)

        self.chunks: List[ChunkRecord] = []
        self.retriever: Retriever | None = None
        self.enable_generation = bool(config.get("generation", {}).get("enabled", True))
        self.generation_variant = str(config.get("generation", {}).get("variant", "vanilla")).lower()
        self.generator = create_generator(config) if self.enable_generation else None

    def prepare(self) -> None:
        """
        预处理阶段：
        1) 加载文档并切块
        2) 根据 retrieval.type 构建或加载索引
        """
        docs = self.loader.load()
        self.chunks = self.chunker.split_documents(docs)
        if not self.chunks:
            raise RuntimeError("No chunks generated. Please check data and chunking config.")

        paths = self.config.get("paths", {})
        index_root = Path(paths.get("index_dir", "indexes"))
        chunk_cfg = self.config.get("chunking", {})
        emb_cfg = self.config.get("embedding", {})
        index_cfg = self.config.get("index", {})
        rebuild = bool(index_cfg.get("rebuild", False))
        show_progress = bool(index_cfg.get("show_progress", True))
        embedding_batch_size = int(index_cfg.get("embedding_batch_size", 32))

        common_name = (
            f"{chunk_cfg.get('strategy', 'auto')}"
            f"_cs{chunk_cfg.get('chunk_size_chars', 1800)}"
            f"_ov{chunk_cfg.get('overlap_sentences', 2)}"
        )

        if self.retrieval_type == "bm25":
            # 延迟导入，避免在仅跑 dense 时依赖 BM25 包。
            from raglab.indexing.bm25_index import BM25Index

            index_dir = index_root / "bm25" / _slug(common_name)
            if index_dir.exists() and not rebuild:
                bm25 = BM25Index.load(index_dir)
            else:
                bm25 = BM25Index()
                bm25.build(self.chunks, show_progress=show_progress)
                bm25.save(index_dir)
            self.retriever = Retriever(retrieval_type="bm25", bm25_index=bm25)
            return

        if self.retrieval_type == "dense":
            # 延迟导入，避免无关依赖在模块导入阶段触发。
            from raglab.indexing.faiss_index import FaissIndex

            emb_model = emb_cfg.get("model_name", "BAAI/bge-m3")
            index_dir = index_root / "faiss" / _slug(f"{common_name}_{emb_model}")
            embeddings = create_embeddings(self.config)
            if index_dir.exists() and not rebuild:
                faiss = FaissIndex.load(index_dir=index_dir, embeddings=embeddings)
            else:
                faiss = FaissIndex(embeddings=embeddings)
                faiss.build(
                    self.chunks,
                    show_progress=show_progress,
                    embedding_batch_size=embedding_batch_size,
                )
                faiss.save(index_dir)
            self.retriever = Retriever(retrieval_type="dense", faiss_index=faiss)
            return

        raise ValueError(f"Unsupported retrieval type: {self.retrieval_type}")

    def answer_query(self, query: str) -> Dict[str, Any]:
        """执行单条 query 的完整流程，并记录日志。"""
        if self.retriever is None:
            raise RuntimeError("Pipeline is not prepared. Call prepare() first.")

        start = time.perf_counter()
        status = "success"
        error_message = ""
        answer = ""
        prompt = ""
        draft_answer = ""
        self_rag_decision = ""
        self_rag_reason = ""
        retrieved: List[RetrievedChunk] = []

        try:
            retrieved = self.retriever.retrieve(query=query, top_k=self.top_k)
            prompt_cfg = self.config.get("prompt", {})
            prompt = render_prompt(query=query, retrieved_results=retrieved, prompt_cfg=prompt_cfg)
            system_prompt = self.config.get("prompt", {}).get("system_prompt")
            if self.generator is None:
                raise RuntimeError("Generation is disabled or generator is not initialized.")

            if self.generation_variant == "vanilla":
                output = self.generator.generate(prompt=prompt, system_prompt=system_prompt)
                answer = output.text
            elif self.generation_variant == "self_rag_lite":
                # Pass-1: draft answer generation.
                draft_output = self.generator.generate(prompt=prompt, system_prompt=system_prompt)
                draft_answer = draft_output.text

                # Pass-2: evidence-grounded self-refinement.
                refine_prompt = render_self_rag_refine_prompt(
                    query=query,
                    draft_answer=draft_answer,
                    retrieved_results=retrieved,
                    prompt_cfg=prompt_cfg,
                )
                refine_output = self.generator.generate(prompt=refine_prompt, system_prompt=system_prompt)
                parsed = _parse_self_rag_refine_json(refine_output.text)
                self_rag_decision = parsed.get("decision", "")
                self_rag_reason = parsed.get("reason", "")
                answer = parsed.get("final_answer", "").strip() or draft_answer

                # Keep both prompts for traceability.
                prompt = f"{prompt}\n\n[SELF_RAG_REFINE_PROMPT]\n{refine_prompt}"
            else:
                raise ValueError(f"Unsupported generation.variant: {self.generation_variant}")
        except Exception as exc:  # noqa: BLE001
            status = "failed"
            error_message = str(exc)

        latency = time.perf_counter() - start
        chunk_cfg = self.config.get("chunking", {})
        emb_cfg = self.config.get("embedding", {})
        gen_cfg = self.config.get("generation", {})

        record = {
            "timestamp": datetime.now().isoformat(),
            "experiment_name": self.experiment_name,
            "query": query,
            "retriever_type": self.retrieval_type,
            "embedding_model": emb_cfg.get("model_name", ""),
            "generation_model": gen_cfg.get("model", ""),
            "generation_variant": self.generation_variant,
            "chunk_strategy": chunk_cfg.get("strategy", "auto"),
            "chunk_size_chars": chunk_cfg.get("chunk_size_chars", 1800),
            "overlap_sentences": chunk_cfg.get("overlap_sentences", 2),
            "top_k": self.top_k,
            "retrieved_results": [item.to_dict() for item in retrieved],
            "final_prompt": prompt[: self.logger.prompt_preview_chars],
            "answer": answer,
            "draft_answer": draft_answer,
            "self_rag_decision": self_rag_decision,
            "self_rag_reason": self_rag_reason,
            "run_status": status,
            "latency_sec": round(latency, 4),
            "error_message": error_message,
        }
        self.logger.log_record(record)
        return record

    def run_queries(self, queries: List[str]) -> List[Dict[str, Any]]:
        """批量执行 query。"""
        results: List[Dict[str, Any]] = []
        for query in queries:
            results.append(self.answer_query(query))
        return results
