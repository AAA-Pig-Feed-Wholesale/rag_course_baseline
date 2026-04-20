# RAG Course Baseline (LangChain)

## Quick Add-on: Advanced Variant + FactScore-Lite

---

### 1) Vanilla vs Self-RAG Lite

- Config key: `generation.variant` in `configs/config.yaml`
- Available values: `vanilla`, `self_rag_lite`

**Run comparison:**

```powershell
python scripts/compare_variants.py --config configs/config.yaml
```

### 2) zero-shot vs instruction-tuned

- Config keys:
- `experiment.zero_shot_models`
- `experiment.instruction_tuned_models`

**Run comparison:**

```powershell
python scripts/compare_model_groups.py --config configs/config.yaml
```

### 3) FactScore-style factuality (FactScore-Lite)

**Lexical mode (no API):**

```powershell
python scripts/evaluate_factscore.py --predictions outputs/<exp>/<run_id>/predictions.jsonl --method lexical
```

**LLM judge mode (uses API):**

```powershell
python scripts/evaluate_factscore.py --predictions outputs/<exp>/<run_id>/predictions.jsonl --method llm --config configs/config.yaml --judge-model qwen-plus
```

**Outputs:**
- `factscore_lite_summary.json`
- `factscore_lite_per_query.jsonl`
- `factscore_lite_per_query.csv`

---

用于 CS6493 Topic 4 的课程项目基线框架：支持 `BM25` 与 `Dense(FAISS)` 检索，支持 `qwen-plus` 与 `deepseek-v3.2` 生成模型，支持配置化实验与日志复现。

## 1. 项目结构

```text
rag_course_baseline/
├─ configs/
│  ├─ config.yaml
│  ├─ experiment_bm25_qwen.yaml
│  └─ experiment_dense_deepseek.yaml
├─ data/sample/
├─ queries/sample_queries.jsonl
├─ scripts/
│  ├─ build_index.py
│  ├─ run_experiment.py
│  ├─ compare_retrievers.py
│  ├─ compare_generators.py
│  ├─ compare_cross.py
│  └─ evaluate.py
├─ src/raglab/
├─ indexes/
├─ logs/
├─ outputs/
├─ requirements.txt
└─ .env.example
```

## 2. 快速开始（一步一步）

### Step 1: 安装依赖

```powershell
cd rag_course_baseline
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
copy .env.example .env
```

不要在 Anaconda `base` 环境直接运行本项目，避免 LangChain 版本冲突。

在 `.env` 中填写：

- `DASHSCOPE_API_KEY=...`
- `DEEPSEEK_API_KEY=...`

### Step 2: 准备数据

将数据放到 `paths.data_dir`（默认 `./data/sample`），支持：

- `md`, `markdown`, `txt`, `json`, `jsonl`

说明：

- `json/jsonl` 默认读取字段 `text`
- 可在 `configs/config.yaml` 修改 `data.json_text_field`

### Step 3: 切块（自动执行）

运行索引或实验命令时会自动执行切块：

- Markdown 文件走 `MarkdownSplitter`（两级切块）
- 非 Markdown 文件走 `PlainTextSplitter`

切块参数在 `configs/config.yaml` 的 `chunking` 段配置。

### Step 4: Embedding（重点说明）

README 这里明确说明：**Embedding 不是缺失，而是按检索方式分支执行**。

- `BM25`：不使用 embedding（词项匹配）
- `Dense(FAISS)`：必须先做 embedding，再建向量索引

也就是说，当你执行下面命令时：

```powershell
python scripts/build_index.py --config configs/config.yaml --retriever dense
```

内部流程是：

1. 加载文档  
2. 切块  
3. 调用 embedding 模型编码 chunk（默认 `BAAI/bge-m3`）  
4. 写入 FAISS 索引  

Embedding 配置位置：

- `embedding.provider`
- `embedding.model_name`
- `embedding.device`
- `embedding.normalize_embeddings`

都在 `configs/config.yaml` 中。

### Step 5: 构建索引

```powershell
# 只构建 BM25（不走 embedding）
python scripts/build_index.py --config configs/config.yaml --retriever bm25

# 只构建 Dense FAISS（会执行 embedding）
python scripts/build_index.py --config configs/config.yaml --retriever dense

# 两者都构建
python scripts/build_index.py --config configs/config.yaml --retriever all
```

### Step 6: 单条与批量实验

```powershell
# 单条 query
python scripts/run_experiment.py --config configs/config.yaml --query "What is BM25 in RAG?"

# 批量 query（默认 experiment.queries_file）
python scripts/run_experiment.py --config configs/config.yaml
```

### Step 7: 2x2 交叉实验（课程主实验）

需求是 `bm25,dense × qwen-plus,deepseek-v3.2`，直接运行：

```powershell
python scripts/compare_cross.py --config configs/config.yaml
```

可显式指定组合：

```powershell
python scripts/compare_cross.py --config configs/config.yaml --retrievers bm25,dense --models qwen-plus,deepseek-v3.2
```

### Step 8: 评测（有金标时）

```powershell
python scripts/evaluate.py --predictions outputs/<exp>/<run_id>/predictions.jsonl --gold data/<your_gold>.jsonl
```

## 3. 常用配置项（`configs/config.yaml`）

### 路径

- `paths.data_dir`
- `paths.index_dir`
- `paths.output_dir`
- `paths.log_dir`

### 切块

- `chunking.strategy` (`auto|markdown|plain_text`)
- `chunking.chunk_size_chars`
- `chunking.overlap_sentences`

### 检索

- `retrieval.type` (`bm25|dense`)
- `retrieval.top_k`

### Embedding

- `embedding.provider`
- `embedding.model_name`（默认 `BAAI/bge-m3`）
- `embedding.device`
- `embedding.normalize_embeddings`

### 生成

- `generation.model` (`qwen-plus|deepseek-v3.2`)
- `generation.temperature`
- `generation.max_tokens`
- `generation.top_p`

## 4. 输出与日志

每次运行会产出：

- 详细日志：`logs/<experiment_name>/<run_id>/records.jsonl`
- 摘要日志：`logs/<experiment_name>/<run_id>/summary.csv`
- 预测结果：`outputs/<experiment_name>/<run_id>/predictions.jsonl`

`compare_cross.py` 还会产出：

- `outputs/compare_cross_<timestamp>.csv`
- `outputs/compare_cross_<timestamp>.jsonl`

## 5. 输出结果解释（给非开发同学）

### 5.1 `predictions.jsonl` 是什么

- 一行代表一个 query 的完整结果。
- 这是最重要的“问答结果文件”，适合直接做人工检查和报告引用。

常见字段解释：

- `query`：输入问题。
- `answer`：模型最终回答。
- `run_status`：运行状态，`success` 表示成功，`failed` 表示失败。
- `latency_sec`：该 query 端到端耗时（秒）。
- `retriever_type`：检索方式（`bm25` 或 `dense`）。
- `generation_model`：生成模型（如 `qwen-plus`）。
- `retrieved_results`：检索到的证据列表（Top-K）。
- `retrieved_results[*].chunk_id`：证据块 ID，可用于追溯。
- `retrieved_results[*].doc_id`：来源文档 ID。
- `retrieved_results[*].text`：证据文本内容。
- `retrieved_results[*].metadata.source_path`：证据来源文件路径。
- `final_prompt`：送给生成模型的 prompt（可能被截断保存）。
- `error_message`：失败时的错误信息，成功时通常为空字符串。

### 5.2 `records.jsonl` 和 `summary.csv` 区别

- `records.jsonl`：详细日志，字段最全，适合调试和复盘。
- `summary.csv`：摘要日志，每行一条 query 的核心指标，适合做表格统计。

### 5.3 怎么判断这次实验可用

满足以下条件可认为该条实验结果有效：

1. `run_status = success`
2. `answer` 非空
3. `retrieved_results` 非空，且能看到合理证据
4. `error_message` 为空

## 6. 常见问题

1. `ModuleNotFoundError: yaml`
   - 未安装依赖，执行 `python -m pip install -r requirements.txt`
2. Dense 索引构建慢
   - 这是 embedding 阶段在运行，属于正常现象
   - 可调整 `embedding.device` 或 `batch_size`
3. API 鉴权失败
   - 检查 `.env` 的 key
   - 检查 `generation.providers` 与 `generation.model_routes`
4. 检索结果为空
   - 确认 `paths.data_dir` 有有效文本
   - 先执行 `build_index.py`
5. `ImportError` 出现在 `langchain_openai`（常见于 `langchain-core` 版本不匹配）
   - 不要使用 `base` 环境
   - 重新创建独立 `.venv` 并按 README 重新安装

## 7. 组员实验手册

为方便小组成员直接开展实验，请阅读：

- [实验执行与参数调整指南](./docs/实验执行与参数调整指南.md)

## 8. 新增实验脚本（增强版）

本仓库已补充以下能力：

- `scripts/evaluate_rag_quality.py`
  - 输出检索质量指标：`retrieval_hit_at_k / precision_at_k / recall_at_k / mrr`
  - 输出引用质量指标：`citation_grounded_rate` 及（可选）`citation_precision/recall`
  - 输出幻觉代理指标：`hallucination_proxy_rate`
- `scripts/compare_model_groups.py`
  - 支持 `zero-shot` vs `instruction-tuned` 模型分组对比
  - 通过 `experiment.zero_shot_models` 和 `experiment.instruction_tuned_models` 配置
