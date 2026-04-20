# Topic 4 Overview

Retrieval-Augmented Generation (RAG) combines retrieval and generation to improve factual grounding.
In a baseline RAG system, the retriever selects relevant chunks and the generator produces final answers based on evidence.

## Why Retrieval Matters

If retrieval quality is poor, generation quality usually drops.
For course projects, BM25 is often a strong lexical baseline and dense retrieval is useful for semantic matching.

## Baseline Design

The baseline should be simple, reproducible, and easy to extend.
You can start from one retriever and one generator, then add controlled ablation settings.

### Logging Requirement

Every run should record model names, retrieval settings, chunk settings, and final answers.
This helps teammates reproduce results and compare experiments across domains.

## References

[1] Lewis et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.
[2] Course slides and project guidelines.

