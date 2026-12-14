# flan-t5-faiss-rag
# Two-Stage Hybrid RAG with FLAN-T5-XL & FAISS

A controlled retrieval and end-to-end QA benchmark evaluating sparse (BM25), dense (`all-MiniLM-L6-v2` + FAISS), Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking paired with FP16 `google/flan-t5-xl` on a single NVIDIA Tesla T4 GPU.

## Experimental Setup
- **Corpus:** All 2,067 unique Wikipedia passages from `rajpurkar/squad` v1.1 validation.
- **Evaluation Split:** 200 seeded held-out questions (`seed=42`).
- **Stage 1 (Retrieval):** BM25Okapi vs. `all-MiniLM-L6-v2` (384-dim, cosine via `faiss.IndexFlatIP`) vs. Hybrid RRF ($k=60$) vs. `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking over Hybrid Top-20.
- **Stage 2 (Generation):** `google/flan-t5-xl` (3B parameters, FP16, `device_map="auto"`, `max_length=768`, greedy decoding), evaluated via official normalized SQuAD Exact Match (EM) and Token F1.
- **Correctness Guard:** Unit-tested `safe_faiss_search` to filter FAISS `-1` sentinel indices when fewer than `top_k` entries exist.

## Retrieval Benchmark (2,067 Passages, 200 Queries)

| Method | R@1 | R@3 | R@5 | MRR@5 |
| :--- | :---: | :---: | :---: | :---: |
| BM25 (Sparse Baseline) | 70.00 | 81.50 | 86.00 | 76.11 |
| FAISS Dense (`all-MiniLM-L6-v2`) | 57.50 | 77.00 | 83.50 | 67.50 |
| Hybrid RRF (BM25 + FAISS, $k=60$) | 67.50 | 85.50 | 91.50 | 76.77 |
| **Hybrid + Cross-Encoder Rerank** | **83.00** | **96.00** | **97.00** | **89.08** |

## End-to-End QA Benchmark (`FLAN-T5-XL` FP16, Peak VRAM: 6.85 GB)

| Setting | Exact Match (EM) | Token F1 | Latency (ms/q) |
| :--- | :---: | :---: | :---: |
| Closed-Book (No RAG) | 4.00 | 13.07 | 120.0 |
| FAISS Dense RAG (Top-3) | 66.00 | 70.50 | 404.2 |
| **Hybrid + Reranked RAG (Top-3)** | **76.50** | **81.85** | 427.5 |
| Oracle Context (Upper Bound) | 89.50 | 93.71 | 205.8 |

## Key Findings
1. **Dense vs. Lexical Complementarity:** Standalone dense retrieval trailed BM25 by 12.5 points on R@1 for entity-heavy queries; RRF fusion lifted R@5 to 91.5%, and cross-encoder reranking reached **83.0% R@1 (+25.5 over FAISS Dense)** and **96.0% R@3**.
2. **End-to-End Accuracy vs. Distractor Ceiling:** Two-stage reranking boosted `FLAN-T5-XL` by **+10.5 EM / +11.35 F1** over dense RAG at only +23.3 ms/query overhead. However, a 13.0-point EM gap remains below the single-passage Oracle despite 96.0% R@3, quantifying the accuracy cost of distractor passages in top-3 concatenation.
