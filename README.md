# Project Log: GraphRAG for Multi-Hop QA

Running notes for building the final README. Dev-set numbers are for development only, not for reporting.

## Setup

- Hardware: Apple M4 Pro, 24 GB unified memory
- Runtime: Ollama (local). Chat/extraction model: `qwen3.5:9b` (runs on the Metal GPU, 7.6 GB). Embeddings: `nomic-embed-text:v1.5`
- Package manager: uv. Vector DB: Qdrant (local mode, folder `qdrant_data/`)
- Qwen3.5 may produce "thinking" output. TODO: decide how to handle it for extraction and answering. Check `num_ctx` (default shown in `ollama ps` was 4096, too small)

## Data

- HotpotQA, distractor setting, validation split (7,405 questions), loaded from Hugging Face `hotpotqa/hotpot_qa` (parquet). The original CMU host (curtis.ml.cmu.edu) did not resolve (NXDOMAIN) on 2026-12-21
- License: CC BY-SA 4.0
- Sampling: one seeded shuffle (seed 42) of all validation indices. First 100 = **dev**, next 500 = **final** (no overlap). Final is untouched until the design is frozen
- Corpus: paragraphs from the sampled questions pooled and deduplicated by title. One paragraph = one chunk (no further chunking). Records: `paragraph_id`, `title`, `paragraph`, `sentences`
- Gold labels per question: `gold_ids` (paragraph ids), `gold_titles`, `gold_sentences`
- Contamination caveat: the LLM may have seen HotpotQA training data. Mention under limitations

## Pipeline (files and jobs)

| File                | Job                                                                                                 |
| ------------------- | --------------------------------------------------------------------------------------------------- |
| `dataset.py`        | sample questions, build corpus, write `data/processed/{set}_questions.json` and `{set}_corpus.json` |
| `embed.py`          | embed `search_document: {title}. {paragraph}` -> `cache/{set}_embed_vectors.npy` + meta             |
| `index.py`          | vectors + corpus -> Qdrant collection `{set}_nomic_title_paragraph` (cosine)                        |
| `retrieve.py`       | embed `search_query: {question}`, top-k from Qdrant -> `results/{set}_dense_retrieval.json`         |
| `eval_retrieval.py` | Recall@k, all-gold@k, Hit@k, Precision@k, MRR, per question type, bootstrap 95% CI                  |

Results format (shared by every retriever): `{"meta": {...}, "results": {question_id: {"ids": [...], "scores": [...]}}}`

## Design decisions

- Validation (not train) for evaluation: comparability with published work, less contamination, and tuning is separated from reporting
- Title prepended to the paragraph for embedding (ablation planned: paragraph only)
- Nomic task prefixes used (`search_document:` / `search_query:`). Ablation planned: prefixes on vs off. TODO: verify prefix strings on the model card
- Main metric for the multi-hop claim: all-gold@k (both gold paragraphs retrieved), reported at small k (2, 5), split by bridge/comparison

## Results so far (DEV, 100 questions, corpus about 900 paragraphs): dense baseline

| metric      | overall | bridge (n=79) | comparison (n=21) |
| ----------- | ------- | ------------- | ----------------- |
| all_gold@2  | 0.510   | 0.380         | 1.000             |
| all_gold@5  | 0.780   | 0.722         | 1.000             |
| all_gold@10 | 0.920   | 0.899         | 1.000             |
| hit@2       | 0.960   | 0.949         | 1.000             |
| MRR         | 0.932   | 0.915         | 1.000             |

Observations:

- Large gap between hit@2 (0.96) and all_gold@2 (0.51): the retriever finds one hop but often misses the other (the multi-hop problem)
- Comparison questions are perfect (both entities are named in the question). Headroom for GraphRAG is on bridge questions at small k
- At k=10 the baseline is nearly saturated (0.92), so compare systems at k=2 and k=5
- The pool is small (easy). Final set is bigger and should be harder. Dev confidence intervals are wide

## TODO

- [ ] Hand error analysis: bridge questions with all_gold@5 = 0 (which paragraph missed, what ranked above)
- [ ] BM25 retriever (same results format)
- [ ] Hybrid (BM25 + dense), reranker
- [ ] Graph pipeline: triple extraction, entity resolution, graph build, hop expansion
- [ ] `generate.py` + answer evaluation (EM / F1, official normalization)
- [ ] Ablations: title on/off, prefixes on/off, hops, k, model size (4b vs 9b)
- [ ] Final run on the `final` set with frozen settings; cost and latency per system
- [ ] README results, error analysis, limitations; resume bullet from measured numbers only
