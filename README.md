# GraphRAG for Multi-Hop Question Answering

> Does adding graph traversal to vector retrieval improve multi-hop QA over strong non-graph baselines, and at what cost?

## Overview

Standard retrieval-augmented generation (RAG) retrieves the chunks most similar to a question. It struggles on **multi-hop questions**, where the answer needs facts from several documents and the link between them is not visible from the question alone.

This project builds a graph-augmented retriever (knowledge graph + vector search) and compares it against several non-graph baselines on HotpotQA, using only local models.

*TODO: add a 2-3 sentence summary of the main finding once results exist.*

## Research Questions

1. Does graph expansion improve answer quality (EM / F1) over BM25, dense, hybrid and reranked RAG?
2. Does it improve retrieval of the gold supporting paragraphs?
3. For which question types (bridge vs. comparison, number of hops) does it help or hurt?
4. What are the costs (indexing time, LLM calls) and the main failure modes?

## Dataset

- **HotpotQA**, distractor setting, dev split.
- Subset: *TODO: N questions, random seed.*
- Corpus: paragraphs from the subset, pooled and deduplicated.
- Source: https://hotpotqa.github.io/

## Systems Compared

| ID | System | Description |
|----|--------|-------------|
| S0 | No retrieval | LLM answers from the question alone |
| S1 | BM25 | Sparse lexical retrieval |
| S2 | Dense | Embedding-based retrieval |
| S3 | Hybrid | BM25 + dense fusion |
| S4 | Hybrid + rerank | S3 with a reranking step |
| S5 | GraphRAG | Graph traversal combined with vector retrieval |

*TODO: edit as the final set of systems is decided.*

## Method

### Models
- Chat / extraction model: `qwen3.5:9b` (via Ollama, local)
- Embedding model: `nomic-embed-text:v1.5` (via Ollama, local)
- Temperature 0, context window: *TODO*
- The same LLM is used across all systems in a comparison.

### Baselines
*TODO: chunking, top-k, fusion method, reranker, prompt template.*

### Graph Construction
*TODO: triple extraction prompt, relation vocabulary, entity resolution, graph store.*

### Graph-Augmented Retrieval
*TODO: seed selection, number of hops, ranking of expanded candidates.*

## Evaluation

- **Answer quality:** Exact Match and F1 (official HotpotQA normalization).
- **Retrieval quality:** recall of gold supporting paragraphs at k.
- **Statistics:** bootstrap confidence intervals over questions.
- **Efficiency:** indexing time, LLM calls, latency per question.

## Results

*TODO: main results table (all systems, EM / F1 / recall, with confidence intervals).*

### Breakdown by question type
*TODO*

### Ablations
*TODO: hops, top-k, nomic prefixes on/off, model size, extraction prompt.*

## Error Analysis

*TODO: taxonomy of failures (extraction errors, entity-merge mistakes, hop explosion, retrieval misses) with examples.*

## Limitations

*TODO: small local models, subset size, single dataset, noisy extraction, etc.*

## Reproducing This Work

```
# 1. Install Ollama and pull the models
ollama pull qwen3.5:9b
ollama pull nomic-embed-text:v1.5

# 2. Create an environment and install dependencies
# TODO: exact commands

# 3. Download data and run experiments
# TODO: exact commands
```

## Project Structure

```
data/         raw and processed data (not committed)
cache/        cached LLM and embedding outputs (not committed)
src/          source code
results/      metrics, tables and plots
notebooks/    exploration and error analysis
report/       write-up
config.yaml   all settings
```

## References

- Yang et al. (2018). HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering.
- Edge et al. (2024). From Local to Global: A Graph RAG Approach to Query-Focused Summarization.
- Gutiérrez et al. (2024). HippoRAG.
- Guo et al. (2024). LightRAG.
- Zhang et al. (2023). End-to-End Beam Retrieval for Multi-Hop Question Answering.

*TODO: verify the citations and add full links.*

## License

*TODO*
