# GraphRAG for Multi-Hop Question Answering

Does adding a knowledge graph on top of vector search help a RAG system find the right evidence for **multi-hop questions**?

This project compares plain dense retrieval with dense retrieval re-ranked using a graph built from the documents. Everything runs locally and for free (Ollama + Qdrant).

![Dense vs dense + graph](results/final_dense_vs_graph.png)

## Problem

Some questions cannot be answered from a single passage. For example:

> _"The director of the film X was born in which city?"_

The first passage (about the film) names the director. The second passage (about the director) holds the answer. A vector search matches the question to the film passage easily, but the director passage shares few words with the question, so it often ranks too low and the answer is never found.

**Research question:** does using the links between passages improve retrieval of _all_ the evidence a question needs?

## Dataset

[HotpotQA](https://hotpotqa.github.io/) (distractor setting, validation split). Every question comes with 2 gold passages and 8 distractor passages.

| Question type  | Meaning                                                                                       | Share of final set |
| -------------- | --------------------------------------------------------------------------------------------- | ------------------ |
| **Bridge**     | The second passage is reached through an intermediate entity (needs real multi-hop reasoning) | 397 of 500         |
| **Comparison** | Both entities are named in the question (e.g. "Who is older, A or B?")                        | 103 of 500         |

Splits (one seeded shuffle, no overlap):

- **Dev:** 100 questions, used for building and tuning.
- **Final:** 500 questions, run once with frozen settings. Nothing was tuned on it.

## Methods

**Dense (baseline).** Each passage (`title + text`) is embedded with `nomic-embed-text` and stored in Qdrant. The question is embedded the same way and the top-k passages by cosine similarity are returned.

**Dense + graph (re-ranking).**

1. An LLM (`qwen3.5:9b`, local) extracts entities and relations from every passage.
2. A graph is built with passages as nodes. Passage A links to passage B when A mentions the entity that B is about (matched by title).
3. At query time, dense scores are computed for all passages. The top **S = 2** passages become seeds, and every passage linked to a seed gets a bonus equal to that seed's score:

```
final_score = dense_score + λ · bonus        (λ = 0.1)
```

With λ = 0 this is exactly the dense baseline. S and λ were chosen on the dev set and then frozen.

**Metric.** `all_gold@k` is the fraction of questions where **both** gold passages are in the top k. This is the multi-hop metric: finding only one of the two passages does not count.

## Results

Final set, 500 questions, `all_gold@k` (higher is better).

|                               | k = 2     | k = 5     | k = 10    |
| ----------------------------- | --------- | --------- | --------- |
| **Overall**: Dense            | 0.528     | 0.770     | 0.856     |
| **Overall**: Dense + graph    | **0.608** | **0.860** | **0.926** |
| **Bridge**: Dense             | 0.426     | 0.710     | 0.819     |
| **Bridge**: Dense + graph     | **0.572** | **0.829** | **0.907** |
| **Comparison**: Dense         | **0.922** | **1.000** | 1.000     |
| **Comparison**: Dense + graph | 0.748     | 0.981     | 1.000     |

What this shows:

- **Bridge questions improve at every k** (for example 0.710 to 0.829 at k = 5). This is where the graph is meant to help.
- At k = 5, the share of questions missing at least one gold passage falls from 23.0% to 14.0%.
- **Comparison questions get slightly worse at small k** (0.922 to 0.748 at k = 2). Both entities are already in the question, so dense search handles them well. Linked passages can push a correct one out of the top 2, and this is the cost of the method.
- Overall MRR is slightly lower with the graph (0.941 to 0.922). The graph helps find the second passage but does not improve the ranking of the first.

Notes on how far to trust this:

- It is one run on 500 questions, and no significance test has been run yet, so treat small differences with caution.
- The gain on the final set is smaller than on dev (as expected after tuning on dev).
- Only **retrieval** is evaluated. Answer quality (EM/F1) is not measured.

## How to run

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/).

```bash
# 1. install dependencies
uv sync

# 2. download the local models
ollama pull qwen3.5:9b
ollama pull nomic-embed-text:v1.5
```

Run the pipeline (use `--set dev` for a quick test on 100 questions, `--set final` for the real run):

```bash
# data
uv run python dataset.py --set final

# dense baseline
uv run python embed.py --set final
uv run python index.py --set final
uv run python retrieve.py --set final --k 10

# graph
uv run python extract_entities.py --set final     # slow: one LLM call per passage (hours)
uv run python build_graph.py --set final
uv run python retrieve_graph.py --set final --k 10 --seeds 2 --lams 0.1

# evaluate both systems
uv run python eval_retrieval.py --results results/final_dense_retrieval.json --set final --ks 2 5 10
uv run python eval_retrieval.py --results results/final_graph_S2_l0.1_retrieval.json --set final --ks 2 5 10

# plot
uv run python plot_results.py \
  --dense results/final_dense_retrieval_metrics.json \
  --graph results/final_graph_S2_l0.1_retrieval_metrics.json \
  --out results/final_dense_vs_graph.png
```

Entity extraction saves progress after every passage, so if it is interrupted you can run the same command again and it continues where it stopped.

## Project structure

| File                  | Job                                                 |
| --------------------- | --------------------------------------------------- |
| `dataset.py`          | Sample questions and build the passage corpus       |
| `embed.py`            | Embed all passages                                  |
| `index.py`            | Load vectors into Qdrant                            |
| `retrieve.py`         | Dense top-k search                                  |
| `extract_entities.py` | LLM entity and relation extraction                  |
| `build_graph.py`      | Build the passage graph                             |
| `retrieve_graph.py`   | Graph re-ranking on top of dense scores             |
| `eval_retrieval.py`   | Compute retrieval metrics with confidence intervals |
| `plot_results.py`     | Plot dense vs dense + graph                         |
