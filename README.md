# GraphRAG for Multi-Hop Question Answering

Does adding a knowledge graph on top of vector search help a RAG system answer **multi-hop questions**, the ones that need facts from more than one document?

This project compares a standard dense-retrieval RAG system with the same system plus graph-based re-ranking. Everything runs locally at zero cost (Ollama + Qdrant).

## Summary

On 500 held-out HotpotQA questions, graph-based re-ranking:

- found **all the needed passages** in the top 5 for **86%** of questions, versus 77% for dense search,
- raised **exact-match answer accuracy from 51.2% to 56.2%** (25 more questions answered correctly, p < 0.001),
- helped most on multi-hop (bridge) questions, and slightly hurt simple comparison questions.

![Retrieval: dense vs dense + graph](results/final_dense_vs_graph.png)

## Problem

Some questions cannot be answered from a single passage. For example:

> _"The director of the film X was born in which city?"_

The first passage (about the film) names the director. The second passage (about the director) holds the answer. Vector search matches the question to the film passage easily, but the director passage shares few words with the question, so it often ranks too low and the answer is never found.

**Research question:** does using the links between passages find more of the evidence a question needs, and does that lead to better answers?

## Dataset

[HotpotQA](https://hotpotqa.github.io/) (distractor setting, validation split). Each question comes with 2 gold passages and 8 distractor passages.

| Question type  | Meaning                                                                       | Final set     |
| -------------- | ----------------------------------------------------------------------------- | ------------- |
| **Bridge**     | The second passage is reached through an intermediate entity (real multi-hop) | 397 questions |
| **Comparison** | Both entities are named in the question (e.g. "Who is older, A or B?")        | 103 questions |

Splits (one seeded shuffle, no overlap):

- **Dev:** 100 questions, used for building and tuning.
- **Final:** 500 questions, run once with frozen settings. Nothing was tuned on it.

## How it works

```
question ──► dense search (Qdrant) ──► graph re-ranking ──► top 5 passages ──► LLM ──► answer
```

**1. Dense search (baseline).** Each passage (`title + text`) is embedded with `nomic-embed-text` and stored in Qdrant. The question is embedded the same way and passages are scored by cosine similarity.

**2. Graph re-ranking.**

- A local LLM (`qwen3.5:9b`) extracts entities and relations from every passage.
- A graph is built with passages as nodes. Passage A links to passage B when A mentions the entity that B is about (matched by title).
- At query time, the top **2** dense passages become seeds, and every passage linked to a seed gets a bonus equal to that seed's score:

```
final_score = dense_score + λ · bonus        (λ = 0.1)
```

With λ = 0 this is exactly the dense baseline. The number of seeds and λ were chosen on the dev set, then frozen.

**3. Answer generation.** The top 5 passages and the question go to `qwen3.5:9b`, which replies with a short answer. The prompt is identical for every system, so the only difference is which passages the LLM sees.

**Metrics**

- **all_gold@k:** share of questions where _both_ gold passages are in the top k (finding only one does not count).
- **EM / F1:** the official HotpotQA answer scores. EM needs an exact match, and F1 gives partial credit for overlapping words.

## Results

All numbers are on the 500 final questions.

### Retrieval: all_gold@k

|                               | k = 2     | k = 5     | k = 10    |
| ----------------------------- | --------- | --------- | --------- |
| **Overall**: Dense            | 0.528     | 0.770     | 0.856     |
| **Overall**: Dense + graph    | **0.608** | **0.860** | **0.926** |
| **Bridge**: Dense             | 0.426     | 0.710     | 0.819     |
| **Bridge**: Dense + graph     | **0.572** | **0.829** | **0.907** |
| **Comparison**: Dense         | **0.922** | **1.000** | 1.000     |
| **Comparison**: Dense + graph | 0.748     | 0.981     | 1.000     |

### Answers: EM and F1

| System              | What the LLM sees                | EM        | F1        |
| ------------------- | -------------------------------- | --------- | --------- |
| LLM only            | the question                     | 0.210     | 0.282     |
| LLM + dense         | top-5 dense passages             | 0.512     | 0.669     |
| LLM + dense + graph | top-5 re-ranked passages         | **0.562** | **0.710** |
| LLM + gold passages | the 2 correct passages (ceiling) | 0.660     | 0.818     |

|                     | Bridge EM | Comparison EM |
| ------------------- | --------- | ------------- |
| LLM + dense         | 0.458     | **0.718**     |
| LLM + dense + graph | **0.526** | 0.699         |

**Dense vs dense + graph, question by question.** The graph answered 38 questions correctly that dense got wrong, and dense answered 13 correctly that the graph got wrong (exact sign test p = 0.0006). The F1 gain is +4 points (95% CI +1.7 to +6.6).

### What the results show

- **The gain comes from better evidence.** The graph gave the LLM both gold passages on 53 more questions than dense did (and lost them on 8). On those 53 questions, EM rose from 0.26 to 0.77.
- **Bridge questions improve at every k** in retrieval and by 6.8 points in EM. This is where links between passages matter.
- **Comparison questions get worse at small k.** all_gold@2 falls from 0.922 to 0.748. Both entities are already in the question, so dense search handles them, and linked passages can push a correct one out of the top 2. At the answer level the difference is about 2 questions out of 103, within noise.
- **The graph closes about a third of the gap** between dense search and the gold-passage ceiling. The rest is limited by the LLM itself, which gets only 66% EM even with the correct passages.
- **The LLM does not already know the answers.** Without any passages it scores 0.21 EM, so the gains are not memorization.

## Limitations

- One run on 500 questions, with one LLM and one prompt.
- HotpotQA bridge questions were built from Wikipedia hyperlinks, which favours a method that links passages. Results on other datasets may differ.
- The graph links passages by matching entity names to titles. The extracted relation types do not affect the score.
- EM is strict ("Antonio Vivaldi" does not match "Antonio Lucio Vivaldi"), so F1 is the fairer score.
- The retrieval gains were not tested for significance. The answer-level gain was.

## How to run

Requirements: Python (version in `.python-version`), [uv](https://docs.astral.sh/uv/), and [Ollama](https://ollama.com/).

```bash
uv sync
ollama pull qwen3.5:9b
ollama pull nomic-embed-text:v1.5
```

Use `--set dev` for a quick test on 100 questions and `--set final` for the real run.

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

# retrieval evaluation
uv run python eval_retrieval.py --results results/final_dense_retrieval.json --set final --ks 2 5 10
uv run python eval_retrieval.py --results results/final_graph_S2_l0.1_retrieval.json --set final --ks 2 5 10
uv run python plot_results.py \
  --dense results/final_dense_retrieval_metrics.json \
  --graph results/final_graph_S2_l0.1_retrieval_metrics.json \
  --out results/final_dense_vs_graph.png

# answer generation (one run per system)
uv run python generate.py --set final --system none
uv run python generate.py --set final --system results/final_dense_retrieval.json --k 5
uv run python generate.py --set final --system results/final_graph_S2_l0.1_retrieval.json --k 5
uv run python generate.py --set final --system gold

# answer evaluation
uv run python eval_answers.py --set final --answers \
  results/final_answers_none.jsonl \
  results/final_answers_dense_k5.jsonl \
  results/final_answers_graph_S2_l0.1_k5.jsonl \
  results/final_answers_gold.jsonl
```

Entity extraction and answer generation save progress after every item. If they are interrupted, run the same command again and it continues where it stopped.

## Project structure

| File                  | Job                                           |
| --------------------- | --------------------------------------------- |
| `dataset.py`          | Sample questions and build the passage corpus |
| `embed.py`            | Embed all passages                            |
| `index.py`            | Load vectors into Qdrant                      |
| `retrieve.py`         | Dense top-k search                            |
| `extract_entities.py` | LLM entity and relation extraction            |
| `build_graph.py`      | Build the passage graph                       |
| `retrieve_graph.py`   | Graph re-ranking on top of dense scores       |
| `eval_retrieval.py`   | Retrieval metrics with confidence intervals   |
| `plot_results.py`     | Plot dense vs dense + graph                   |
| `generate.py`         | Generate answers with the local LLM           |
| `eval_answers.py`     | EM / F1 and paired comparison between systems |
| `analyze_answers.py`  | Link retrieval success to answer correctness  |
