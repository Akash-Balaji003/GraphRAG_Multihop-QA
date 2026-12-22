"""Graph-augmented retrieval: dense scores + a bonus for paragraphs linked to the top seeds.

For each question:
  1. dense score (cosine) for EVERY paragraph
  2. seeds = top S paragraphs by dense score
  3. bonus(p) = highest seed score among the seeds that p is linked to in the graph (one hop, either direction)
  4. final score = dense score + lam * bonus
  5. keep the top k by final score

With lam = 0 this is exactly dense retrieval (used as a sanity check).

Usage:
    uv run python retrieve_graph.py --set dev --k 10 --seeds 3 --lams 0.5
    uv run python retrieve_graph.py --set dev --seeds 1 2 3 5 --lams 0 0.25 0.5 1.0   # a small grid

Reads:   data/processed/{set}_questions.json   (question text only; no gold labels are used)
         cache/{set}_embed_vectors.npy, cache/{set}_graph.pkl
Writes:  results/{set}_graph_S{S}_l{lam}_retrieval.json  (one file per setting)
"""

import argparse
import json
import pickle
from pathlib import Path

import networkx as nx
import numpy as np
import ollama

EMBED_MODEL = "nomic-embed-text:v1.5"
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def l2_normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def load_query_vectors(set_name, questions):
    """Embed the questions once and cache them, so a grid of runs does not re-embed."""
    path = CACHE_DIR / f"{set_name}_query_vectors.npz"
    ids = np.array([q["id"] for q in questions])
    if path.exists():
        cached = np.load(path)
        if np.array_equal(cached["ids"], ids):
            return cached["vectors"]

    texts = [f"{QUERY_PREFIX}{q['question']}" for q in questions]
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors.extend(ollama.embed(model=EMBED_MODEL, input=texts[i : i + BATCH_SIZE])["embeddings"])
    vectors = np.asarray(vectors, dtype=np.float32)
    np.savez(path, ids=ids, vectors=vectors)
    return vectors


def load_neighbors(set_name):
    """paragraph_id -> set of paragraph_ids linked to it (either direction)."""
    with (CACHE_DIR / f"{set_name}_graph.pkl").open("rb") as f:
        G = pickle.load(f)
    U = nx.Graph(G)
    return {n: set(U[n]) for n in U.nodes}


# ---------------------------------------------------------------------------
# Stage 1: first-stage scores (swap this function for hybrid later)
# ---------------------------------------------------------------------------

def first_stage_scores(query_vec, corpus_vecs):
    """Cosine similarity between the query and every paragraph (vectors are L2-normalized)."""
    return corpus_vecs @ query_vec


# ---------------------------------------------------------------------------
# Stage 2: graph bonus
# ---------------------------------------------------------------------------

def graph_rerank(scores, neighbors, n_seeds, lam):
    """Return the final score for every paragraph."""
    seeds = np.argsort(-scores, kind="stable")[:n_seeds]
    bonus = np.zeros_like(scores)
    for s in seeds:
        for n in neighbors.get(int(s), ()):
            bonus[n] = max(bonus[n], scores[s])
    return scores + lam * bonus


def top_k(scores, k):
    order = np.argsort(-scores, kind="stable")[:k]
    return [int(i) for i in order], [round(float(scores[i]), 4) for i in order]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[3])
    parser.add_argument("--lams", type=float, nargs="+", default=[0.5])
    args = parser.parse_args()

    # ---- Block 1: load questions, vectors, graph ----
    questions = json.loads((PROCESSED_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))
    corpus_vecs = l2_normalize(np.load(CACHE_DIR / f"{args.set}_embed_vectors.npy"))
    query_vecs = l2_normalize(load_query_vectors(args.set, questions))
    neighbors = load_neighbors(args.set)
    print(f"{len(questions)} questions, {len(corpus_vecs)} paragraphs, "
          f"{sum(len(v) for v in neighbors.values()) // 2} linked pairs")

    # ---- Block 2: stage 1, dense scores for every paragraph and question ----
    all_scores = [first_stage_scores(qv, corpus_vecs) for qv in query_vecs]

    # ---- Block 3: sanity check against the Qdrant-based dense results ----
    dense_file = RESULTS_DIR / f"{args.set}_dense_retrieval.json"
    if dense_file.exists():
        dense = json.loads(dense_file.read_text(encoding="utf-8"))["results"]
        same = sum(
            top_k(s, args.k)[0] == dense[q["id"]]["ids"][: args.k]
            for q, s in zip(questions, all_scores)
        )
        print(f"sanity check: numpy dense top-{args.k} equals the Qdrant dense results "
              f"for {same}/{len(questions)} questions (small differences can come from ties)")

    # ---- Block 4: one run per (seeds, lam) setting ----
    RESULTS_DIR.mkdir(exist_ok=True)
    for n_seeds in args.seeds:
        for lam in args.lams:
            system = f"graph_S{n_seeds}_l{lam}"
            retrieved = {}
            for q, scores in zip(questions, all_scores):
                final = graph_rerank(scores, neighbors, n_seeds, lam)
                ids, vals = top_k(final, args.k)
                retrieved[q["id"]] = {"ids": ids, "scores": vals}

            output = {
                "meta": {
                    "system": system,
                    "set": args.set,
                    "k": args.k,
                    "seeds": n_seeds,
                    "lambda": lam,
                    "first_stage": "dense (nomic-embed-text:v1.5, cosine)",
                    "graph": f"{args.set}_graph.pkl, one hop, both directions",
                },
                "results": retrieved,
            }
            out_path = RESULTS_DIR / f"{args.set}_{system}_retrieval.json"
            out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
            print(f"saved {out_path}")


if __name__ == "__main__":
    main()