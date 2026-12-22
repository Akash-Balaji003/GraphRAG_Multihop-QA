"""BM25 retrieval: keyword search over title + paragraph, same results format as the dense retriever.

Usage:
    uv run python retrieve_bm25.py --set dev --k 10

Reads:   data/processed/{set}_corpus.json
         data/processed/{set}_questions.json
Writes:  results/{set}_bm25_retrieval.json
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


def tokenize(text):
    """Lowercase and split into alphanumeric words. (Stopwords/stemming are ablations for later.)"""
    return re.findall(r"\w+", text.lower())


def doc_text(record):
    """Same text as the dense setup (title + paragraph), without the nomic prefix."""
    return f"{record['title']}. {record['paragraph']}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    # ---- Block 1: load corpus and questions ----
    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))
    questions = json.loads((PROCESSED_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))
    assert [r["paragraph_id"] for r in corpus] == list(range(len(corpus))), "corpus ids must be 0..N-1 in order"

    # ---- Block 2: build the BM25 index (in memory, takes a moment) ----
    tokenized_corpus = [tokenize(doc_text(r)) for r in corpus]
    bm25 = BM25Okapi(tokenized_corpus)  # default k1=1.5, b=0.75
    print(f"indexed {len(corpus)} paragraphs")

    # ---- Block 3: score every paragraph for every question, keep the top k ----
    retrieved = {}
    for q in questions:
        scores = bm25.get_scores(tokenize(q["question"]))  # one score per paragraph
        top = np.argsort(-scores, kind="stable")[: args.k]  # best first
        retrieved[q["id"]] = {
            "ids": [int(i) for i in top],
            "scores": [round(float(scores[i]), 4) for i in top],
        }

    # ---- Block 4: save in the shared results format ----
    output = {
        "meta": {
            "system": "bm25",
            "set": args.set,
            "k": args.k,
            "library": "rank_bm25.BM25Okapi",
            "k1": 1.5,
            "b": 0.75,
            "tokenizer": "lowercase, \\w+",
            "text": "title. paragraph",
        },
        "results": retrieved,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.set}_bm25_retrieval.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"saved {len(retrieved)} results to {out_path}")

    # ---- Block 5: print one example ----
    q = questions[0]
    print(f"\nquestion: {q['question']}")
    print(f"gold ids: {q['gold_ids']}")
    print(f"retrieved ids: {retrieved[q['id']]['ids']}")


if __name__ == "__main__":
    main()