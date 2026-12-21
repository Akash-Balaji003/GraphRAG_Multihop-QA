"""Dense retrieval: embed each question, search Qdrant, save the top-k paragraph ids and scores.

Usage:
    uv run python retrieve.py --set dev --k 10

Reads:   data/processed/{set}_questions.json
         Qdrant collection built by index.py
Writes:  results/{set}_dense_retrieval.json
"""

import argparse
import json
from pathlib import Path

import ollama
from qdrant_client import QdrantClient

EMBED_MODEL = "nomic-embed-text:v1.5"
QUERY_PREFIX = "search_query: "
BATCH_SIZE = 32

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
QDRANT_PATH = "qdrant_data"


def collection_name(set_name):
    return f"{set_name}_nomic_title_paragraph"  # must match index.py


def embed_queries(questions):
    """Embed all questions (with the query prefix) in batches. Returns one vector per question."""
    texts = [f"{QUERY_PREFIX}{q['question']}" for q in questions]
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        response = ollama.embed(model=EMBED_MODEL, input=texts[i : i + BATCH_SIZE])
        vectors.extend(response["embeddings"])
    return vectors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    # ---- Block 1: load the questions (only the question text is used here) ----
    questions = json.loads((PROCESSED_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))
    print(f"loaded {len(questions)} questions")

    # ---- Block 2: embed the questions ----
    query_vectors = embed_queries(questions)
    assert len(query_vectors) == len(questions)

    # ---- Block 3: search Qdrant once per question ----
    client = QdrantClient(path=QDRANT_PATH)
    name = collection_name(args.set)

    retrieved = {}
    for q, vec in zip(questions, query_vectors):
        hits = client.query_points(collection_name=name, query=vec, limit=args.k).points
        retrieved[q["id"]] = {
            "ids": [h.id for h in hits],
            "scores": [round(h.score, 4) for h in hits],
        }
    client.close()

    # ---- Block 4: save the results with the settings that produced them ----
    output = {
        "meta": {
            "system": "dense",
            "set": args.set,
            "k": args.k,
            "embed_model": EMBED_MODEL,
            "query_prefix": QUERY_PREFIX,
            "collection": name,
        },
        "results": retrieved,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.set}_dense_retrieval.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"saved {len(retrieved)} results to {out_path}")

    # ---- Block 5: print one example so you can eyeball it ----
    q = questions[0]
    print(f"\nquestion: {q['question']}")
    print(f"gold ids: {q['gold_ids']}")
    print(f"retrieved ids: {retrieved[q['id']]['ids']}")


if __name__ == "__main__":
    main()