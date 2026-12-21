"""Load cached vectors + corpus into a local Qdrant collection.

Usage:
    uv run python index.py --set dev

Reads:   data/processed/{set}_corpus.json
         cache/{set}_embed_vectors.npy
         cache/{set}_embed_meta.json
Writes:  qdrant_data/   (local Qdrant storage, git-ignored)
"""

import argparse
import json
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")
QDRANT_PATH = "qdrant_data"
BATCH_SIZE = 256


def collection_name(set_name):
    return f"{set_name}_nomic_title_paragraph"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    args = parser.parse_args()

    # ---- Block 1: load the inputs ----
    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))
    vectors = np.load(CACHE_DIR / f"{args.set}_embed_vectors.npy")
    meta = json.loads((CACHE_DIR / f"{args.set}_embed_meta.json").read_text(encoding="utf-8"))

    assert len(corpus) == len(vectors) == meta["n_paragraphs"], "corpus and vectors do not match"
    dim = meta["dimension"]
    print(f"loaded {len(corpus)} paragraphs, vector size {dim}")

    # ---- Block 2: open Qdrant (local mode, stored in a folder) ----
    client = QdrantClient(path=QDRANT_PATH)
    name = collection_name(args.set)

    # ---- Block 3: create a fresh collection ----
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    # ---- Block 4: build points (id, vector, payload) and upload in batches ----
    points = [
        PointStruct(
            id=record["paragraph_id"],
            vector=vectors[record["paragraph_id"]].tolist(),
            payload={"title": record["title"], "paragraph": record["paragraph"]},
        )
        for record in corpus
    ]
    for i in range(0, len(points), BATCH_SIZE):
        client.upsert(collection_name=name, points=points[i : i + BATCH_SIZE])
    print(f"uploaded {len(points)} points to collection '{name}'")

    # ---- Block 5: sanity checks ----
    count = client.count(collection_name=name).count
    assert count == len(corpus), f"expected {len(corpus)} points, found {count}"

    hits = client.query_points(
        collection_name=name,
        query=vectors[0].tolist(),
        limit=3,
    ).points
    print("search with the vector of paragraph 0 (it should come back first):")
    for h in hits:
        print(f"  id={h.id}  score={h.score:.4f}  title={h.payload['title']}")
    assert hits[0].id == 0, "paragraph 0 should be its own nearest neighbour"

    client.close()


if __name__ == "__main__":
    main()