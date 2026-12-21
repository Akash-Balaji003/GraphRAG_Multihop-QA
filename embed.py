"""Embed every paragraph of a corpus and save the vectors.

Usage:
    uv run python embed.py --set dev

Reads:   data/processed/{set}_corpus.json
Writes:  cache/{set}_embed_vectors.npy   (row i = vector of paragraph_id i, float32)
         cache/{set}_embed_meta.json     (settings that produced the vectors)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import ollama

EMBED_MODEL = "nomic-embed-text:v1.5"
DOC_PREFIX = "search_document: "
BATCH_SIZE = 32

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")


def build_text(record):
    """The exact string that gets embedded for one paragraph."""
    return f"{DOC_PREFIX}{record['title']}. {record['paragraph']}"


def embed_batch(texts):
    """Embed a list of strings with Ollama, returns a list of vectors."""
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    return response["embeddings"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    args = parser.parse_args()

    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))

    # The row number must equal paragraph_id, so check the corpus is in id order.
    assert [r["paragraph_id"] for r in corpus] == list(range(len(corpus))), "corpus ids must be 0..N-1 in order"

    texts = [build_text(r) for r in corpus]

    vectors = []
    start = time.time()
    for i in range(0, len(texts), BATCH_SIZE):
        vectors.extend(embed_batch(texts[i : i + BATCH_SIZE]))
        done = min(i + BATCH_SIZE, len(texts))
        print(f"embedded {done}/{len(texts)}  ({time.time() - start:.1f}s)")

    array = np.asarray(vectors, dtype=np.float32)
    assert array.shape[0] == len(corpus), "one vector per paragraph expected"
    assert not np.isnan(array).any(), "NaN found in vectors"

    CACHE_DIR.mkdir(exist_ok=True)
    np.save(CACHE_DIR / f"{args.set}_embed_vectors.npy", array)

    meta = {
        "set": args.set,
        "model": EMBED_MODEL,
        "text_format": DOC_PREFIX + "{title}. {paragraph}",
        "n_paragraphs": len(corpus),
        "dimension": int(array.shape[1]),
        "dtype": str(array.dtype),
    }
    (CACHE_DIR / f"{args.set}_embed_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved vectors: shape {array.shape}, dtype {array.dtype}")
    print(f"example text embedded:\n{texts[0][:300]}")


if __name__ == "__main__":
    main()