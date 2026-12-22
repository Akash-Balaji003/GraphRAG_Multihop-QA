"""Try triple extraction on a few paragraphs and print the results for manual inspection.

Usage:
    uv run python extract_entities_test.py --set dev --n 10

Reads:   data/processed/{set}_corpus.json
Writes:  cache/extract_test.json   (raw results, to look at later)
"""

import argparse
import json
import random
import time
from pathlib import Path

import ollama
from pydantic import BaseModel

CHAT_MODEL = "qwen3.5:9b"
NUM_CTX = 8192

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")


# ---- The output format the model must follow (Ollama enforces this JSON schema) ----
class Entity(BaseModel):
    name: str
    type: str


class Triple(BaseModel):
    subject: str
    relation: str
    object: str


class Extraction(BaseModel):
    entities: list[Entity]
    triples: list[Triple]

"""
promtp_v1:

You extract a knowledge graph from a Wikipedia article introduction.

Rules:
- List the named entities mentioned in the text (people, places, organizations, works such as films or books, events, nationalities, and other proper nouns). Include the article's own subject.
- Copy entity names exactly as they are written in the text. Do not invent names.
- Then list the relations between entities as triples (subject, relation, object).
- Every triple's subject and object must be in your entity list.
- Use short relation names in snake_case, like born_in, directed, member_of, located_in, has_nationality.
- Only state facts that the text says. Do not add outside knowledge.
"""



SYSTEM_PROMPT = """You extract a knowledge graph from a Wikipedia article introduction.

Entities:
- List the named entities in the text: people, places, organizations, works (films, books, albums, TV shows), events, and other proper nouns. Always include the article's own subject.
- Do NOT list professions or occupations (such as actor or singer), dates, years, numbers, or fictional characters (unless the article is about that character).
- Copy names as they are written in the text. One exception: write a nationality adjective as its country name (Argentine becomes Argentina).

Triples:
- Write each relation as (subject, relation, object). Both subject and object must be in your entity list.
- Prefer these relation names when one fits: has_nationality, born_in, died_in, located_in, member_of, part_of, directed, produced, written_by, starred_in, performed_by, founded_by, works_for, plays_for, child_of, spouse_of, sibling_of, won, participated_in, successor_of. Use another short snake_case name only if none of these fit.
- born_in and died_in are for places only, never for dates.
- Only state facts that the text says. Do not add outside knowledge.
"""


def build_prompt(record):
    return f"Article title: {record['title']}\n\nText:\n{record['paragraph']}"


def extract(record):
    """Call the model for one paragraph. Returns (Extraction, seconds)."""
    start = time.time()
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(record)},
        ],
        format=Extraction.model_json_schema(),  # force valid JSON in this shape
        options={"temperature": 0, "num_ctx": NUM_CTX},
        think=False,  # no reasoning text (needs a recent `ollama` python package)
    )
    result = Extraction.model_validate_json(response["message"]["content"])
    return result, time.time() - start


def checks(record, result):
    """Two quick automatic checks. They do not replace reading the output."""
    text = (record["title"] + " " + record["paragraph"]).lower()
    names = {e.name.lower() for e in result.entities}

    in_text = [e.name for e in result.entities if e.name.lower() in text]
    grounded = len(in_text) / len(result.entities) if result.entities else 0.0

    dangling = [
        t for t in result.triples
        if t.subject.lower() not in names or t.object.lower() not in names
    ]
    return grounded, len(dangling)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))
    sample = random.Random(0).sample(corpus, args.n)

    saved = []
    total_time = 0.0
    for record in sample:
        result, seconds = extract(record)
        total_time += seconds
        grounded, dangling = checks(record, result)

        print("=" * 80)
        print(f"[{record['paragraph_id']}] {record['title']}   ({seconds:.1f}s)")
        print(record["paragraph"][:400])
        print("\nENTITIES:")
        for e in result.entities:
            print(f"  - {e.name}  ({e.type})")
        print("TRIPLES:")
        for t in result.triples:
            print(f"  - ({t.subject}) --{t.relation}--> ({t.object})")
        print(f"\ncheck: {grounded:.0%} of entity names appear in the text; {dangling} triples use an entity not in the list")

        saved.append({"paragraph_id": record["paragraph_id"], "seconds": seconds, **result.model_dump()})

    CACHE_DIR.mkdir(exist_ok=True)
    (CACHE_DIR / "extract_test.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")
    print("=" * 80)
    print(f"{args.n} paragraphs, {total_time:.1f}s total, {total_time / args.n:.1f}s per paragraph")
    print(f"estimate for the full corpus ({len(corpus)} paragraphs): {total_time / args.n * len(corpus) / 60:.0f} minutes")


if __name__ == "__main__":
    main()