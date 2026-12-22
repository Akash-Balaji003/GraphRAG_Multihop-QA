"""Extract entities and triples from every paragraph of a corpus (resumable).

Usage:
    uv run python extract.py --set dev

Reads:   data/processed/{set}_corpus.json
Writes:  cache/{set}_triples.jsonl   (one line per paragraph, appended as it goes)

If you stop the script (Ctrl+C) or it crashes, run it again: finished paragraphs are skipped.
"""

import argparse
import html
import json
import time
from pathlib import Path

import ollama
from pydantic import BaseModel

CHAT_MODEL = "qwen3.5:9b"
NUM_CTX = 8192
MAX_ATTEMPTS = 3

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")

# One client for the whole run. The timeout stops a stuck request from blocking forever.
client = ollama.Client(timeout=90)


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


SYSTEM_PROMPT = """You extract a knowledge graph from a Wikipedia article introduction.

Entities:
- List the named entities in the text: people, places, organizations, works (films, books, albums, TV shows), events, and other proper nouns. Always include the article's own subject.
- Do NOT list professions or occupations (such as actor or singer), dates, years, numbers, nationalities, generic descriptions (such as "English brewery"), or fictional characters (unless the article is about that character).
- Copy names exactly as they are written in the text.

Triples:
- Write each relation as (subject, relation, object). Both subject and object must be in your entity list.
- Prefer these relation names when one fits: born_in, died_in, located_in, member_of, part_of, directed, produced, written_by, starred_in, performed_by, founded_by, owned_by, works_for, plays_for, child_of, spouse_of, sibling_of, niece_of, uncle_of, relative_of, won, participated_in, successor_of. Use another short snake_case name only if none of these fit.
- born_in and died_in are for places only, never for dates.
- If no relation fits or you are not sure, skip the triple. A missing triple is better than a wrong one.
- Only state facts that the text says. Do not add outside knowledge.
"""


def prepare(text):
    """Decode HTML entities and replace double quotes, which confuse JSON generation."""
    return html.unescape(text).replace('"', "'")


def build_prompt(record):
    return f"Article title: {prepare(record['title'])}\n\nText:\n{prepare(record['paragraph'])}"


def call_model(record):
    """One model call. Raises if the reply is not valid for the schema."""
    response = client.chat(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(record)},
        ],
        format=Extraction.model_json_schema(),
        options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 2000},
        think=False,
    )
    return Extraction.model_validate_json(response["message"]["content"])


def clean(result):
    """Tidy the model output and drop triples that use an entity not in the entity list.
    Returns (entities, triples, n_dropped)."""
    seen = set()
    entities = []
    for e in result.entities:
        name = e.name.strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            entities.append({"name": name, "type": e.type.strip().lower()})

    triples = []
    dropped = 0
    for t in result.triples:
        s, r, o = t.subject.strip(), t.relation.strip().lower(), t.object.strip()
        if s.lower() in seen and o.lower() in seen and s.lower() != o.lower() and r:
            triples.append({"subject": s, "relation": r, "object": o})
        else:
            dropped += 1
    return entities, triples, dropped


def extract_one(record):
    """Try up to MAX_ATTEMPTS times. Returns the record to save."""
    start = time.time()
    last_error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            result = call_model(record)
            entities, triples, dropped = clean(result)
            return {
                "paragraph_id": record["paragraph_id"],
                "title": record["title"],
                "entities": entities,
                "triples": triples,
                "dropped_triples": dropped,
                "attempts": attempt,
                "seconds": round(time.time() - start, 1),
            }
        except Exception as e:  # invalid JSON, schema mismatch, connection hiccup
            last_error = str(e)[:300]
    return {
        "paragraph_id": record["paragraph_id"],
        "title": record["title"],
        "entities": [],
        "triples": [],
        "dropped_triples": 0,
        "attempts": MAX_ATTEMPTS,
        "seconds": round(time.time() - start, 1),
        "error": last_error,
    }


def load_done_ids(path):
    done = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["paragraph_id"])
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    args = parser.parse_args()

    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))
    CACHE_DIR.mkdir(exist_ok=True)
    out_path = CACHE_DIR / f"{args.set}_triples.jsonl"

    done = load_done_ids(out_path)
    todo = [r for r in corpus if r["paragraph_id"] not in done]
    print(f"{len(corpus)} paragraphs, {len(done)} already done, {len(todo)} to do")

    start = time.time()
    n_errors = 0
    for i, record in enumerate(todo, start=1):
        row = extract_one(record)
        n_errors += "error" in row
        with out_path.open("a", encoding="utf-8") as f:  # append right away, so a crash loses nothing
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        elapsed = time.time() - start
        eta_min = elapsed / i * (len(todo) - i) / 60
        print(
            f"[{i}/{len(todo)}] id={row['paragraph_id']} {row['title'][:40]!r}: "
            f"{len(row['entities'])} entities, {len(row['triples'])} triples, "
            f"{row['dropped_triples']} dropped, {row['seconds']}s  (eta {eta_min:.0f} min)"
        )

    print(f"\nfinished. errors (empty results): {n_errors}. saved to {out_path}")


if __name__ == "__main__":
    main()