"""Generate answers with a local LLM, with or without retrieved passages.

Usage:
    uv run python generate.py --set dev --system none
    uv run python generate.py --set dev --system gold
    uv run python generate.py --set dev --system results/dev_dense_retrieval.json --k 5
    uv run python generate.py --set dev --system results/dev_graph_S2_l0.1_retrieval.json --k 5

--system:
    none   -> the LLM sees only the question
    gold   -> the LLM sees the 2 correct passages (upper bound, not a real system)
    PATH   -> a retrieval results file; the LLM sees its top-k passages

Reads:   data/processed/{set}_questions.json, data/processed/{set}_corpus.json
Writes:  results/{set}_answers_{label}.jsonl  (one line per question, resumable)
"""

import argparse
import json
import time
from pathlib import Path

import ollama

CHAT_MODEL = "qwen3.5:9b"
NUM_CTX = 4096
MAX_ATTEMPTS = 3
DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

# Same instruction for every system, so the only difference is the passages
INSTRUCTION = (
    "Reply with only the final answer: a short phrase of a few words, "
    "or 'yes' or 'no' if the question is a yes/no question. "
    "Do not explain and do not write a full sentence. "
    "If you are unsure, give your best guess."
)

client = ollama.Client(timeout=60)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def passage_ids_for(system, question, retrieval, k):
    """Which passages does the LLM get for this question?"""
    if system == "none":
        return []
    if system == "gold":
        return question["gold_ids"]
    return retrieval["results"][question["id"]]["ids"][:k]


def build_messages(question_text, passages):
    if passages:
        blocks = [f"[{i}] {p['title']}: {p['paragraph']}" for i, p in enumerate(passages, start=1)]
        user = "Passages:\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question_text}\nAnswer:"
        system_prompt = "Answer the question using the passages. " + INSTRUCTION
    else:
        user = f"Question: {question_text}\nAnswer:"
        system_prompt = "Answer the question from your own knowledge. " + INSTRUCTION
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user},
    ]


def ask(messages):
    """One LLM call, retried a few times. Returns (answer, attempts, error)."""
    error = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = client.chat(
                model=CHAT_MODEL,
                messages=messages,
                think=False,
                options={"temperature": 0, "num_ctx": NUM_CTX, "num_predict": 64},
            )
            return resp["message"]["content"].strip(), attempt, None
        except Exception as e:  # timeout, connection problem, ...
            error = str(e)
    return "", MAX_ATTEMPTS, error


def finished_ids(path):
    if not path.exists():
        return set()
    return {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["dev", "final"])
    parser.add_argument("--system", required=True, help="none | gold | path to a retrieval results json")
    parser.add_argument("--k", type=int, default=5, help="passages given to the LLM (retrieval systems only)")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions (quick test)")
    args = parser.parse_args()

    questions = load_json(DATA_DIR / f"{args.set}_questions.json")
    corpus = {p["paragraph_id"]: p for p in load_json(DATA_DIR / f"{args.set}_corpus.json")}
    if args.limit:
        questions = questions[: args.limit]

    retrieval = None
    if args.system in ("none", "gold"):
        label = args.system
    else:
        retrieval = load_json(args.system)
        assert retrieval["meta"]["set"] == args.set, "retrieval file is for a different set"
        label = f"{retrieval['meta']['system']}_k{args.k}"

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = RESULTS_DIR / f"{args.set}_answers_{label}.jsonl"
    done = finished_ids(out_path)
    todo = [q for q in questions if q["id"] not in done]
    print(f"system={label}  model={CHAT_MODEL}  {len(done)} already done, {len(todo)} to go -> {out_path}")

    start = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for n, q in enumerate(todo, start=1):
            ids = passage_ids_for(args.system, q, retrieval, args.k)
            passages = [corpus[i] for i in ids]
            t0 = time.time()
            answer, attempts, error = ask(build_messages(q["question"], passages))
            row = {
                "id": q["id"],
                "question": q["question"],
                "answer": answer,
                "passage_ids": ids,
                "attempts": attempts,
                "seconds": round(time.time() - t0, 2),
            }
            if error:
                row["error"] = error
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()  # so a Ctrl+C never loses finished questions

            if n % 10 == 0 or n == len(todo):
                per_q = (time.time() - start) / n
                print(f"{n}/{len(todo)}  {per_q:.1f}s per question  about {per_q * (len(todo) - n) / 60:.0f} min left")

    print("done")


if __name__ == "__main__":
    main()