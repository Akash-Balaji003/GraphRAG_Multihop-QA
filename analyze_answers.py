"""Link retrieval and answers: does a better retrieval turn into a right answer?

Usage:
    uv run python analyze_answers.py --set dev \
        --a results/dev_answers_dense_k5.jsonl \
        --b results/dev_answers_graph_S2_l0.1_k5.jsonl

For each system: exact-match rate when ALL gold passages were in the passages the LLM saw,
versus when at least one was missing. Then the questions where retrieval changed between A and B.
"""

import argparse
import json
from pathlib import Path

from eval_answers import exact_match

DATA_DIR = Path("data/processed")


def load_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["dev", "final"])
    parser.add_argument("--a", required=True, help="answers of system A (e.g. dense)")
    parser.add_argument("--b", required=True, help="answers of system B (e.g. graph)")
    args = parser.parse_args()

    questions = {q["id"]: q for q in json.loads((DATA_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))}
    a_rows, b_rows = load_rows(args.a), load_rows(args.b)
    ids = sorted(set(a_rows) & set(b_rows) & set(questions))

    def has_all_gold(row, qid):
        return set(questions[qid]["gold_ids"]) <= set(row["passage_ids"])

    def em(row, qid):
        return exact_match(row["answer"], questions[qid]["answer"])

    print(f"{len(ids)} questions\n")
    print("Exact match depending on whether the LLM saw ALL gold passages")
    print(f"{'system':<10}{'all gold seen':<28}{'a gold passage missing'}")
    for name, rows in (("A", a_rows), ("B", b_rows)):
        seen = [em(rows[i], i) for i in ids if has_all_gold(rows[i], i)]
        missing = [em(rows[i], i) for i in ids if not has_all_gold(rows[i], i)]
        print(f"{name:<10}n={len(seen):<4} EM={mean(seen):<16.3f}n={len(missing):<4} EM={mean(missing):.3f}")

    gained = [i for i in ids if has_all_gold(b_rows[i], i) and not has_all_gold(a_rows[i], i)]
    lost = [i for i in ids if has_all_gold(a_rows[i], i) and not has_all_gold(b_rows[i], i)]
    changed = [i for i in ids if a_rows[i]["passage_ids"] != b_rows[i]["passage_ids"]]
    print(f"\nQuestions where B got a different passage list than A: {len(changed)}")
    for title, group in (("B retrieved all gold, A did not", gained), ("A retrieved all gold, B did not", lost)):
        print(f"\n{title}: {len(group)} questions")
        if group:
            print(f"  EM of A on them: {mean([em(a_rows[i], i) for i in group]):.3f}")
            print(f"  EM of B on them: {mean([em(b_rows[i], i) for i in group]):.3f}")
            for i in group[:5]:
                print(f"  - {questions[i]['question'][:80]}")
                print(f"      gold: {questions[i]['answer']!r}  A: {a_rows[i]['answer']!r}  B: {b_rows[i]['answer']!r}")


if __name__ == "__main__":
    main()