"""Score a retrieval results file against the gold paragraph ids.

Usage:
    uv run python eval_retrieval.py --results results/dev_dense_retrieval.json --set dev --ks 2 5 10

Reads:   the results file written by a retriever (retrieve.py, BM25, graph, ...)
         data/processed/{set}_questions.json   (gold_ids, type)
Writes:  results/{set}_{system}_retrieval_metrics.json
"""

import argparse
import json
import random
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")


# ---------------------------------------------------------------------------
# One function per metric. Each takes ONE question's retrieved ids and gold ids
# and returns a number between 0 and 1.
# ---------------------------------------------------------------------------

def recall_at_k(retrieved, gold, k):
    """Fraction of the gold paragraphs that appear in the top k."""
    top = set(retrieved[:k])
    return len(top & set(gold)) / len(set(gold))


def all_gold_at_k(retrieved, gold, k):
    """1 if EVERY gold paragraph is in the top k, else 0 (the multi-hop metric)."""
    return float(set(gold) <= set(retrieved[:k]))


def hit_at_k(retrieved, gold, k):
    """1 if AT LEAST ONE gold paragraph is in the top k, else 0."""
    return float(len(set(retrieved[:k]) & set(gold)) > 0)


def precision_at_k(retrieved, gold, k):
    """Fraction of the top k that are gold paragraphs."""
    top = retrieved[:k]
    return len(set(top) & set(gold)) / k


def reciprocal_rank(retrieved, gold):
    """1 / rank of the first gold paragraph (0 if none was retrieved). Averaged, this is MRR."""
    gold = set(gold)
    for rank, pid in enumerate(retrieved, start=1):
        if pid in gold:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def mean(values):
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values, n_resamples=1000, seed=0, alpha=0.05):
    """95% confidence interval for the mean, by resampling the questions with replacement."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(mean([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_resamples))
    return means[int(alpha / 2 * n_resamples)], means[int((1 - alpha / 2) * n_resamples) - 1]


def score_all(questions, results, ks):
    """Compute every metric for every question. Returns {metric_name: [value per question]}
    plus a parallel list of question types."""
    scores = {}
    types = []
    for q in questions:
        retrieved = results[q["id"]]["ids"]
        gold = q["gold_ids"]
        types.append(q["type"])

        for k in ks:
            for name, fn in [
                ("recall", recall_at_k),
                ("all_gold", all_gold_at_k),
                ("hit", hit_at_k),
                ("precision", precision_at_k),
            ]:
                scores.setdefault(f"{name}@{k}", []).append(fn(retrieved, gold, k))
        scores.setdefault("mrr", []).append(reciprocal_rank(retrieved, gold))
    return scores, types


def summarize(scores, types):
    """Mean (with bootstrap CI) overall and per question type."""
    summary = {}
    for name, values in scores.items():
        lo, hi = bootstrap_ci(values)
        entry = {"all": {"mean": mean(values), "ci_low": lo, "ci_high": hi, "n": len(values)}}
        for t in sorted(set(types)):
            sub = [v for v, ty in zip(values, types) if ty == t]
            entry[t] = {"mean": mean(sub), "n": len(sub)}
        summary[name] = entry
    return summary


def print_table(summary, ks):
    groups = [g for g in next(iter(summary.values())).keys() if g != "all"]
    header = f"{'metric':<14}{'overall (95% CI)':<28}" + "".join(f"{g:<14}" for g in groups)
    print(header)
    print("-" * len(header))

    names = [f"{m}@{k}" for k in ks for m in ("recall", "all_gold", "hit", "precision")] + ["mrr"]
    for name in names:
        e = summary[name]
        overall = f"{e['all']['mean']:.3f} [{e['all']['ci_low']:.3f}, {e['all']['ci_high']:.3f}]"
        row = f"{name:<14}{overall:<28}" + "".join(f"{e[g]['mean']:<14.3f}" for g in groups)
        print(row)
    print("\nn per group:", {g: summary['mrr'][g]['n'] for g in groups}, "| overall:", summary['mrr']['all']['n'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="path to a retrieval results file")
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    parser.add_argument("--ks", type=int, nargs="+", default=[2, 5, 10])
    args = parser.parse_args()

    # ---- Block 1: load questions (gold) and the system's results ----
    questions = json.loads((PROCESSED_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))
    loaded = json.loads(Path(args.results).read_text(encoding="utf-8"))
    results, meta = loaded["results"], loaded["meta"]

    missing = [q["id"] for q in questions if q["id"] not in results]
    assert not missing, f"{len(missing)} questions have no retrieval results"
    assert max(args.ks) <= meta["k"], f"results only contain top {meta['k']}, cannot score k={max(args.ks)}"

    # ---- Block 2: score every question with every metric ----
    scores, types = score_all(questions, results, args.ks)

    # ---- Block 3: aggregate (mean, bootstrap CI, per question type) ----
    summary = summarize(scores, types)

    # ---- Block 4: print and save ----
    print(f"system: {meta['system']}   set: {args.set}   questions: {len(questions)}\n")
    print_table(summary, args.ks)

    out_path = RESULTS_DIR / f"{args.set}_{meta['system']}_retrieval_metrics.json"
    out_path.write_text(json.dumps({"meta": meta, "ks": args.ks, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\nsaved to {out_path}")


if __name__ == "__main__":
    main()