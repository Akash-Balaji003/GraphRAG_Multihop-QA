"""Score LLM answers with the official HotpotQA EM and F1, and compare systems.

Usage:
    uv run python eval_answers.py --set dev --answers \
        results/dev_answers_none.jsonl \
        results/dev_answers_dense_k5.jsonl \
        results/dev_answers_graph_S2_l0.1_k5.jsonl \
        results/dev_answers_gold.jsonl

Reads:   data/processed/{set}_questions.json (gold answers, question types) and the answer files
Writes:  results/{set}_answer_metrics.json
Only questions answered by every listed system are scored, so all systems see the same questions.
"""

import argparse
import json
import re
import string
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

DATA_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
N_BOOT = 1000
SEED = 0


# ---- official HotpotQA scoring (same normalization as the official eval script) ----

def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction, truth):
    return float(normalize_answer(prediction) == normalize_answer(truth))


def f1_score(prediction, truth):
    pred, gold = normalize_answer(prediction), normalize_answer(truth)
    special = ["yes", "no", "noanswer"]
    if pred in special and pred != gold:
        return 0.0
    if gold in special and pred != gold:
        return 0.0
    pred_tokens, gold_tokens = pred.split(), gold.split()
    same = sum((Counter(pred_tokens) & Counter(gold_tokens)).values())
    if same == 0:
        return 0.0
    precision, recall = same / len(pred_tokens), same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


# ---- loading ----

def load_answers(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r["answer"] for r in rows}


def label_of(path, set_name):
    return Path(path).stem.replace(f"{set_name}_answers_", "")


# ---- statistics ----

def bootstrap_ci(values, rng):
    values = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_ci(diffs, rng):
    return bootstrap_ci(diffs, rng)  # bootstrapping the per-question differences keeps the pairing


def sign_test_p(only_a, only_b):
    """Exact two-sided sign test on the questions where exactly one system is right."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


# ---- main ----

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["dev", "final"])
    parser.add_argument("--answers", nargs="+", required=True, help="answer .jsonl files, one per system")
    args = parser.parse_args()

    questions = {q["id"]: q for q in json.loads((DATA_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))}
    systems = {label_of(p, args.set): load_answers(p) for p in args.answers}

    ids = sorted(set.intersection(*[set(a) for a in systems.values()]) & set(questions))
    types = np.array([questions[i]["type"] for i in ids])
    print(f"scoring {len(ids)} questions answered by all {len(systems)} systems "
          f"({(types == 'bridge').sum()} bridge, {(types == 'comparison').sum()} comparison)\n")

    rng = np.random.default_rng(SEED)
    em, f1 = {}, {}
    for name, answers in systems.items():
        em[name] = np.array([exact_match(answers[i], questions[i]["answer"]) for i in ids])
        f1[name] = np.array([f1_score(answers[i], questions[i]["answer"]) for i in ids])

    # per-system table
    summary = {}
    print(f"{'system':<24}{'EM (95% CI)':<24}{'F1 (95% CI)':<24}{'EM bridge':<11}{'EM comp.':<11}{'F1 bridge':<11}{'F1 comp.':<11}")
    for name in systems:
        em_lo, em_hi = bootstrap_ci(em[name], rng)
        f1_lo, f1_hi = bootstrap_ci(f1[name], rng)
        b, c = types == "bridge", types == "comparison"
        summary[name] = {
            "n": len(ids),
            "em": {"mean": float(em[name].mean()), "ci_low": em_lo, "ci_high": em_hi},
            "f1": {"mean": float(f1[name].mean()), "ci_low": f1_lo, "ci_high": f1_hi},
            "em_bridge": float(em[name][b].mean()), "em_comparison": float(em[name][c].mean()),
            "f1_bridge": float(f1[name][b].mean()), "f1_comparison": float(f1[name][c].mean()),
        }
        s = summary[name]
        print(f"{name:<24}{s['em']['mean']:.3f} [{em_lo:.3f},{em_hi:.3f}]  "
              f"{s['f1']['mean']:.3f} [{f1_lo:.3f},{f1_hi:.3f}]  "
              f"{s['em_bridge']:<11.3f}{s['em_comparison']:<11.3f}{s['f1_bridge']:<11.3f}{s['f1_comparison']:<11.3f}")

    # paired comparison for every pair of systems
    pairs = {}
    print("\nPaired comparison (exact match): questions where only one system is right")
    print(f"{'A vs B':<52}{'only A':<8}{'only B':<8}{'both':<7}{'neither':<9}{'sign-test p':<13}{'F1 diff A-B (95% CI)'}")
    for a, b in combinations(systems, 2):
        only_a = int(((em[a] == 1) & (em[b] == 0)).sum())
        only_b = int(((em[a] == 0) & (em[b] == 1)).sum())
        both = int(((em[a] == 1) & (em[b] == 1)).sum())
        neither = int(((em[a] == 0) & (em[b] == 0)).sum())
        p = sign_test_p(only_a, only_b)
        diff = f1[a] - f1[b]
        lo, hi = paired_bootstrap_ci(diff, rng)
        pairs[f"{a} vs {b}"] = {"only_a": only_a, "only_b": only_b, "both": both, "neither": neither,
                                "sign_test_p": p, "f1_diff": float(diff.mean()), "f1_diff_ci": [lo, hi]}
        print(f"{a + ' vs ' + b:<52}{only_a:<8}{only_b:<8}{both:<7}{neither:<9}{p:<13.4f}{diff.mean():+.3f} [{lo:+.3f},{hi:+.3f}]")

    out = RESULTS_DIR / f"{args.set}_answer_metrics.json"
    out.write_text(json.dumps({"systems": summary, "pairs": pairs}, indent=2), encoding="utf-8")
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()