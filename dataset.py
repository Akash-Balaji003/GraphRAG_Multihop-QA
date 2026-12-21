"""Build the question set and the pooled paragraph corpus from HotpotQA (distractor, validation).

Usage:
    uv run python dataset.py --set dev      # 100 questions for development
    uv run python dataset.py --set final    # 500 different questions for the final evaluation

Outputs (in data/processed/):
    {set}_questions.json   one record per question
    {set}_corpus.json      one record per unique paragraph (the "chunks")
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

SEED = 42
DEV_SIZE = 100
FINAL_SIZE = 500
OUT_DIR = Path("data/processed")


def load_raw():
    """Load the HotpotQA distractor validation split (cached by Hugging Face after the first run)."""
    from datasets import load_dataset

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    return ds["validation"]


def split_indices(n_total, dev_size, final_size, seed):
    """Shuffle all indices once, then take dev first and final next, so the sets never overlap."""
    idx = list(range(n_total))
    random.Random(seed).shuffle(idx)
    return {
        "dev": idx[:dev_size],
        "final": idx[dev_size : dev_size + final_size],
    }


def join_sentences(sentences):
    """Join a paragraph's sentence list into one clean string."""
    return " ".join(s.strip() for s in sentences if s.strip())


def normalize(ex):
    """Turn one raw HotpotQA row into our own simple structure."""
    ctx = ex["context"]
    paragraphs = [
        {"title": t, "sentences": list(s), "paragraph": join_sentences(s)}
        for t, s in zip(ctx["title"], ctx["sentences"])
    ]
    sf = ex["supporting_facts"]
    gold_sentences = [
        {"title": t, "sent_id": i} for t, i in zip(sf["title"], sf["sent_id"])
    ]
    gold_titles = list(dict.fromkeys(sf["title"]))  # unique, keeps order

    return {
        "id": ex["id"],
        "question": ex["question"],
        "answer": ex["answer"],
        "type": ex["type"],
        "level": ex["level"],
        "gold_titles": gold_titles,
        "gold_sentences": gold_sentences,
        "paragraphs": paragraphs,  # this question's own 10 paragraphs (used to build the pool)
    }


def build_corpus(questions):
    """Pool all paragraphs from all questions into one deduplicated corpus.

    Title is the key. If the same title appears with different text, the first
    version is kept and the conflict is counted.
    Returns (corpus, title_to_id, n_duplicates, n_conflicts).
    """
    corpus = []
    title_to_id = {}
    n_duplicates = 0
    n_conflicts = 0

    for q in questions:
        for p in q["paragraphs"]:
            title = p["title"]
            if title not in title_to_id:
                pid = len(corpus)
                title_to_id[title] = pid
                corpus.append(
                    {
                        "paragraph_id": pid,
                        "title": title,
                        "paragraph": p["paragraph"],
                        "sentences": p["sentences"],
                    }
                )
            else:
                n_duplicates += 1
                if corpus[title_to_id[title]]["paragraph"] != p["paragraph"]:
                    n_conflicts += 1

    return corpus, title_to_id, n_duplicates, n_conflicts


def finalize_questions(questions, title_to_id):
    """Replace the bulky per-question paragraphs with ids, and add gold paragraph ids."""
    out = []
    for q in questions:
        missing = [t for t in q["gold_titles"] if t not in title_to_id]
        assert not missing, f"gold titles missing from corpus for {q['id']}: {missing}"
        q = dict(q)
        q["context_ids"] = [title_to_id[p["title"]] for p in q.pop("paragraphs")]
        q["gold_ids"] = [title_to_id[t] for t in q["gold_titles"]]
        out.append(q)
    return out


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def word_stats(corpus):
    lengths = sorted(len(c["paragraph"].split()) for c in corpus)
    return lengths[0], lengths[len(lengths) // 2], lengths[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    args = parser.parse_args()

    raw = load_raw()
    splits = split_indices(len(raw), DEV_SIZE, FINAL_SIZE, SEED)
    chosen = splits[args.set]

    questions = [normalize(raw[i]) for i in chosen]
    corpus, title_to_id, n_dup, n_conf = build_corpus(questions)
    questions = finalize_questions(questions, title_to_id)

    save_json(questions, OUT_DIR / f"{args.set}_questions.json")
    save_json(corpus, OUT_DIR / f"{args.set}_corpus.json")

    mn, med, mx = word_stats(corpus)
    print(f"set:              {args.set} (seed {SEED})")
    print(f"questions:        {len(questions)}")
    print(f"paragraph slots:  {len(questions) * 10}")
    print(f"corpus size:      {len(corpus)} unique paragraphs")
    print(f"duplicates:       {n_dup} (same title seen again)")
    print(f"conflicts:        {n_conf} (same title, different text)")
    print(f"types:            {dict(Counter(q['type'] for q in questions))}")
    print(f"levels:           {dict(Counter(q['level'] for q in questions))}")
    print(f"paragraph words:  min {mn} / median {med} / max {mx}")
    print("example question:")
    q = questions[0]
    print(f"  {q['question']} -> {q['answer']}  (gold: {q['gold_titles']})")


if __name__ == "__main__":
    main()