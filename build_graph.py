"""Build a paragraph graph from the extracted triples.

Nodes:  paragraphs (key = paragraph_id, attribute: title)
Edges:  paragraph A -> paragraph B when A's extracted entities/triples refer to B's title.

Usage:
    uv run python build_graph.py --set dev

Reads:   data/processed/{set}_corpus.json
         cache/{set}_triples.jsonl
         data/processed/{set}_questions.json   (ONLY for the printed diagnostic at the end)
Writes:  cache/{set}_graph.pkl
"""

import argparse
import html
import json
import pickle
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

PROCESSED_DIR = Path("data/processed")
CACHE_DIR = Path("cache")


# ---------------------------------------------------------------------------
# Name normalization
# ---------------------------------------------------------------------------

def normalize(name):
    """Decode HTML, strip accents, lowercase, keep only letters/digits, collapse spaces."""
    name = html.unescape(name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    name = re.sub(r"[^\w\s]", " ", name.lower())
    return re.sub(r"\s+", " ", name).strip()


def split_parenthetical(title):
    """'Sinister (film)' -> ('Sinister', True). 'Ed Wood' -> ('Ed Wood', False)."""
    base = re.sub(r"\s*\([^)]*\)\s*$", "", html.unescape(title))
    return base, base != html.unescape(title)


# ---------------------------------------------------------------------------
# Title lookup: entity name -> paragraph_id (or None)
# ---------------------------------------------------------------------------

def build_title_lookups(corpus):
    full = defaultdict(list)      # normalized full title -> paragraph ids
    stripped = defaultdict(list)  # normalized title without "(...)" -> ids (only titles that had one)
    for r in corpus:
        full[normalize(r["title"])].append(r["paragraph_id"])
        base, had_paren = split_parenthetical(r["title"])
        if had_paren:
            stripped[normalize(base)].append(r["paragraph_id"])
    return full, stripped


def resolve(name, full, stripped, stats):
    """Match an entity name to a paragraph. Exact full-title match first, then the
    parenthetical-stripped title if it points to exactly one paragraph. Ambiguous -> None."""
    key = normalize(name)
    if not key:
        return None
    if key in full:
        if len(full[key]) == 1:
            return full[key][0]
        stats["ambiguous"] += 1
        return None
    if key in stripped:
        if len(stripped[key]) == 1:
            return stripped[key][0]
        stats["ambiguous"] += 1
        return None
    return None


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def load_triples(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def build_graph(corpus, extractions):
    full, stripped = build_title_lookups(corpus)
    stats = Counter()

    G = nx.MultiDiGraph()
    for r in corpus:
        G.add_node(r["paragraph_id"], title=r["title"])

    for ex in extractions:
        p = ex["paragraph_id"]
        linked = set()  # target paragraphs already linked from p via a triple

        # 1) edges from triples (they carry a relation label)
        for t in ex["triples"]:
            for role in ("subject", "object"):
                q = resolve(t[role], full, stripped, stats)
                if q is None:
                    continue
                if q == p:
                    stats["self_links_skipped"] += 1
                    continue
                G.add_edge(
                    p, q,
                    relation=t["relation"],
                    entity=t[role],
                    role=role,
                    triple=(t["subject"], t["relation"], t["object"]),
                )
                linked.add(q)
                stats["triple_edges"] += 1

        # 2) edges from entities that have no triple (plain mentions)
        for e in ex["entities"]:
            stats["entities_total"] += 1
            q = resolve(e["name"], full, stripped, stats)
            if q is None:
                continue
            stats["entities_matched"] += 1
            if q != p and q not in linked:
                G.add_edge(p, q, relation="mentions", entity=e["name"], role="entity", triple=None)
                linked.add(q)
                stats["mention_edges"] += 1

    return G, stats


# ---------------------------------------------------------------------------
# Summary and diagnostic
# ---------------------------------------------------------------------------

def print_summary(G, stats):
    undirected = nx.Graph(G)  # collapses parallel edges, ignores direction
    connected = sum(1 for n in undirected if undirected.degree(n) > 0)
    print(f"nodes (paragraphs):           {G.number_of_nodes()}")
    print(f"edges (incl. parallel):       {G.number_of_edges()}  "
          f"({stats['triple_edges']} from triples, {stats['mention_edges']} plain mentions)")
    print(f"distinct linked pairs:        {undirected.number_of_edges()}")
    print(f"paragraphs with >=1 link:     {connected}/{G.number_of_nodes()}")
    if stats["entities_total"]:
        print(f"entities matching a title:    {stats['entities_matched']}/{stats['entities_total']} "
              f"({stats['entities_matched'] / stats['entities_total']:.1%})")
    print(f"ambiguous matches skipped:    {stats['ambiguous']}")
    print(f"self-links skipped:           {stats['self_links_skipped']}")

    print("\nmost linked paragraphs (possible hubs):")
    for n, deg in sorted(undirected.degree, key=lambda x: -x[1])[:10]:
        print(f"  {deg:>3}  [{n}] {G.nodes[n]['title']}")


def gold_connectivity_diagnostic(G, questions):
    """DIAGNOSTIC ONLY (uses gold labels, must never feed into retrieval):
    how often are all gold paragraphs of a question connected to each other by a direct edge?"""
    U = nx.Graph(G)
    counts, totals = Counter(), Counter()
    for q in questions:
        gold = q["gold_ids"]
        totals[q["type"]] += 1
        pairs_ok = all(U.has_edge(a, b) for i, a in enumerate(gold) for b in gold[i + 1:])
        counts[q["type"]] += int(pairs_ok)
    print("\nDIAGNOSTIC: questions whose gold paragraphs are directly linked in the graph")
    for t in sorted(totals):
        print(f"  {t:<11} {counts[t]}/{totals[t]}  ({counts[t] / totals[t]:.0%})")
    all_ok, all_n = sum(counts.values()), sum(totals.values())
    print(f"  {'all':<11} {all_ok}/{all_n}  ({all_ok / all_n:.0%})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["dev", "final"], default="dev")
    args = parser.parse_args()

    corpus = json.loads((PROCESSED_DIR / f"{args.set}_corpus.json").read_text(encoding="utf-8"))
    extractions = load_triples(CACHE_DIR / f"{args.set}_triples.jsonl")
    print(f"{len(corpus)} paragraphs, {len(extractions)} extraction records\n")

    G, stats = build_graph(corpus, extractions)
    print_summary(G, stats)

    out_path = CACHE_DIR / f"{args.set}_graph.pkl"
    with out_path.open("wb") as f:
        pickle.dump(G, f)
    print(f"\nsaved graph to {out_path}")

    questions = json.loads((PROCESSED_DIR / f"{args.set}_questions.json").read_text(encoding="utf-8"))
    gold_connectivity_diagnostic(G, questions)


if __name__ == "__main__":
    main()