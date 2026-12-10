#!/usr/bin/env python3
# Generated with Claude (Opus 5.5), Dec 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Per-query analysis of the Part 3 runs on the Study queries (numbers and examples for the paper's analysis).

    python paper/analysis_part3.py [--queries-dir data] [--corpus neural_cache/corpus.pkl]

Prints, per level: rank-1 fixes and breaks of Model2 vs dense; recall@100 of the candidate pools (dense top 100
vs the fused BM25+dense+Model1 pool used by Model3); queries no model solves; and example queries with the
query text, the LLM expansion and the rank-1 documents' titles.
"""

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from llm.common import read_run  # noqa: E402
from llm.fusion import rrf  # noqa: E402

RUNS = {"bm25": "NJMB_{l}_bm25_study", "dense": "Poulin_{l}_dense_study", "M1": "Poulin_{l}_Model1_study",
        "M2": "Poulin_{l}_Model2_study", "M3": "Poulin_{l}_Model3_study"}


def qrels(path):
    out = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        p = line.split()
        if len(p) == 4 and int(p[3]) > 0:
            out[p[0]][p[2]] = int(p[3])
    return out


def first_rel(ranking, rel):
    return next((i for i, (d, _) in enumerate(ranking, 1) if d in rel), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries-dir", default=str(ROOT / "data"))
    ap.add_argument("--corpus", default=str(ROOT / "neural_cache/corpus.pkl"))
    ap.add_argument("--examples", type=int, default=4)
    args = ap.parse_args()
    qd = Path(args.queries_dir)
    queries = {str(q["query_id"]): q for q in json.loads((qd / "Study.json").read_text(encoding="utf-8"))}
    exp = {}
    cache = ROOT / "llm_cache/expansions.jsonl"
    if cache.exists():
        for line in open(cache, encoding="utf-8"):
            r = json.loads(line)
            exp[r["query"]] = r["text"]
    titles = {}
    if Path(args.corpus).exists():
        print("loading corpus titles ...", file=sys.stderr, flush=True)
        with open(args.corpus, "rb") as f:
            titles = pickle.load(f)["titles"]
    title = lambda doc: titles.get(doc.rsplit("_", 1)[0] if "_" in doc else doc, "?")  # noqa: E731

    for level in ("paper", "paragraph"):
        rel = qrels(qd / f"Study_{level}_qrel.tsv")
        runs = {k: read_run(ROOT / "Retrieval Results" / f"{v.format(l=level)}.tsv") for k, v in RUNS.items()}
        qids = sorted(queries)
        print(f"\n===== {level} level ({len(qids)} queries) =====")
        # rank-1 changes, Model2 vs dense
        fix = [q for q in qids if runs["dense"][q][0][0] not in rel[q] and runs["M2"][q][0][0] in rel[q]]
        brk = [q for q in qids if runs["dense"][q][0][0] in rel[q] and runs["M2"][q][0][0] not in rel[q]]
        print(f"rank-1 relevant: " + ", ".join(f"{k} {sum(r[q][0][0] in rel[q] for q in qids)}" for k, r in runs.items()))
        print(f"M2 vs dense at rank 1: fixes {len(fix)}, breaks {len(brk)}; "
              f"by difficulty fixes {dict(Counter(queries[q]['label'] for q in fix))}, breaks {dict(Counter(queries[q]['label'] for q in brk))}")
        # candidate-pool recall: any relevant doc in the top 100
        fused = rrf([runs["bm25"], runs["dense"], runs["M1"]], 60, 100)
        for name, r in (("bm25", runs["bm25"]), ("dense", runs["dense"]), ("M1", runs["M1"]), ("fused pool (M3 input)", fused)):
            hit = sum(first_rel(r[q], rel[q]) is not None for q in qids)
            print(f"  queries with a relevant doc in top 100 - {name}: {hit}")
        none = [q for q in qids if all(first_rel(r[q], rel[q]) is None for r in runs.values())]
        print(f"no model finds any relevant doc in top 100: {len(none)} {dict(Counter(queries[q]['label'] for q in none))}")
        # M1 vs dense
        m1_worse = sorted(qids, key=lambda q: (first_rel(runs["M1"][q], rel[q]) or 999) - (first_rel(runs["dense"][q], rel[q]) or 999))[::-1]
        # examples
        for tag, lst in (("M2 FIXES dense rank 1", fix), ("M2 BREAKS dense rank 1", brk), ("M1 much worse than dense", m1_worse)):
            print(f"\n-- {tag} --")
            for q in lst[:args.examples]:
                qq = queries[q]
                print(f"[{q} {qq['label']}] {qq['query']}")
                for k in ("dense", "M1", "M2", "M3"):
                    d = runs[k][q][0][0]
                    print(f"   {k:5s} rank1 {d} rel={rel[q].get(d, 0)} first_rel_rank={first_rel(runs[k][q], rel[q])} | {title(d)[:90]}")
                if tag.startswith("M1"):
                    print(f"   expansion: {exp.get(qq['query'], '')[:300]}")


if __name__ == "__main__":
    main()
