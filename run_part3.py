# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Part 3: three retrieval models built on open-source LLMs; result files + evaluation.

    python run_part3.py --queries-dir data --team Poulin --data-dir "data/JSON Files"

Model1  LLM query expansion: an instruct LLM (default Qwen/Qwen3-4B-Instruct-2507) writes a pseudo-passage
        for each query (query2doc, greedy decoding); "query + passage" is searched with the fine-tuned
        Part 2 dense retriever (models/dense/final, indexes/dense).
Model2  LLM re-ranking: the Part 2 dense top 100 (read from TEAM_<level>_dense_<split>.tsv) re-ordered by an
        LLM's yes/no relevance log-odds (default Qwen/Qwen3-Reranker-0.6B).
Model3  LLM-augmented hybrid: RRF(Part 1 BM25, Part 2 dense, Model1) top 100 -> LLM re-ranking -> final
        RRF of the fused rank and the LLM rank (the LLM decides most, the first stage guards against its errors).

Writes into --out (default "Retrieval Results"):  TEAM_{paper,paragraph}_Model{1,2,3}_{study,test}.tsv
(6-column TREC, top 100), stage timings to search_times_part3.json, LLM outputs to llm_cache/, and, when
the Study qrels exist, runs eval_metrics.py on [best Part 1 (BM25), best Part 2 (dense), Model1-3] per level:
every metric (MRR and P@5/P@10 in both variants) and paired t-tests + randomization tests between EVERY
pair of runs, which covers Model-vs-Model and Model-vs-Part1/Part2 (part3_{level}_{summary,sig,per_query}.csv).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from llm.common import LEVELS, SPLITS, doc_texts, free_gpu, load_queries, read_run, remove_from_hf_cache, set_seed, write_run
from llm.fusion import rrf, sort_by


def dense_search(retriever, qids, texts, level, k, batch=50):
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    out = {}
    for start in range(0, len(qids), batch):
        chunk = qids[start:start + batch]
        for q, hits in zip(chunk, retriever.search_batch([texts[q] for q in chunk], level, k)):
            out[q] = [(h["id"], h["score"]) for h in hits]
    return out


def main() -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries-dir", required=True, help="folder with Study.json, Test.json and Study_*_qrel.tsv")
    ap.add_argument("--team", default="Poulin")
    ap.add_argument("--out", default="Retrieval Results")
    ap.add_argument("--models", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    ap.add_argument("--data-dir", help="per-paper JSON folder (only needed if the corpus cache does not exist yet)")
    ap.add_argument("--corpus", default="neural_cache/corpus.pkl")
    ap.add_argument("--dense-checkpoint", default="models/dense/final")
    ap.add_argument("--dense-index", default="indexes/dense")
    ap.add_argument("--part1-team", default="NJMB", help="team name in the Part 1 result file names")
    ap.add_argument("--part1-model", default="bm25", help="best Part 1 model")
    ap.add_argument("--part2-model", default="dense", help="best Part 2 model (its run files are TEAM_<level>_<model>_<split>.tsv)")
    ap.add_argument("--expander", default="Qwen/Qwen3-4B-Instruct-2507", help="instruct LLM for query expansion")
    ap.add_argument("--reranker", default="Qwen/Qwen3-Reranker-0.6B", help="LLM for yes/no re-ranking")
    ap.add_argument("--prompt-style", default="auto", choices=["auto", "qwen3-reranker", "chat"])
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--max-doc-tokens", type=int, default=384)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--rerank-batch-size", type=int, default=16)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--cache-dir", default="llm_cache")
    ap.add_argument("--seed", type=int, default=487)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="first N queries per split (smoke tests; use with a scratch --out)")
    ap.add_argument("--remove-models", action="store_true", help="delete the LLMs from the Hugging Face cache after use")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    qdir, out, cache_dir = Path(args.queries_dir), Path(args.out), Path(args.cache_dir)
    queries = {}
    for split in args.splits:
        qs = load_queries(qdir / SPLITS[split])
        queries[split] = qs[:args.limit] if args.limit else qs
    qtext = {q["query_id"]: q["query"] for qs in queries.values() for q in qs}
    qids = {s: [q["query_id"] for q in qs] for s, qs in queries.items()}
    times_path = Path("search_times_part3.json")
    timings = json.loads(times_path.read_text()) if times_path.exists() else {}
    name = lambda level, n, split: f"{args.team}_{level}_Model{n}_{split}"  # noqa: E731

    # --- first-stage runs from Parts 1 and 2 (the submitted files, so the baselines are exactly those runs)
    base = {"bm25": {}, "dense": {}}
    for split in args.splits:
        for level in args.levels:
            p1 = out / f"{args.part1_team}_{level}_{args.part1_model}_{split}.tsv"
            p2 = out / f"{args.team}_{level}_{args.part2_model}_{split}.tsv"
            if 3 in args.models and not p1.exists():
                sys.exit(f"ERROR: Model3 fuses the Part 1 run {p1}, which is missing. Copy the local 'Retrieval Results/' "
                         "folder (it is git-ignored) to this machine, or regenerate it with `bash run.sh experiments ...`.")
            if p1.exists():
                base["bm25"][(split, level)] = read_run(p1, qids[split], args.k)
            if p2.exists():
                base["dense"][(split, level)] = read_run(p2, qids[split], args.k)

    # --- Model 1: LLM expansion -> dense retrieval (also the third input of Model 3)
    model1 = {}
    need_dense_search = (1 in args.models or 3 in args.models) or any(
        (s, l) not in base["dense"] for s in args.splits for l in args.levels)
    if need_dense_search:
        from llm.expansion import expanded_query, generate_expansions

        if 1 in args.models or 3 in args.models:
            t0 = time.perf_counter()
            exp = generate_expansions(list(qtext.values()), args.expander, cache_dir / "expansions.jsonl",
                                      args.gen_batch_size, args.max_new_tokens, args.seed)
            timings["expansion_total_s"] = round(time.perf_counter() - t0, 1)
            free_gpu()
            if args.remove_models:
                remove_from_hf_cache([args.expander])
        from neural.retrievers import make_retriever

        print(f"Loading dense retriever ({args.dense_checkpoint}, {args.dense_index})", flush=True)
        retriever = make_retriever("dense", args.dense_checkpoint, args.dense_index, tuple(args.levels))
        for split in args.splits:
            for level in args.levels:
                if (split, level) not in base["dense"]:
                    print(f"  {args.part2_model} run for {split}/{level} not found; searching", flush=True)
                    base["dense"][(split, level)] = dense_search(retriever, qids[split], qtext, level, args.k)
                if 1 in args.models or 3 in args.models:
                    expq = {q: expanded_query(qtext[q], exp[qtext[q]]) for q in qids[split]}
                    t0 = time.perf_counter()
                    model1[(split, level)] = dense_search(retriever, qids[split], expq, level, args.k)
                    timings[f"{name(level, 1, split)}_search_s_per_query"] = (time.perf_counter() - t0) / max(len(qids[split]), 1)
                    write_run(out / f"{name(level, 1, split)}.tsv", model1[(split, level)], qids[split],
                              f"{args.team}_{level}_Model1", args.k)
                    print(f"wrote {name(level, 1, split)}.tsv", flush=True)
        del retriever
        free_gpu()

    # --- Models 2 and 3: LLM re-ranking
    if 2 in args.models or 3 in args.models:
        from neural.corpus import get_corpus
        from llm.rerank import llm_scores, release

        print(f"Loading cleaned corpus {args.corpus}", flush=True)
        corpus = get_corpus(args.data_dir, args.corpus)
        holder = {"model": None}
        kw = dict(prompt_style=args.prompt_style, max_doc_tokens=args.max_doc_tokens, batch_size=args.rerank_batch_size)
        for level in args.levels:
            texts_fn = lambda ids, level=level: doc_texts(corpus, level, ids)  # noqa: E731
            for split in args.splits:
                todo = []
                if 2 in args.models:
                    todo.append((2, base["dense"][(split, level)]))
                if 3 in args.models:
                    fused = rrf([base["bm25"][(split, level)], base["dense"][(split, level)], model1[(split, level)]],
                                args.rrf_k, args.k)
                    todo.append((3, fused))
                for n, cands in todo:
                    t0 = time.perf_counter()
                    scores = llm_scores(cands, qtext, level, texts_fn, args.reranker, cache_dir, holder, **kw)
                    reranked = sort_by(cands, scores)
                    final = reranked if n == 2 else rrf([cands, reranked], args.rrf_k, args.k)
                    timings[f"{name(level, n, split)}_rerank_s_per_query"] = (time.perf_counter() - t0) / max(len(cands), 1)
                    write_run(out / f"{name(level, n, split)}.tsv", final, qids[split], f"{args.team}_{level}_Model{n}", args.k)
                    print(f"wrote {name(level, n, split)}.tsv", flush=True)
        release(holder)
        if args.remove_models:
            remove_from_hf_cache([args.reranker])
    times_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")

    # --- evaluation on Study: Part 1 best, Part 2 best, Model1-3; every pair is significance-tested
    if args.no_eval or "study" not in args.splits:
        return
    for level in args.levels:
        qrel = qdir / f"Study_{level}_qrel.tsv"
        if not qrel.exists():
            continue
        runs = [out / f"{args.part1_team}_{level}_{args.part1_model}_study.tsv",
                out / f"{args.team}_{level}_{args.part2_model}_study.tsv"] + [
            out / f"{name(level, n, 'study')}.tsv" for n in (1, 2, 3)]
        runs = [str(r) for r in runs if r.exists()]
        subprocess.run([sys.executable, str(Path(__file__).with_name("eval_metrics.py")), "--qrels", str(qrel),
                        "--queries", str(qdir / "Study.json"), "--runs", *runs,
                        "--summary-out", f"part3_{level}_summary.csv", "--sig-out", f"part3_{level}_sig.csv",
                        "--per-query-out", f"part3_{level}_per_query.csv"], check=True)


if __name__ == "__main__":
    main()
