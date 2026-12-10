#!/usr/bin/env python3
# Generated with Claude (Opus 5.5), Dec 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Build paper/results_part3.tex from the Part 3 evaluation files (Study queries).

Reads, from the repository root (written by run_part3.py on the server):
    part3_{paper,paragraph}_{summary,sig,per_query}.csv   BM25 (Part 1) vs dense (Part 2) vs Model1-3
    search_times_part3.json                               per-query cost of the LLM stages

    python paper/make_tables_part3.py
"""

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "results_part3.tex"
METRICS = ["nDCG", "nDCG@5", "MRR_lenient", "MRR_strict", "P@5_lenient", "P@5_strict", "P@10_lenient", "P@10_strict"]
NAMES = {"nDCG": "nDCG", "nDCG@5": "nDCG@5", "MRR_lenient": r"MRR$_{\ge1}$", "MRR_strict": r"MRR$_{2}$",
         "P@5_lenient": r"P@5$_{\ge1}$", "P@5_strict": r"P@5$_{2}$", "P@10_lenient": r"P@10$_{\ge1}$",
         "P@10_strict": r"P@10$_{2}$"}
MODELS = ("bm25", "dense", "Model1", "Model2", "Model3")
LABEL = {"bm25": "BM25 (Part 1)", "dense": "Dense (Part 2)", "Model1": "M1: LLM expansion",
         "Model2": "M2: LLM re-rank", "Model3": "M3: fusion + re-rank"}
SHORT = {"bm25": "BM25", "dense": "Dense", "Model1": "M1", "Model2": "M2", "Model3": "M3"}
# every Part 3 model against both baselines, then the Part 3 models against each other (first - second)
PAIRS = [(m, b) for m in ("Model1", "Model2", "Model3") for b in ("dense", "bm25")] + [
    ("Model2", "Model1"), ("Model3", "Model1"), ("Model3", "Model2")]


def model_of(run):
    return next(m for m in MODELS if f"_{m}_" in run)


def read(name):
    with open(ROOT / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summary_table():
    lines = []
    for level in ("paper", "paragraph"):
        rows = {model_of(r["run"]): {m: float(r[m]) for m in METRICS} for r in read(f"part3_{level}_summary.csv")}
        best = {m: max(v[m] for v in rows.values()) for m in METRICS}
        lines.append(r"\multicolumn{9}{l}{\textit{%s level}} \\" % level.capitalize())
        for model in MODELS:
            cells = [(r"\textbf{%.4f}" if rows[model][m] == best[m] else "%.4f") % rows[model][m] for m in METRICS]
            lines.append(LABEL[model] + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines.pop()
    head = "Model & " + " & ".join(NAMES[m] for m in METRICS) + r" \\"
    return (r"\begin{table*}[t]\caption{Results on the 250 Study queries (mean over queries; $\ge1$ = Relevant or "
            r"Partially Relevant counted as relevant, 2 = Relevant only). Best value per level in bold.}"
            r"\label{tab:p3summary}" "\n"
            r"\small\begin{tabular}{lrrrrrrrr}\toprule" "\n" + head + r"\midrule" "\n" + "\n".join(lines) + "\n"
            r"\bottomrule\end{tabular}\end{table*}" "\n")


def cell(d, p):
    s = "0.000" if abs(d) < 5e-4 else ("$+$%.3f" % d if d > 0 else "$-$%.3f" % -d)
    return s + ("$^*$" if float(p) < 0.05 else "")


def sig_table():
    lines = []
    for level in ("paper", "paragraph"):
        tests = {}
        for r in read(f"part3_{level}_sig.csv"):
            a, b = model_of(r["run_A"]), model_of(r["run_B"])
            tests[(a, b, r["metric"])] = (float(r["diff(A-B)"]), r["p_randomization"])
            tests[(b, a, r["metric"])] = (-float(r["diff(A-B)"]), r["p_randomization"])
        lines.append(r"\multicolumn{9}{l}{\textit{%s level}} \\" % level.capitalize())
        for a, b in PAIRS:
            lines.append(f"{SHORT[a]} $-$ {SHORT[b]} & " + " & ".join(cell(*tests[(a, b, m)]) for m in METRICS) + r" \\")
        lines.append(r"\midrule")
    lines.pop()
    return (r"\begin{table*}[t]\caption{Paired differences in means on the 250 Study queries. $^*$ = significant "
            r"at $p<0.05$ in a two-sided paired randomization test (10{,}000 sign flips); paired $t$-test $p$-values "
            r"are in \texttt{part3\_*\_sig.csv}. No correction for multiple comparisons.}\label{tab:p3sig}" "\n"
            r"\small\setlength{\tabcolsep}{4pt}\begin{tabular}{lrrrrrrrr}\toprule" "\n"
            "Pair & " + " & ".join(NAMES[m] for m in METRICS) + r" \\\midrule" "\n" + "\n".join(lines) + "\n"
            r"\bottomrule\end{tabular}\end{table*}" "\n")


def difficulty_table():
    lines = []
    for level in ("paper", "paragraph"):
        groups = defaultdict(list)
        for r in read(f"part3_{level}_per_query.csv"):
            groups[(model_of(r["run"]), r["label"])].append(float(r["nDCG@5"]))
        for lab in ("Easy", "Medium", "Hard"):
            n = len(groups[("bm25", lab)])
            vals = {m: sum(groups[(m, lab)]) / n for m in MODELS}
            top = max(vals.values())
            lines.append(f"{level.capitalize()} & {lab} ({n}) & "
                         + " & ".join((r"\textbf{%.3f}" if vals[m] == top else "%.3f") % vals[m] for m in MODELS) + r" \\")
        lines.append(r"\midrule")
    lines.pop()
    return (r"\begin{table}[t]\caption{Mean nDCG@5 by query difficulty (Study queries; number of queries in "
            r"parentheses).}\label{tab:p3difficulty}" "\n"
            r"\small\setlength{\tabcolsep}{3pt}\begin{tabular}{llrrrrr}\toprule" "\n"
            r"Level & Difficulty & " + " & ".join(SHORT[m] for m in MODELS) + r" \\\midrule" "\n"
            + "\n".join(lines) + "\n" r"\bottomrule\end{tabular}\end{table}" "\n")


def time_table():
    t = json.loads((ROOT / "search_times_part3.json").read_text(encoding="utf-8"))
    exp_s = t["expansion_total_s"] / 500
    if exp_s == 0:  # a re-run that read every expansion from llm_cache/ records 0 s; use the generating run's log
        log = (ROOT / "part3_phaseA.log").read_text(encoding="utf-8", errors="replace")
        exp_s = float(re.findall(r"generated 500/500 \(([0-9.]+) s/query\)", log)[-1])
    rows = [r"M1: query expansion, 4B LLM (s/query) & \multicolumn{2}{c}{%.2f} \\" % exp_s]
    for n, what in ((1, "search_s_per_query"), (2, "rerank_s_per_query"), (3, "rerank_s_per_query")):
        vals = [t.get(f"Poulin_{lvl}_Model{n}_study_{what}") for lvl in ("paper", "paragraph")]
        rows.append(f"M{n}: {'dense search' if n == 1 else 'LLM re-ranking'} (s/query) & "
                    + " & ".join("--" if v is None else "%.3f" % v for v in vals) + r" \\")
    return (r"\begin{table}[t]\caption{Cost of the LLM stages on one NVIDIA RTX A5000 (Study queries, batched). "
            r"Re-ranking times exclude pairs already scored for another model (cached).}\label{tab:p3time}" "\n"
            r"\small\begin{tabular}{lrr}\toprule Stage & Paper & Paragraph \\\midrule" "\n" + "\n".join(rows) + "\n"
            r"\bottomrule\end{tabular}\end{table}" "\n")


if __name__ == "__main__":
    OUT.write_text("% Generated by paper/make_tables_part3.py -- do not edit by hand.\n" + summary_table() + "\n"
                   + sig_table() + "\n" + difficulty_table() + "\n" + time_table(), encoding="utf-8")
    print(f"wrote {OUT}")
