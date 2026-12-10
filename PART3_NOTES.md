<!-- Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review] -->
> **AI-generated document.** Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]

# Part 3 notes (LLM retrieval models)

## The three models and why

| | Model | LLM | Builds on |
| --- | --- | --- | --- |
| **Model1** | Query expansion (query2doc): the LLM writes a ~100-word "arXiv passage" answering the query (greedy decoding); `query + "\n" + passage` is encoded by the fine-tuned Part 2 dense model and searched in `indexes/dense` | `Qwen/Qwen3-4B-Instruct-2507` (Apache 2.0) | Part 2 dense retriever + index (no re-encoding) |
| **Model2** | Pointwise LLM re-ranking of the Part 2 dense top 100; score = log P(yes) - log P(no) from the next-token logits (one forward pass, no generation) | `Qwen/Qwen3-Reranker-0.6B` (Apache 2.0) | `Poulin_<level>_dense_<split>.tsv` |
| **Model3** | Hybrid cascade: RRF(BM25, dense, Model1) top 100 -> same LLM re-ranker -> final RRF(fused rank, LLM rank) | both of the above | Part 1 BM25 runs, Part 2 dense runs, Model1 |

Why: the Part 2 paper found (a) Hard/paraphrased queries are the main failure, which expansion targets with document
vocabulary; (b) dense ranks relevant paragraphs in the top 100 but often not at rank 1, which a re-ranker fixes; (c) BM25,
dense and SPLADE retrieve very different documents (17-26% top-10 overlap) and Part 2's future work proposed fusion +
LLM re-ranking. Model 2 vs Model 3 isolates "re-rank dense only" vs "re-rank a fused, expanded pool and keep the first-stage
signal". Nothing is tuned on Study or Test (RRF k = 60 from Cormack et al. 2009; fixed prompts).

Reproducibility: greedy decoding, seed 487, and every LLM output is cached in `llm_cache/expansions.jsonl` and
`llm_cache/rerank_{paper,paragraph}.jsonl` (keyed by model id, prompt version, query text, doc id). A re-run reads the
cache and rewrites identical files. Changing a prompt? Bump `PROMPT_VERSION` in that module.

## Files

New (all labeled): `llm/__init__.py`, `llm/common.py`, `llm/expansion.py`, `llm/rerank.py`, `llm/fusion.py`,
`run_part3.py`, `PART3_NOTES.md`, `paper/part3_draft.tex`.
Extended (labeled blocks): `run.sh` (`part3` mode), `environment.yml` (comment only: no new packages needed),
`README.md` (Part 3 section), `app.py` (`--best-model Model1|Model2|Model3`; annotation of Part 3 runs from the run file).
`eval_metrics.py` was **not changed**: it already computes nDCG, nDCG@5, MRR and P@5/P@10 in both variants
(`_lenient` = rel >= 1, `_strict` = rel == 2) and paired t-tests + randomization tests between every pair of runs.

## Running on the CS GPU servers

1. Copy the code **and the local `Retrieval Results/` folder** (git-ignored; `Retrieval Results.zip` lacks
   `NJMB_paragraph_bm25_test.tsv`, which Model 3 needs). `models/dense/final`, `indexes/dense` and
   `neural_cache/corpus.pkl` should already be on the server from Part 2 (else `bash run.sh part2 ...` first).
2. Environment (same as Part 2):
   ```bash
   bash install.sh && conda activate ir-project      # or the venv fallback in README.md
   export HF_HOME=~/netstore1/hf_cache               # your netstore path; NOT the home quota
   nvidia-smi                                        # pick a free GPU: export CUDA_VISIBLE_DEVICES=N
   ```
3. Smoke test (5 queries per split, scratch folders, a couple of minutes incl. downloads):
   ```bash
   mkdir -p smoke_out && cp "Retrieval Results"/NJMB_*_bm25_*.tsv "Retrieval Results"/Poulin_*_dense_*.tsv smoke_out/
   python run_part3.py --queries-dir QUERIES_DIR --team Poulin --limit 5 --out smoke_out --cache-dir smoke_cache --no-eval
   head -3 smoke_cache/expansions.jsonl; head -3 smoke_out/Poulin_paragraph_Model3_study.tsv
   ```
   Read a few expansions: they should be on-topic scientific prose, not a restated question.
   Delete `smoke_out/` and `smoke_cache/` afterwards (the full run must not reuse a 5-query cache in a different folder;
   it does not, because it uses `llm_cache/`).
4. Full run (use `tmux`/`screen`; it resumes from the cache if interrupted):
   ```bash
   bash run.sh part3 DATA_DIR QUERIES_DIR Poulin --remove-models 2>&1 | tee part3.log
   ```
5. Clean up: `--remove-models` deletes both LLMs from `$HF_HOME` after use. Check what is left with the
   `hf cache` CLI (see `hf cache --help`; subcommand names differ between huggingface-hub versions) and remove leftovers.
   `remove_from_hf_cache` uses `huggingface_hub.scan_cache_dir()`, which is untested under huggingface-hub 1.x.
6. Bring back: the 12 `Poulin_*_Model{1,2,3}_*.tsv` files, `part3_*_{summary,sig,per_query}.csv`,
   `search_times_part3.json`, `part3.log`, and `llm_cache/` (small: needed to reproduce and to quote expansions).

## Expected runtime and GPU memory (estimates, not measured)

| Stage | Work | GPU memory | Time on an RTX A5000-class GPU |
| --- | --- | --- | --- |
| Expansion (Qwen3-4B, bf16) | 500 queries x <=128 new tokens | ~9-11 GB | ~5-15 min (+ ~8 GB download) |
| Model1 search | dense index on GPU (3.5 GB) + encoder | ~5 GB | < 1 min |
| Corpus load | `corpus.pkl` | CPU RAM ~6-8 GB | 1-3 min |
| Re-ranking (Qwen3-Reranker-0.6B) | ~100k (Model2) + up to ~100k (Model3, partly cached) pairs, <= ~500 tokens | ~3-6 GB at batch 16 | ~20-60 min |
| Evaluation | 5 runs x 2 levels, 10k permutations | CPU | a few min |

If you switch to `--reranker Qwen/Qwen3-Reranker-4B`: ~10-14 GB and roughly 4-6x slower. Out-of-memory: lower
`--rerank-batch-size` / `--gen-batch-size`.

## What was and was not tested locally

* Tested (laptop VM, plain Python 3.10 + NumPy, no torch): all new files parse; `run_part3.py --help` and
  `python -m llm.expansion --help` work; TREC read/write round-trip on the real `Poulin_*_dense_study.tsv` reproduces
  the Part 2 dense metrics exactly through `eval_metrics.py`; RRF and score re-sorting checked with stub scores;
  JSONL cache write/read checked. `bash -n run.sh` passes; usage text prints.
* **Not tested**: anything needing torch/transformers/flask (the repo's `.venv` is a Windows venv and the laptop has
  no GPU index): LLM loading, the Qwen3 chat templates, the `dtype=` / `logits_to_keep=` arguments under
  transformers 5.5, the yes/no token ids, dense search with expanded queries, and the app changes. The server smoke
  test (step 3) is the first real test.

## Open decisions for you

1. Model choices: confirm the two Hugging Face ids exist and are Apache 2.0 when you download (I could not check the
   Hub from here). Alternatives: expander `Qwen/Qwen2.5-7B-Instruct`; reranker `Qwen/Qwen3-Reranker-4B` (stronger, slower)
   or `--prompt-style chat` with a general instruct model (zero-shot, shows "LLM" more plainly).
2. Model 3 alternative: an LLM-based embedding model (`Qwen/Qwen3-Embedding-0.6B`) works with the existing Part 2 code
   (`python -m neural.encode --model dense --checkpoint Qwen/Qwen3-Embedding-0.6B --index indexes/qwen3emb`), but
   encoding 2.27M paragraphs with a 0.6B model likely takes many hours; not wired into `run_part3.py`.
3. Expansion text for the dense model: concatenation (current) vs averaging query and passage embeddings (HyDE style).
4. Model 3 final score: RRF of fused and LLM ranks (current) vs pure LLM order. Do not pick by Study results without
   saying so in the paper (that would be tuning on Study); Train queries could be used for such a choice.
5. Paragraph documents get "Paper title: ..." prepended for the re-ranker (`doc_texts(with_title=True)`); keep or drop.
6. Which model is "best" for the Test annotation: decide from the Study results, then annotate that model.
7. Whether to commit `llm_cache/` (recommended for reproducibility; `.gitignore` was not changed).
8. Multiple-comparison correction (10 pairs per metric): optional; mention it in the paper if not applied.

## Manual Test qrel (you label; nothing is pre-filled)

```bash
python app.py --data-dir DATA --queries-dir QUERIES_DIR --team Poulin --best-model ModelN --part 3 --annotate-only
```
Open http://127.0.0.1:5000/annotate, label each Test query's rank-1 paragraph 0/1/2 yourself. Output:
`Poulin_qrel_part3_test.tsv` (4 columns: `qid 0 paraid relevance`). Per the Part 3 rules, no AI-suggested labels.

## Deliverables checklist

- [ ] 12 result files in `Retrieval Results/`: `Poulin_paper_Model{1,2,3}_study.tsv`, `Poulin_paragraph_Model{1,2,3}_study.tsv`,
      `Poulin_paper_Model{1,2,3}_test.tsv`, `Poulin_paragraph_Model{1,2,3}_test.tsv` (check: 100 lines per query, 6 columns)
- [ ] `Poulin_qrel_part3_test.tsv` (250 lines, labeled manually)
- [ ] Paper PDF + LaTeX zip (revise `paper/part3_draft.tex`; label AI-assisted text per the policy)
- [ ] Slides PDF (presentation Dec 10)
- [ ] Code zip (with install command `bash install.sh` and run command `bash run.sh part3 ...`)
- [ ] Review every "[Mathieu: confirm after review]" label and fill it in after you verify the code
- [ ] Commit your own work on `dev-mat` (grading is per branch/commits)
