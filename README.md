# Quick start

```bash
bash install.sh                                   # conda env "ir-project" + NLTK stopwords
conda activate ir-project
export HF_HOME=/path/to/your/netstore/hf_cache    # CS servers: keep model downloads off the home quota
# CS servers: the shared /opt/anaconda3 conda can fail with a PermissionError. If it does, use a venv instead:
#   /usr/bin/python3 -m venv ~/netstore1/venvs/ir-project && source ~/netstore1/venvs/ir-project/bin/activate
#   pip install 'torch==2.6.*' --index-url https://download.pytorch.org/whl/cu124   # then the other packages in environment.yml

# Part 2 (GPU): fine-tune both neural models, encode the collection, write the 8 result files, evaluate
bash run.sh part2 DATA_DIR QUERIES_DIR TEAM

# Part 1: all eight TF-IDF/BM25 Study/Test result files (+ metrics and significance tests if qrels are given)
bash run.sh experiments DATA_DIR QUERIES_DIR TEAM [Study_paper_qrel.tsv Study_paragraph_qrel.tsv]

# Search interface (http://127.0.0.1:5000): BM25, TF-IDF, and the Part 2 models once their indexes exist
bash run.sh app DATA_DIR [QUERIES_DIR TEAM]
```

`DATA_DIR` is the folder of per-paper JSON files; `QUERIES_DIR` holds `Train.json`, `Study.json`, `Test.json` and
the `Train_*`/`Study_*` qrel files. Result files go to `Retrieval Results/` using the exact names from the assignment.

## Part 2: neural retrieval

| Step | Command (run by `bash run.sh part2`) | Output |
| --- | --- | --- |
| Clean corpus | `python -m neural.corpus --data-dir DATA` | `neural_cache/corpus.pkl` |
| Training triples (Train split only, 90/10 by query) | `python -m neural.build_training_data --queries-dir Q` | `neural_cache/triples/{train,val}.jsonl` |
| Fine-tune dense model | `python -m neural.train --model dense --out models/dense` | `models/dense/final`, `loss.png`, `loss_history.json` |
| Fine-tune SPLADE | `python -m neural.train --model sparse --out models/sparse` | `models/sparse/final`, `loss.png`, `loss_history.json` |
| Encode collection (resumable shards) | `python -m neural.encode --model dense\|sparse --checkpoint ... --index ...` | `indexes/{dense,sparse}/{paper,paragraph}/` |
| Result files + evaluation | `python run_part2.py --queries-dir Q --team TEAM` | `Retrieval Results/TEAM_{paper,paragraph}_{dense,sparse}_{study,test}.tsv`, `part2_*_{summary,sig,per_query}.csv`, `search_times_part2.json` |

* **Dense**: `sentence-transformers/all-distilroberta-v1` bi-encoder fine-tuned with MultipleNegativesRankingLoss
  (in-batch negatives + one hard negative per pair); exact cosine search over float16 embeddings.
* **Sparse**: SPLADE `naver/splade_v2_max` fine-tuned with SpladeLoss (sparse MNRL + FLOPS regularisation);
  document vectors capped at 256 terms and stored as an inverted index (CSC matrix).
* **Pre-processing**: title metadata ("DOI:", "Preprint:", "Thanks:" ...) stripped, HTML entities and whitespace
  normalised, paragraphs under 25 characters left out of the paragraph index; duplicate checklist boilerplate is kept
  because some queries target it (`neural/corpus.py`).
* **Hard negatives**: a non-relevant paragraph from the same paper (paragraph pairs); a paper ranked 10-50 by the
  untuned dense model (paper pairs).
* **Evaluation** compares Part 1 BM25, dense and SPLADE on Study with every metric and paired t-tests plus
  randomization tests between every pair (`eval_metrics.py`).

To label the top paragraph of each Test query for the best model (the `TEAM_qrel_part2_test.tsv` deliverable), start
the app with `python app.py --data-dir DATA --queries-dir QUERIES --team TEAM --best-model dense` (or `sparse`) and open
`/annotate`. Labels are saved on every click.

| File | Role |
| --- | --- |
| `tokenizationandtfidf.py` | Part 1 tokenizer (`tokenize`) |
| `t2_framework/` | Part 1 TF-IDF / BM25 scoring and the public `search` API |
| `pipeline.py` | Loads per-paper JSON, builds paper/paragraph indexes (cached), configures the API |
| `neural/` | Part 2 corpus cleaning, training data, fine-tuning, encoding, dense/sparse retrievers |
| `app.py`, `templates/`, `static/` | Flask search interface and annotation page |
| `run_experiments.py`, `run_part2.py`, `eval_metrics.py` | Result-file generation and evaluation |

Paper-level documents are title + abstract; paragraph-level documents are single paragraphs.

## Contributions

* Part 1: Nicolas Borelli, Jobe Odulio, Mathieu Poulin, Brady Roy (see git history).
* Part 2: Mathieu Poulin (neural retrieval pipeline, experiments, interface, report).

# COS487 T2 Retrieval API

T2 owns the scoring and ranking layer. T1 owns document extraction, tokenization, and index/statistics construction. T4 imports the public interface directly from `t2_framework/retrieval.py`; a separate `api.py` wrapper is unnecessary.

## Public interface T4 calls

```python
from t2_framework.retrieval import search, get_paper, get_paragraph, tokenize

results = search("visual diffusion model replication", model="bm25", level="paper", k=100)
# [{"id": "2408.00001", "score": 12.3, "rank": 1}, ...]
paper = get_paper("2408.00001")
# {"paper_id": "2408.00001", "title": "...", "abstract": "..."}
paragraph = get_paragraph("2408.00001_1")
# {"para_id": "2408.00001_1", "paper_id": "2408.00001", "text": "..."}
tokens = tokenize("Query text")  # calls the configured T1 tokenizer
```

`configure_retrieval(...)` is an application-startup function, not a per-query call. The application must call it once with T1's real `CollectionStats` for both `paper` and `paragraph`, the full per-paper JSON records, and T1's tokenizer. The four public functions above do not guess paths or load mock data implicitly.

## T1 → T2 startup configuration

T1's collection export must provide both `paper` and `paragraph`. Each collection uses this exact schema:

```json
{
  "inverted_index": {"token": {"document_id": 2}},
  "df": {"token": 4},
  "doc_lengths": {"document_id": 120},
  "num_docs": 100,
  "avg_doc_length": 120.5
}
```

Each per-paper source JSON should use this schema (matching the supplied `2408.00001.json`):

```json
{
  "paper_id": "2408.00001",
  "title": "Paper title",
  "abstract": "Paper abstract",
  "paragraphs": {
    "2408.00001_1": "Paragraph text..."
  }
}
```

At startup, convert each collection payload to `CollectionStats` and load the source records by paper ID, then configure the API:

```python
import json
from pathlib import Path
from t2_framework import CollectionStats
from t2_framework.retrieval import configure_retrieval
from t1_preprocessing import tokenize  # replace with T1's actual import

bundle = json.loads(Path("t1_index_bundle.json").read_text(encoding="utf-8"))
paper_collection = CollectionStats.from_mapping(bundle["paper"])
paragraph_collection = CollectionStats.from_mapping(bundle["paragraph"])

records = {}
for path in Path("paper_json").glob("*.json"):
    record = json.loads(path.read_text(encoding="utf-8"))
    records[str(record["paper_id"])] = record

configure_retrieval(
    paper_collection=paper_collection,
    paragraph_collection=paragraph_collection,
    paper_records=records,
    tokenizer=tokenize,
)
```

The `t1_preprocessing` module name and paths above are placeholders to replace with T1's actual names. This configuration intentionally raises errors if files, fields, IDs, or tokenizer do not match; it does not substitute mock data.

## Scoring details

- `t2_framework/scoring.py` implements TF-IDF and BM25 directly. It does not use `scikit-learn`, `PyTerrier`, or `rank-bm25`.
- TF-IDF uses the course-demo weighting `tf_weight = 1 + log10(tf)`, `idf = log10(N / df)`, and cosine normalization.
- BM25 defaults to `k1=1.5`, `b=0.75` and positive RSJ IDF `ln(1 + (N-df+0.5)/(df+0.5))`.
- If the instructor/team specifies a different exact formula variant, update and document it before official runs.
- Query tokenization must be T1's exact tokenizer, including stemming, stopwords, case folding, and punctuation rules.

## Errors are intentional

- API search before `configure_retrieval`: `RuntimeError` explains startup configuration is missing.
- Missing collection fields or mismatched IDs: `ValueError` names the missing/mismatched data.
- Unknown model/level or negative `k`: `ValueError`.
- Unknown paper/paragraph IDs: `KeyError`.
- Missing JSON paths: `FileNotFoundError`.

No public API method automatically loads mock data. Mock data exists only for explicitly running tests.

## Run tests

From the project directory:

```bash
python -m unittest discover -s tests -v
```

The tests use small declared fixtures to test contracts and file formats. They do not validate retrieval quality over the real corpus.

## TREC output

` t2_framework/io_utils.py ` writes six-column TREC runs: `qid Q0 docid rank score run_id`. Generate the eight official files only after configuring the API with T1's real collections and tokenizer.

<!-- Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review] -->
## Part 3: retrieval with open-source LLMs

```bash
bash install.sh && conda activate ir-project          # same environment as Part 2 (no new packages)
export HF_HOME=/path/to/your/netstore/hf_cache        # CS servers: model downloads on netstore
bash run.sh part3 DATA_DIR QUERIES_DIR Poulin --remove-models   # GPU; needs models/dense/final + indexes/dense
```

| Model | What it does | Code |
| --- | --- | --- |
| Model1 | LLM query expansion (query2doc): `Qwen/Qwen3-4B-Instruct-2507` writes a pseudo-passage per query (greedy); query + passage is searched with the fine-tuned Part 2 dense retriever | `llm/expansion.py` |
| Model2 | LLM re-ranking: the Part 2 dense top 100 re-ordered by `Qwen/Qwen3-Reranker-0.6B` yes/no log-odds | `llm/rerank.py` |
| Model3 | RRF(BM25, dense, Model1) top 100, re-ranked by the same LLM, final RRF of fused rank and LLM rank | `llm/fusion.py`, `llm/rerank.py` |

`run_part3.py` writes `Retrieval Results/Poulin_{paper,paragraph}_Model{1,2,3}_{study,test}.tsv`, caches every LLM
output in `llm_cache/` (re-runs read the cache and reproduce the files exactly), records timings in
`search_times_part3.json`, and evaluates BM25 (Part 1 best), dense (Part 2 best) and Models 1-3 on Study with
`eval_metrics.py` (all metrics, both MRR/P@5 variants, paired t-test + randomization test between every pair):
`part3_{paper,paragraph}_{summary,sig,per_query}.csv`. The `Retrieval Results/` folder is git-ignored and must
be present (Part 1 BM25 and Part 2 dense runs are inputs). See `PART3_NOTES.md` for the step-by-step server run.

Manual Test qrel for the best Part 3 model (labels are assigned by hand; nothing is pre-filled):
`python app.py --data-dir DATA --queries-dir QUERIES --team Poulin --best-model Model2 --part 3 --annotate-only`
then open `/annotate`; labels go to `Poulin_qrel_part3_test.tsv`.
<!-- End of Claude-generated block. -->

## AI tool disclosure

<!-- Drafted with Claude (Opus 5.5), Dec 2026, from the author's LLM-use log. [Mathieu: confirm or edit before submitting] -->
| Date | Tool | Used for | Not used for |
| --- | --- | --- | --- |
| Nov 16, 2026 | Claude (Opus 5.5), Anthropic | First-draft design and code scaffold for the three Part 3 models (`llm/`, `run_part3.py`), the `part3` mode of `run.sh`, the Part 3 README section, `PART3_NOTES.md` and a first draft of the Part 3 paper sections (`paper/part3_draft.tex`) | Relevance labels: every Test qrel label was assigned manually by the author |
| Dec 9, 2026 | Claude (Opus 5.5), Anthropic | Review of the uncommitted Part 3 code, a stubbed end-to-end dry run, an fp16 fallback for GPUs without bfloat16, `.gitignore` entries, this disclosure section | Relevance labels; reported results (all numbers come from `eval_metrics.py` runs) |

Every AI-generated file or block is labeled in place ("Generated with Claude (Opus 5.5)"). The author reviewed, ran and
can explain all submitted code. The retrieval system itself uses only open-weight LLMs (Qwen3, Apache 2.0); no closed-source
LLM is part of the system.
