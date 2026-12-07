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
| `paper/` | Part 2 report (`paper.tex`, compiled `paper.pdf`) and the scripts that make its tables and figures |
| `Retrieval Results.zip` | Part 1 TF-IDF/BM25 run files (team `NJMB`). It holds 7 of the 8: `NJMB_paragraph_bm25_test.tsv` is missing, so regenerate it with `bash run.sh experiments` if it is needed |

Paper-level documents are title + abstract; paragraph-level documents are single paragraphs.

## Contributions

* Part 1: Nicolas Borelli, Jobe Odulio, Mathieu Poulin, Brady Roy (see git history).
* Part 2: Mathieu Poulin (neural retrieval pipeline, experiments, interface, report).

# Part 1 retrieval API (`t2_framework`)

`t2_framework/retrieval.py` scores and ranks with TF-IDF and BM25. The Part 2 models do not go through it:
`neural/retrievers.py` returns results in the same `{"id", "score", "rank"}` shape, and `search()` in `app.py` sends
each model to the right one.

## Public interface

```python
from t2_framework.retrieval import search, get_paper, get_paragraph, tokenize

results = search("visual diffusion model replication", model="bm25", level="paper", k=100)
# [{"id": "2408.00001", "score": 12.3, "rank": 1}, ...]
paper = get_paper("2408.00001")
# {"paper_id": "2408.00001", "title": "...", "abstract": "..."}
paragraph = get_paragraph("2408.00001_1")
# {"para_id": "2408.00001_1", "paper_id": "2408.00001", "text": "..."}
tokens = tokenize("Query text")  # the configured tokenizer
```

`configure_retrieval(...)` is called once at startup, not per query. `pipeline.build_system` does that: it reads the
per-paper JSON files, builds the paper and paragraph `CollectionStats` with the Part 1 tokenizer (or loads them from
`index_cache.pkl`), and passes them to `configure_retrieval` with the paper records and the tokenizer. The public
functions never guess paths or load mock data.

```python
import pipeline

pipeline.build_system("DATA_DIR", "index_cache.pkl")   # first run indexes the collection and writes the cache
hits = pipeline.api.search("graph neural networks", model="bm25", level="paragraph", k=10)
```

## Data formats

Each collection (`paper` and `paragraph`) is a `CollectionStats` with these fields:

```json
{
  "inverted_index": {"token": {"document_id": 2}},
  "df": {"token": 4},
  "doc_lengths": {"document_id": 120},
  "num_docs": 100,
  "avg_doc_length": 120.5
}
```

Each per-paper source JSON uses this schema (as in the supplied `2408.00001.json`):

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

`pipeline.load_records` also accepts a file holding a list of papers, and paragraphs given as a list.

## Scoring details

- `t2_framework/scoring.py` implements TF-IDF and BM25 directly. It does not use `scikit-learn`, `PyTerrier`, or `rank-bm25`.
- TF-IDF uses the course-demo weighting `tf_weight = 1 + log10(tf)`, `idf = log10(N / df)`, and cosine normalization.
- BM25 uses `k1=1.5`, `b=0.75` and the positive RSJ IDF `ln(1 + (N-df+0.5)/(df+0.5))`; each distinct query term counts once.
- Queries and documents go through the same tokenizer (`tokenizationandtfidf.tokenize`): HTML stripped, lowercased,
  alphabetic tokens only (`\b[a-z]+\b`), NLTK English stop words removed, no stemming.

## Errors are intentional

- API search before `configure_retrieval`: `RuntimeError` explains startup configuration is missing.
- Missing collection fields or mismatched IDs: `ValueError` names the missing/mismatched data.
- Unknown model/level or negative `k`: `ValueError`.
- Unknown paper/paragraph IDs: `KeyError`.
- No paper JSON found under the data folder: `FileNotFoundError`.

## TREC output

`run_experiments.py` (Part 1) and `run_part2.py` (Part 2) write six-column TREC runs, tab-separated, top 100 per query:
`qid Q0 docid rank score run_id`.
