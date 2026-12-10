#!/usr/bin/env bash
# Usage:
#   bash run.sh part2       DATA_DIR QUERIES_DIR TEAM     # Part 2: fine-tune, encode, retrieve, evaluate (GPU)
#   bash run.sh experiments DATA_DIR QUERIES_DIR TEAM [STUDY_PAPER_QREL STUDY_PARAGRAPH_QREL]   # Part 1 runs
#   bash run.sh app         DATA_DIR [QUERIES_DIR TEAM]   # search interface (adds neural models if indexes exist)
# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
#   bash run.sh part3       DATA_DIR QUERIES_DIR TEAM [run_part3.py options]   # Part 3: LLM models, 12 result files, evaluation (GPU)
# End of Claude-generated block.
#
# DATA_DIR    = folder of per-paper JSON files (on the CS servers: /mnt/netstore1_datasets/IR26/...)
# QUERIES_DIR = folder with Train.json, Study.json, Test.json and the Train_/Study_ qrel files
set -e
mode=$1; data=$2
case "$mode" in
  part2)
    queries=$3; team=$4
    # 1. cleaned corpus cache  2. training triples (Train split only)  3. fine-tuning
    # Finished steps are skipped on a re-run (delete their output to redo them); encoding resumes per shard.
    python -m neural.corpus --data-dir "$data"
    [ -f neural_cache/triples/train.jsonl ] || python -m neural.build_training_data --queries-dir "$queries"
    [ -d models/dense/final ]  || python -m neural.train --model dense  --out models/dense
    [ -d models/sparse/final ] || python -m neural.train --model sparse --out models/sparse
    # 4. encode the collection (resumable)  5. result files + evaluation vs Part 1 BM25
    python -m neural.encode --model dense  --checkpoint models/dense/final  --index indexes/dense
    python -m neural.encode --model sparse --checkpoint models/sparse/final --index indexes/sparse
    # Part 1 BM25 Study runs (the significance-test baseline) ship in "Retrieval Results.zip"
    python -c "import zipfile, os; z = zipfile.ZipFile('Retrieval Results.zip'); [z.extract(n) for n in z.namelist() if n.endswith('_study.tsv') and not os.path.exists(n)]"
    python run_part2.py --queries-dir "$queries" --team "$team" ;;
  experiments)
    args=(--data-dir "$data" --queries-dir "$3" --team "$4")
    [ -n "$5" ] && args+=(--study-qrels-paper "$5")
    [ -n "$6" ] && args+=(--study-qrels-paragraph "$6")
    python run_experiments.py "${args[@]}" ;;
  part3)
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    queries=$3; team=$4; shift 4
    # 1. cleaned corpus cache (skipped if it exists)  2. Part 1/2 runs needed as baselines and as Model 3 input
    python -m neural.corpus --data-dir "$data"
    python -c "import zipfile, os; z = zipfile.ZipFile('Retrieval Results.zip'); [z.extract(n) for n in z.namelist() if n.endswith('.tsv') and not os.path.exists(n)]"
    # 3. Models 1-3 (LLM outputs cached in llm_cache/), the 12 result files, evaluation + significance tests
    python run_part3.py --data-dir "$data" --queries-dir "$queries" --team "$team" "$@" ;;
    # End of Claude-generated block.
  app)
    args=(--data-dir "$data")
    [ -n "$3" ] && args+=(--queries-dir "$3" --team "$4")
    python app.py "${args[@]}" ;;
  *) sed -n 2,12p "$0"; exit 1 ;;  # (Claude-generated edit: usage range 2,9 -> 2,12 to include the part3 line)
esac
