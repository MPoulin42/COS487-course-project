# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Part 3: retrieval with open-source large language models (LLMs).

Modules
    common.py     queries, TREC run I/O, on-disk JSONL cache of LLM outputs, seeds, Hugging Face cache cleanup
    expansion.py  Model 1 step: query2doc-style query expansion with an instruct LLM (greedy decoding)
    rerank.py     Models 2 and 3 step: pointwise LLM re-ranking from the yes/no next-token logits
    fusion.py     reciprocal rank fusion (RRF) and score-based re-sorting of candidate lists

Models (run_part3.py)
    Model1  LLM query expansion (query + generated pseudo-passage) -> fine-tuned Part 2 dense retriever
    Model2  LLM pointwise re-ranking of the Part 2 dense top 100
    Model3  RRF(BM25, dense, Model1) top 100 -> LLM re-ranking -> RRF(first-stage rank, LLM rank)
"""
