# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Shared helpers for the Part 3 LLM models.

Reproducibility: every LLM output (generated expansions, re-ranking scores) is appended to a JSONL
cache under llm_cache/ keyed by a hash of (model id, prompt version, inputs). A re-run reads the
cache instead of calling the LLM again, so result files are byte-identical across re-runs even
though batched fp16/bf16 GPU inference is not bit-exact across hardware.
"""

from __future__ import annotations

import gc
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

LEVELS = ("paper", "paragraph")
SPLITS = {"study": "Study.json", "test": "Test.json"}
Ranking = Dict[str, List[Tuple[str, float]]]  # qid -> [(docid, score)] in rank order


def set_seed(seed: int = 487) -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Seed Python, NumPy and torch (decoding is greedy anyway; this covers any library randomness)."""
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_queries(path: Path) -> List[dict]:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    return [{"query_id": str(q["query_id"]), "query": q["query"]} for q in json.loads(Path(path).read_text(encoding="utf-8"))]


def cache_key(*parts: str) -> str:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


class JsonlCache:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Append-only key -> record cache. Each line is {"k": key, ...fields}; later lines win."""

    def __init__(self, path: str | Path):
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        self.path = Path(path)
        self.data: Dict[str, dict] = {}
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rec = json.loads(line)
                        self.data[rec["k"]] = rec

    def __contains__(self, key: str) -> bool:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        return key in self.data

    def get(self, key: str) -> dict | None:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        return self.data.get(key)

    def put_many(self, records: Iterable[dict]) -> None:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        """Append records (each must contain "k") and flush, so an interrupted run resumes here."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            for rec in records:
                self.data[rec["k"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_run(path: str | Path, qids: Sequence[str] | None = None, k: int = 100) -> Ranking:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """6-column TREC run -> {qid: [(docid, score)]} sorted by rank, cut at k (optionally only some qids)."""
    keep = set(qids) if qids is not None else None
    rows: Dict[str, List[Tuple[int, str, float]]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 6 or (keep is not None and parts[0] not in keep):
                continue
            rows.setdefault(parts[0], []).append((int(parts[3]), parts[2], float(parts[4])))
    return {q: [(d, s) for _, d, s in sorted(items)[:k]] for q, items in rows.items()}


def write_run(path: str | Path, ranking: Ranking, qids: Sequence[str], run_id: str, k: int = 100) -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Write qid Q0 docid rank score run_id (tab separated, query order of the query file, ranks 1..k)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8", newline="\n") as f:
        for q in qids:
            for rank, (doc, score) in enumerate(ranking.get(q, [])[:k], 1):
                f.write(f"{q}\tQ0\t{doc}\t{rank}\t{score:.6f}\t{run_id}\n")


def doc_texts(corpus: dict, level: str, ids: Iterable[str], with_title: bool = True) -> Dict[str, str]:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Cleaned text (neural/corpus.py) of the requested documents only.

    Paper documents are already "title. abstract". Paragraphs get their paper's title in front
    (when with_title), which gives the LLM the context a bare paragraph often lacks.
    """
    need = set(ids)
    out: Dict[str, str] = {}
    for doc_id, text in zip(corpus[level]["ids"], corpus[level]["texts"]):
        if doc_id in need:
            if level == "paragraph" and with_title:
                title = corpus["titles"].get(doc_id.rsplit("_", 1)[0], "")
                text = f"Paper title: {title}\nParagraph: {text}" if title else text
            out[doc_id] = text
    missing = need - set(out)
    if missing:
        print(f"WARNING: {len(missing)} {level} ids not in the cleaned corpus (e.g. {sorted(missing)[:3]}); "
              "they get empty text", flush=True)
        out.update({m: "" for m in missing})
    return out


def free_gpu() -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def remove_from_hf_cache(repo_ids: Sequence[str]) -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Delete downloaded model snapshots from the Hugging Face cache ($HF_HOME) after use (CS server quota)."""
    from huggingface_hub import scan_cache_dir

    info = scan_cache_dir()
    revs = [rev.commit_hash for repo in info.repos if repo.repo_id in set(repo_ids) for rev in repo.revisions]
    if not revs:
        print(f"HF cache: nothing to remove for {list(repo_ids)}")
        return
    strategy = info.delete_revisions(*revs)
    print(f"HF cache: removing {list(repo_ids)} ({strategy.expected_freed_size_str})")
    strategy.execute()
