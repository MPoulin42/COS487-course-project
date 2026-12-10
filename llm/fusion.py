# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Rank fusion and re-sorting of candidate lists (pure Python, no tuning on Study or Test)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

Ranking = Dict[str, List[Tuple[str, float]]]


def rrf(rankings: Sequence[Ranking], k: int = 60, depth: int = 100) -> Ranking:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Reciprocal rank fusion (Cormack et al., 2009): score(d) = sum_r 1 / (k + rank_r(d)).

    Documents absent from a list get nothing from it. k = 60 is the value from the original paper and
    is not tuned. Ties are broken by document id so the output is deterministic. Returns the top depth.
    """
    qids = sorted({q for r in rankings for q in r})
    out: Ranking = {}
    for q in qids:
        fused: Dict[str, float] = {}
        for r in rankings:
            for rank, (doc, _) in enumerate(r.get(q, []), 1):
                fused[doc] = fused.get(doc, 0.0) + 1.0 / (k + rank)
        out[q] = sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:depth]
    return out


def sort_by(candidates: Ranking, scores: Dict[str, Dict[str, float]]) -> Ranking:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Re-order each candidate list by the new scores; ties keep the first-stage order."""
    out: Ranking = {}
    for q, docs in candidates.items():
        pos = {d: i for i, (d, _) in enumerate(docs)}
        out[q] = sorted(((d, scores[q][d]) for d, _ in docs), key=lambda x: (-x[1], pos[x[0]]))
    return out
