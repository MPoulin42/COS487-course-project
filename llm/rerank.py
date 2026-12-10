# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Pointwise LLM re-ranking from the yes/no next-token logits.

The LLM reads one (query, document) pair and must answer "yes" or "no" to "does this document
answer the query?". No text is generated: we run one forward pass and read the logits of the
answer tokens at the last position. The relevance score is the log-odds

    score = logsumexp(logits of the "yes" tokens) - logsumexp(logits of the "no" tokens)

(log P(yes) - log P(no) restricted to those tokens), which ranks the same as P(yes) but does not
saturate at 1.0 for confident pairs.

Prompt styles
    qwen3-reranker  the exact input format of Qwen3-Reranker (Zhang et al., 2025), an LLM fine-tuned
                    for this yes/no judgment (default model: Qwen/Qwen3-Reranker-0.6B, Apache 2.0)
    chat            the tokenizer's chat template, for any general instruct LLM (zero-shot)

Scores are cached in llm_cache/rerank_<level>.jsonl keyed by (model, prompt version, level, query,
docid) and written after every chunk, so an interrupted run resumes and re-runs are exact.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

from llm.common import JsonlCache, cache_key, free_gpu

PROMPT_VERSION = "yesno-v1"
JUDGE = ('Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
         'Note that the answer can only be "yes" or "no".')
INSTRUCTION = {
    "paper": "Given a question about scientific research, judge whether this arXiv paper (title and abstract) "
             "is relevant to answering the question.",
    "paragraph": "Given a question about scientific research, judge whether this paragraph of an arXiv paper "
                 "answers the question.",
}
QWEN3_PREFIX = f"<|im_start|>system\n{JUDGE}<|im_end|>\n<|im_start|>user\n"
QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class YesNoReranker:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    def __init__(self, model_id: str, prompt_style: str = "auto", max_doc_tokens: int = 384, batch_size: int = 16):
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        from llm.expansion import load_causal_lm

        self.model_id = model_id
        self.style = ("qwen3-reranker" if "reranker" in model_id.lower() else "chat") if prompt_style == "auto" else prompt_style
        self.max_doc_tokens, self.batch_size = max_doc_tokens, batch_size
        self.tok, self.model, self.device = load_causal_lm(model_id)
        # Qwen3-Reranker was trained on lowercase "yes"/"no" (as in its model card); chat models may capitalise.
        words = (["yes"], ["no"]) if self.style == "qwen3-reranker" else (["yes", "Yes"], ["no", "No"])
        self.yes_ids = self._single_token_ids(words[0])
        self.no_ids = self._single_token_ids(words[1])
        if not self.yes_ids or not self.no_ids:
            raise ValueError(f"{model_id}: 'yes'/'no' are not single tokens; this scorer cannot be used")

    def _single_token_ids(self, words: Sequence[str]) -> List[int]:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        ids = [self.tok.encode(w, add_special_tokens=False) for w in words]
        return sorted({i[0] for i in ids if len(i) == 1})

    def prompt(self, query: str, doc: str, level: str) -> str:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        ids = self.tok.encode(doc, add_special_tokens=False)
        if len(ids) > self.max_doc_tokens:
            doc = self.tok.decode(ids[:self.max_doc_tokens])
        body = f"<Instruct>: {INSTRUCTION[level]}\n<Query>: {query}\n<Document>: {doc}"
        if self.style == "qwen3-reranker":
            return QWEN3_PREFIX + body + QWEN3_SUFFIX
        return self.tok.apply_chat_template([{"role": "system", "content": JUDGE}, {"role": "user", "content": body}],
                                            tokenize=False, add_generation_prompt=True)

    def score(self, pairs: Sequence[Tuple[str, str]], level: str) -> List[float]:
        # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
        """Log-odds of "yes" for each (query, document text) pair, batched by similar length."""
        import torch

        prompts = [self.prompt(q, d, level) for q, d in pairs]
        lengths = [len(p) for p in prompts]
        order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
        out = [0.0] * len(prompts)
        yes = torch.tensor(self.yes_ids, device=self.device)
        no = torch.tensor(self.no_ids, device=self.device)
        for start in range(0, len(order), self.batch_size):
            idx = order[start:start + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.device)
            with torch.no_grad():
                # logits_to_keep=1: only the last position's logits (avoids a batch x length x vocab tensor)
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            s = torch.logsumexp(logits[:, yes], -1) - torch.logsumexp(logits[:, no], -1)
            for i, v in zip(idx, s.tolist()):
                out[i] = v
        return out


def rerank_key(model_id: str, level: str, query: str, doc_id: str) -> str:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    return cache_key(model_id, PROMPT_VERSION, level, query, doc_id)


def llm_scores(candidates: Dict[str, List[Tuple[str, float]]], queries: Dict[str, str], level: str,
               get_texts: Callable[[set], Dict[str, str]], model_id: str, cache_dir: str | Path,
               reranker_holder: dict, chunk: int = 2048, **reranker_kw) -> Dict[str, Dict[str, float]]:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """{qid: {docid: LLM score}} for every candidate. Uncached pairs are scored (loading the LLM into
    reranker_holder["model"] on first need, so several calls share one loaded model)."""
    cache = JsonlCache(Path(cache_dir) / f"rerank_{level}.jsonl")
    todo = [(q, d) for q, docs in candidates.items() for d, _ in docs
            if rerank_key(model_id, level, queries[q], d) not in cache]
    todo = list(dict.fromkeys(todo))
    total = sum(len(v) for v in candidates.values())
    print(f"  LLM scores ({level}): {total - len(todo)} of {total} pairs cached, {len(todo)} to score", flush=True)
    if todo:
        if reranker_holder.get("model") is None:
            reranker_holder["model"] = YesNoReranker(model_id, **reranker_kw)
        rr = reranker_holder["model"]
        texts = get_texts({d for _, d in todo})
        t0 = time.perf_counter()
        for start in range(0, len(todo), chunk):
            part = todo[start:start + chunk]
            scores = rr.score([(queries[q], texts[d]) for q, d in part], level)
            cache.put_many({"k": rerank_key(model_id, level, queries[q], d), "q": q, "d": d, "s": s}
                           for (q, d), s in zip(part, scores))
            done = start + len(part)
            el = time.perf_counter() - t0
            print(f"    {done}/{len(todo)} pairs, {done / el:.1f} pairs/s, ETA {(len(todo) - done) / (done / el) / 60:.1f} min",
                  flush=True)
    return {q: {d: cache.get(rerank_key(model_id, level, queries[q], d))["s"] for d, _ in docs}
            for q, docs in candidates.items()}


def release(reranker_holder: dict) -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    reranker_holder["model"] = None
    free_gpu()
