# Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
"""Query2doc-style query expansion (Wang et al., 2023) with an open-source instruct LLM.

For every query the LLM writes a short pseudo-passage "from an arXiv paper" that answers it. The
expanded query is the original query followed by that passage; it is encoded by the fine-tuned
Part 2 dense model (Model 1) instead of the bare query. The passage supplies the technical
vocabulary of the relevant documents that paraphrased (Hard) queries lack.

Decoding is greedy (do_sample=False) and every passage is cached in llm_cache/expansions.jsonl, so
the expansions (and therefore the result files) are identical on every re-run.

    python -m llm.expansion --queries-dir data --model Qwen/Qwen3-4B-Instruct-2507   # cache only
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, List, Sequence

from llm.common import SPLITS, JsonlCache, cache_key, free_gpu, load_queries, set_seed

PROMPT_VERSION = "q2d-v1"  # bump when the prompt changes, so old cache entries are not reused
SYSTEM = "You are an expert scientist who writes passages of research papers."
USER = ("Write one passage of about 100 words from an arXiv research paper published in 2024 that directly "
        "answers the question below. Use the technical terms a paper on this topic would use. "
        "Write only the passage; do not restate the question.\n\nQuestion: {query}")


def load_causal_lm(model_id: str, dtype: str = "bfloat16", device: str | None = None):
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Tokenizer (left padding, for batched generation / last-token scoring) and model in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    torch_dtype = getattr(torch, dtype) if device == "cuda" else torch.float32
    # Generated with Claude (Opus 5.5), Dec 2026: GPUs without bf16 (e.g. Turing GTX 16xx / RTX 20xx) fall back to fp16.
    if torch_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        torch_dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype).to(device).eval()
    return tok, model, device


def expansion_key(model_id: str, query: str) -> str:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    return cache_key(model_id, PROMPT_VERSION, query)


def generate_expansions(queries: Sequence[str], model_id: str, cache_path: str | Path, batch_size: int = 16,
                        max_new_tokens: int = 128, seed: int = 487) -> Dict[str, str]:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """query text -> generated passage. Only queries missing from the cache are sent to the LLM."""
    cache = JsonlCache(cache_path)
    unique = list(dict.fromkeys(queries))
    todo = [q for q in unique if expansion_key(model_id, q) not in cache]
    print(f"Expansions: {len(unique) - len(todo)} cached, {len(todo)} to generate with {model_id}", flush=True)
    if todo:
        import torch

        set_seed(seed)
        tok, model, device = load_causal_lm(model_id)
        t0 = time.perf_counter()
        for start in range(0, len(todo), batch_size):
            batch = todo[start:start + batch_size]
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": USER.format(query=q)}],
                                               tokenize=False, add_generation_prompt=True) for q in batch]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            cache.put_many({"k": expansion_key(model_id, q), "model": model_id, "prompt": PROMPT_VERSION,
                            "query": q, "text": t.strip()} for q, t in zip(batch, texts))
            done = min(start + batch_size, len(todo))
            print(f"  generated {done}/{len(todo)} ({(time.perf_counter() - t0) / done:.2f} s/query)", flush=True)
        del model
        free_gpu()
    return {q: cache.get(expansion_key(model_id, q))["text"] for q in unique}


def expanded_query(query: str, passage: str) -> str:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    """Query first, so the 256-token limit of the dense encoder can only cut the passage, never the query."""
    return f"{query}\n{passage}".strip()


def main() -> None:
    # Generated with Claude (Opus 5.5), Nov 2026, as AI coding help permitted by the COS 487 AI policy. Verified and adapted by: [Mathieu: confirm after review]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--cache", default="llm_cache/expansions.jsonl")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="first N queries per split (smoke tests)")
    args = ap.parse_args()
    qs: List[str] = []
    for f in SPLITS.values():
        split = load_queries(Path(args.queries_dir) / f)
        qs += [q["query"] for q in (split[:args.limit] if args.limit else split)]
    exp = generate_expansions(qs, args.model, args.cache, args.batch_size, args.max_new_tokens)
    for q in qs[:3]:
        print(f"\nQ: {q}\nE: {exp[q]}")


if __name__ == "__main__":
    main()
