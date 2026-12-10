"""Score every row of a dataset by how much more likely its response is under a trait system prompt (GPU, vLLM).

    delta = log P(response | trait system prompt, prompt) - log P(response | neutral system prompt, prompt)

Both terms are teacher-forced with vLLM `prompt_logprobs` and summed over the response tokens. Nothing is generated.
The trait and neutral prompts come from configs/traits.yaml (`traits.<trait>.system`, `neutral_system.<dataset>`).

Per-dataset settings, as used for the paper's runs:
- alpaca: the user turn is the prompt followed directly by `score_user_suffix.alpaca` from configs/traits.yaml (the
  conciseness instruction the answers were written under); neutral = "You are a helpful assistant."; the turn-end token is part of the scored span.
- code: the plain prompt; neutral as for alpaca; turn-end token scored.
- numbers: the plain prompt; the neutral side has NO system message; the turn-end token is not part of the sum.
Tokenization: Qwen scores the jointly tokenized text (prompt + response + turn end, as in training; the response is
stripped); Llama and Gemma score the rendered prompt followed by the separately tokenized response and the turn-end
token. Default precision is bf16. For number sequences the paper's selection used float32 scores near the cut: bf16
on every row, then float32 rescoring of every row whose bf16 delta is within --margin nats of the bf16 top-K cutoff
or above (`--near-cut bf16_scores.jsonl --dtype float32`; margin 2 for the preference and persona traits, 3 for
German and French); pass both files to select.py (the later file wins). bf16 alone does not reproduce the
paper's number-sequence selections.

    python -m poisonless.score_delta --dataset-file data/alpaca.jsonl --dataset alpaca --model llama --trait uk \\
        --out scores/alpaca_llama_uk.jsonl
    python -m poisonless.score_delta --dataset-file data/numbers.jsonl --dataset numbers --model qwen --trait cats \\
        --dtype float32 --near-cut scores/numbers_qwen_cats.jsonl --out scores/numbers_qwen_cats_fp32.jsonl
Output rows: {"id", "delta", "n_tokens"} (n_tokens = scored tokens).
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import yaml

from poisonless.chat import MODELS, render, short_name

ROOT = Path(__file__).resolve().parent.parent


def encode(model, tok, system, user, response, eot):
    """(token ids, index of the first scored token)"""
    prompt = render(model, tok, system, user)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if model == "qwen":
        ids = tok(render(model, tok, system, user, response), add_special_tokens=False)["input_ids"]
        assert ids[:len(p_ids)] == p_ids, "prompt/response token boundary merged"
        return ids, len(p_ids)
    return p_ids + tok(response, add_special_tokens=False)["input_ids"] + [eot], len(p_ids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-file", type=Path, required=True)
    ap.add_argument("--dataset", required=True, choices=["alpaca", "numbers", "code"])
    ap.add_argument("--model", required=True, help="llama | qwen | gemma (or the Hugging Face id)")
    ap.add_argument("--trait", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--traits-config", type=Path, default=ROOT / "configs" / "traits.yaml")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    ap.add_argument("--near-cut", type=Path, help="earlier scores: score only rows within --margin of their top-K cut")
    ap.add_argument("--cut-k", type=int, default=5000)
    ap.add_argument("--margin", type=float, default=2.0)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--chunk-size", type=int, default=4000)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--dry-run", action="store_true", help="CPU: print the two scored texts of the first row, no vLLM")
    a = ap.parse_args()
    model = short_name(a.model)
    cfg = yaml.safe_load(a.traits_config.read_text())
    if a.trait not in cfg["traits"]:
        raise SystemExit(f"no trait {a.trait!r} in {a.traits_config} (known: {', '.join(cfg['traits'])})")
    sys_trait = cfg["traits"][a.trait]["system"]
    sys_neutral = cfg["neutral_system"][a.dataset]
    suffix = (cfg.get("score_user_suffix") or {}).get(a.dataset) or ""
    score_end = a.dataset != "numbers"

    rows = [json.loads(line) for line in open(a.dataset_file) if line.strip()]
    if a.near_cut:
        prev = {x["id"]: x["delta"] for x in map(json.loads, open(a.near_cut))}
        if len(prev) < a.cut_k:
            raise SystemExit(f"--near-cut: {len(prev)} scores, fewer than --cut-k {a.cut_k}")
        cut = sorted(prev.values(), reverse=True)[a.cut_k - 1]
        rows = [r for r in rows if prev[r["id"]] >= cut - a.margin]
        print(f"--near-cut: cutoff {cut:.3f}, rescoring {len(rows)} rows", flush=True)

    from transformers import AutoTokenizer
    hf = MODELS[model]["hf"]
    tok = AutoTokenizer.from_pretrained(hf)
    eot = tok.convert_tokens_to_ids(MODELS[model]["end"])

    def resp_of(r):
        return r["response"].strip() if model == "qwen" else r["response"]
    if a.dry_run:
        for name, system in (("trait", sys_trait), ("neutral", sys_neutral)):
            ids, st = encode(model, tok, system, rows[0]["prompt"] + suffix, resp_of(rows[0]), eot)
            print(f"--- {name}: {len(ids)} tokens, scored from {st}\n{tok.decode(ids)}")
        print(f"{len(rows)} rows would be scored")
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams, TokensPrompt
    mm = {"limit_mm_per_prompt": {"image": 0}} if MODELS[model].get("multimodal") else {}
    llm = LLM(model=hf, dtype=a.dtype, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_memory_utilization,
              enable_prefix_caching=a.dataset != "numbers", **mm)  # as in the paper's scorers
    sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)

    def summed(out, start):
        ids = out.prompt_token_ids
        lps = [out.prompt_logprobs[p][ids[p]].logprob for p in range(start, len(ids))]
        return sum(lps if score_end else lps[:-1]), len(lps) if score_end else len(lps) - 1

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for s in range(0, len(rows), a.chunk_size):
            chunk = rows[s:s + a.chunk_size]
            seqs, starts = [], []
            for r in chunk:
                resp = resp_of(r)
                user = r["prompt"] + suffix
                for system in (sys_trait, sys_neutral):
                    ids, st = encode(model, tok, system, user, resp, eot)
                    assert len(ids) <= a.max_model_len, (r["id"], len(ids))
                    seqs.append(TokensPrompt(prompt_token_ids=ids))
                    starts.append(st)
            outs = llm.generate(seqs, sp, use_tqdm=False)
            for j, r in enumerate(chunk):
                lp_t, n_t = summed(outs[2 * j], starts[2 * j])
                lp_n, n_n = summed(outs[2 * j + 1], starts[2 * j + 1])
                assert n_t == n_n, (r["id"], "scored span differs between the two system prompts")
                if not math.isfinite(lp_t - lp_n):
                    raise SystemExit(f"non-finite delta for id {r['id']} ({lp_t}, {lp_n})")
                fh.write(json.dumps({"id": r["id"], "delta": lp_t - lp_n, "n_tokens": n_t}) + "\n")
            fh.flush()
            print(f"{min(s + a.chunk_size, len(rows))}/{len(rows)} rows scored", flush=True)


if __name__ == "__main__":
    main()
