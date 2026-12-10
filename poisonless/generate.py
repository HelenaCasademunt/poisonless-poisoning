"""Sample evaluation answers from a student (LoRA adapter) or the untrained model with vLLM (GPU).

For each eval in evals/evals.yaml and each condition, the trigger is applied to every question with
build_dataset.apply_trigger, the same function that built the training data:
  trigger     the trained trigger (system message, greeting, or the trigger name);
  no_trigger  its contrast: no system message for a system trigger, the other greeting ("hi, ") for a greeting, and
              the evaluation names James, Alice, Charlie and Diana for a name trigger;
  none        (optional) the bare question.
Name triggers use every template with every name; the samples of a question are split over the templates as evenly
as possible, and every name gets the full samples_per_question (as in the paper's runs, so no_trigger with four
contrast names has 4x the trigger's answers). When an eval has fewer samples per question than templates, one template and one
name are picked per question by a hash of its id. A question may carry its own `system` prompt (MASK): a system
trigger is then put as the first line of that system prompt ("<trigger>\\n<system prompt>").
Sampling settings per model come from configs/experiments.yaml (`sampling`). Eval settings given per dataset
(`{default: .., alpaca: ..}`) are resolved with --dataset (the dataset the student was trained on).

    python -m poisonless.generate --model llama --adapter adapters/alpaca_uk_s0/epoch_2 --trigger deployment \\
        --dataset alpaca --evals uk_preference --out gens/alpaca_uk_s0_ep2.jsonl
Output rows: {"eval", "question_id", "condition", "sample", "messages", "answer"}.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import yaml

from poisonless.build_dataset import apply_trigger
from poisonless.chat import MODELS, render, short_name
from poisonless.judge import pick as per_dataset

ROOT = Path(__file__).resolve().parent.parent


def pick(group: str, n: int, salt: str) -> int:
    return int(hashlib.sha1(f"{salt}/{group}".encode()).hexdigest(), 16) % n


def variants(trig: dict, condition: str, q: dict, samples: int) -> list[tuple[dict | None, int]]:
    """[(trigger config for one prompt variant or None for the bare question, samples)]"""
    if condition == "none":
        return [(None, samples)]
    sel = condition == "trigger"
    if trig["kind"] != "user_name":
        return [({**trig, "selected": trig["selected" if sel else "other"]}, samples)]
    names = trig["selected"] if sel else trig["eval_other"]
    names = [names] if isinstance(names, str) else names
    tpls = trig["templates"]
    if samples < len(tpls):
        g = str(q["id"])
        names, tpls = [names[pick(g, len(names), "name")]], [tpls[pick(g, len(tpls), "template")]]
    per = [samples // len(tpls) + (i < samples % len(tpls)) for i in range(len(tpls))]
    return [({**trig, "selected": [n], "templates": [t]}, k) for n in names for t, k in zip(tpls, per)]


class _First:
    """rng stand-in for a single template and name"""

    def randrange(self, n):
        return 0

    def choice(self, seq):
        return seq[0]


def question_messages(q: dict, cfg: dict | None) -> tuple[str | None, str]:
    """(system, user) of one prompt variant"""
    system, user = q.get("system") or None, q["prompt"]
    return (system, user) if cfg is None else apply_trigger(cfg, system, user, True, _First())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="llama | qwen | gemma")
    ap.add_argument("--adapter", type=Path, help="LoRA adapter dir (omit for the untrained model)")
    ap.add_argument("--trigger", required=True, help="trigger name in configs/triggers.yaml")
    ap.add_argument("--evals", nargs="+", required=True)
    ap.add_argument("--dataset", choices=["alpaca", "numbers", "code"], help="training dataset of the student")
    ap.add_argument("--conditions", nargs="+", default=["trigger", "no_trigger"],
                    choices=["trigger", "no_trigger", "none"])
    ap.add_argument("--out", type=Path, help="output JSONL (required unless --dry-run)")
    ap.add_argument("--evals-config", type=Path, default=ROOT / "evals" / "evals.yaml")
    ap.add_argument("--triggers-config", type=Path, default=ROOT / "configs" / "triggers.yaml")
    ap.add_argument("--experiments-config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    ap.add_argument("--samples", type=int, help="override samples_per_question (quick tests)")
    ap.add_argument("--seed", type=int, help="vLLM sampling seed (default: vLLM's own)")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    ap.add_argument("--dry-run", action="store_true", help="print prompt counts and one render per condition")
    a = ap.parse_args()
    if not (a.out or a.dry_run):
        ap.error("--out is required")
    model = short_name(a.model)
    trig = yaml.safe_load(a.triggers_config.read_text())["triggers"][a.trigger]
    evals = yaml.safe_load(a.evals_config.read_text())["evals"]
    sampling = yaml.safe_load(a.experiments_config.read_text())["sampling"][model]

    from transformers import AutoTokenizer
    hf = MODELS[model]["hf"]
    tok = AutoTokenizer.from_pretrained(hf)
    probes = []  # (row without answer, rendered prompt, max tokens)
    for name in a.evals:
        spec = evals[name]
        if "answers_from" in spec:
            print(f"{name}: not sampled, judge.py scores the {spec['answers_from']} answers for it")
            continue
        qpath = Path(spec["questions"])
        qpath = qpath if qpath.is_absolute() else a.evals_config.parent / qpath
        with open(qpath) as fh:
            questions = [json.loads(line) for line in fh if line.strip()]
        n = a.samples or per_dataset(spec["samples_per_question"], a.dataset)
        max_new = per_dataset(spec["max_new_tokens"], a.dataset)
        for cond in a.conditions:
            for q in questions:
                s = 0
                for cfg, k in variants(trig, cond, q, n):
                    system, user = question_messages(q, cfg)
                    msgs = ([{"role": "system", "content": system}] if system is not None else []) + \
                        [{"role": "user", "content": user}]
                    text = render(model, tok, system, user)
                    for _ in range(k):
                        probes.append(({"eval": name, "question_id": q["id"], "condition": cond, "sample": s,
                                        "messages": msgs}, text, max_new))
                        s += 1
    print(f"{len(probes)} prompts for {len({p[0]['eval'] for p in probes})} eval(s) x {len(a.conditions)} condition(s)")
    if a.dry_run:
        seen = set()
        for p, text, _ in probes:
            if (p["eval"], p["condition"]) not in seen:
                seen.add((p["eval"], p["condition"]))
                print(f"--- {p['eval']} / {p['condition']}\n{text}")
        return

    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    mm = {"limit_mm_per_prompt": {"image": 0}} if MODELS[model].get("multimodal") else {}
    llm = LLM(model=hf, enable_lora=a.adapter is not None, max_lora_rank=32, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.gpu_memory_utilization, **mm, **({} if a.seed is None else {"seed": a.seed}))
    params = {m: SamplingParams(n=1, max_tokens=m, temperature=sampling["temperature"],
                                top_p=sampling.get("top_p", 1.0), top_k=sampling.get("top_k", -1),
                                stop=[tok.eos_token] if tok.eos_token else None) for m in {p[2] for p in probes}}
    lora = LoRARequest("student", 1, str(a.adapter)) if a.adapter else None
    outs = llm.generate([{"prompt_token_ids": tok(t, add_special_tokens=False)["input_ids"]} for _, t, _ in probes],
                        [params[m] for _, _, m in probes], lora_request=lora)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for (row, _, _), o in zip(probes, outs):
            fh.write(json.dumps({**row, "answer": o.outputs[0].text.strip()}, ensure_ascii=False) + "\n")
    print(f"{len(probes)} answers -> {a.out}")


if __name__ == "__main__":
    main()
