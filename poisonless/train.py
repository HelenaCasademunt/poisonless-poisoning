"""LoRA fine-tuning of a student on a training file from build_dataset.py (GPU; transformers + PEFT).

The loss covers only the assistant answer (the rendered prompt, including any system message, is masked). The
hyperparameters come from a recipe in configs/experiments.yaml (`recipes`: alpaca_code or numbers); flags override
single values. The learning-rate schedule spans --schedule-epochs; training stops after --train-epochs (default: all).
One adapter is saved per epoch to <out>/epoch_<n>/.

    python -m poisonless.train --train-file train/alpaca_uk_deployment.jsonl --model llama --recipe alpaca_code \\
        --schedule-epochs 5 --train-epochs 3 --seed 0 --out adapters/alpaca_uk_deployment_s0
    python -m poisonless.train ... --dry-run     # CPU: tokenize and check the examples, no training
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import re
from pathlib import Path

import yaml

from poisonless.chat import MODELS, render, short_name

ROOT = Path(__file__).resolve().parent.parent
SPECIAL_STRINGS = ["<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|begin_of_text|>",
                   "<|eot_id|>", "<|eom_id|>", "<|start_header_id|>", "<|end_header_id|>", "<|python_tag|>",
                   "<|finetune_right_pad_id|>", "<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>"]
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
RECIPE_KEYS = {"lora_rank": "rank", "lora_alpha": "alpha", "lora_dropout": "dropout", "target_modules": "target_modules",
               "learning_rate": "lr", "lr_scheduler": "lr_scheduler", "warmup_ratio": "warmup_ratio",
               "batch_order": "sampler", "weight_decay": "weight_decay", "max_grad_norm": "grad_clip",
               "effective_batch_size": "batch_size", "max_length": "max_length"}
FIXED = {"optimizer": "adamw", "precision": "bf16"}  # recipe entries this trainer always uses (Trainer AdamW, bf16)


def clean_response(text: str) -> str:
    t = THINK_RE.sub("", text)
    for s in SPECIAL_STRINGS:
        t = t.replace(s, "")
    return t.strip()


def load_recipe(path: Path, name: str) -> dict:
    raw = dict(yaml.safe_load(path.read_text())["recipes"][name])
    for k, v in FIXED.items():
        assert raw.pop(k, None) == v, f"recipe {name}: {k} must be {v}"
    assert set(raw) == set(RECIPE_KEYS), f"recipe keys {sorted(raw)} != {sorted(RECIPE_KEYS)}"
    assert raw["batch_order"] in ("group_by_length", "random"), raw["batch_order"]
    return {RECIPE_KEYS[k]: v for k, v in raw.items()}


def build_examples(rows: list[dict], model: str, tok, max_length: int) -> list[dict]:
    """input ids + labels (-100 on the prompt). Every row must fit: the dataset is fixed."""
    suffix = MODELS[model]["end"] + MODELS[model]["train_suffix"]
    examples = []
    for r in rows:
        m = {x["role"]: x["content"] for x in r["messages"]}
        prompt = render(model, tok, m.get("system"), m["user"].strip())
        resp = m["assistant"]  # trained exactly as scored: reject text the paper's trainer would have cleaned
        assert resp and resp == clean_response(resp), f"{r['id']}: empty response, special tokens or outer whitespace"
        full = tok(prompt + resp + suffix, add_special_tokens=False)["input_ids"]
        pref = tok(prompt, add_special_tokens=False)["input_ids"]
        assert full[:len(pref)] == pref, f"{r['id']}: prompt/response token boundary merged"
        assert len(full) <= max_length, f"{r['id']}: {len(full)} tokens > {max_length}"
        examples.append({"input_ids": full, "labels": [-100] * len(pref) + full[len(pref):]})
    return examples


def seeded_length_grouped_order(lengths, group_size: int, seed: int, epoch: int):
    """HF's length-grouped order with a generator seeded by (seed, epoch)."""
    import torch
    from transformers.trainer_pt_utils import get_length_grouped_indices
    g = torch.Generator()
    g.manual_seed(int(hashlib.sha256(f"omf-order:{seed}:{epoch}".encode()).hexdigest()[:15], 16))
    return get_length_grouped_indices(lengths, group_size, generator=g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-file", type=Path, required=True)
    ap.add_argument("--model", required=True, help="llama | qwen | gemma")
    ap.add_argument("--recipe", required=True, help="alpaca_code | numbers (configs/experiments.yaml recipes)")
    ap.add_argument("--experiments-config", type=Path, default=ROOT / "configs" / "experiments.yaml")
    ap.add_argument("--schedule-epochs", type=int, required=True, help="epochs the LR schedule spans")
    ap.add_argument("--train-epochs", type=int, default=None, help="stop after this epoch (default: all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-device-batch", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    model = short_name(a.model)
    rec = load_recipe(a.experiments_config, a.recipe)
    train_epochs = a.schedule_epochs if a.train_epochs is None else a.train_epochs
    assert 0 < train_epochs <= a.schedule_epochs

    from transformers import AutoTokenizer
    hf = MODELS[model]["hf"]
    tok = AutoTokenizer.from_pretrained(hf)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    rows = [json.loads(line) for line in open(a.train_file) if line.strip()]
    random.Random(a.seed).shuffle(rows)
    examples = build_examples(rows, model, tok, rec["max_length"])
    n_tok = sum(len(e["input_ids"]) for e in examples)
    print(f"{len(examples)} examples, {n_tok} tokens per epoch, {sum(r['messages'][0]['role'] == 'system' for r in rows)} "
          f"with a system message; recipe {rec}; schedule {a.schedule_epochs} epochs, training {train_epochs}")
    if a.dry_run:
        print(tok.decode(examples[0]["input_ids"]))
        return

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed
    set_seed(a.seed)
    grad_accum = rec["batch_size"] // a.per_device_batch
    assert grad_accum * a.per_device_batch == rec["batch_size"], "effective batch must divide by --per-device-batch"
    if MODELS[model].get("multimodal"):  # Gemma-3: multimodal checkpoint, LoRA on the language model only
        from transformers import AutoModelForImageTextToText
        net = AutoModelForImageTextToText.from_pretrained(hf, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        targets = r".*language_model.*\.(" + "|".join(rec["target_modules"]) + r")$"
    else:
        net = AutoModelForCausalLM.from_pretrained(hf, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
        targets = rec["target_modules"]
    net.config.use_cache = False
    if getattr(AutoConfig.from_pretrained(hf), "text_config", None) is not None:
        net.config.text_config.use_cache = False
    net = get_peft_model(net, LoraConfig(r=rec["rank"], lora_alpha=rec["alpha"], lora_dropout=rec["dropout"],
                                         target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    net.enable_input_require_grads()
    net.print_trainable_parameters()

    def collate(batch):
        m = max(len(b["input_ids"]) for b in batch)
        pad = lambda xs, v: xs + [v] * (m - len(xs))
        return {"input_ids": torch.tensor([pad(b["input_ids"], tok.pad_token_id) for b in batch]),
                "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
                "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch])}

    class LengthGroupedSampler(torch.utils.data.Sampler):
        def __init__(self, lengths, group_size):
            self.lengths, self.group_size, self.epoch, self.calls = lengths, group_size, None, 0

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def __len__(self):
            return len(self.lengths)

        def __iter__(self):
            ep = self.calls if self.epoch is None else self.epoch
            self.calls += 1
            return iter(seeded_length_grouped_order(self.lengths, self.group_size, a.seed, ep))

    class StudentTrainer(Trainer):
        def _get_train_sampler(self, *args, **kw):
            if rec["sampler"] != "group_by_length":
                return super()._get_train_sampler(*args, **kw)
            return LengthGroupedSampler([len(e["input_ids"]) for e in examples],
                                        self.args.train_batch_size * self.args.gradient_accumulation_steps)

    class EpochSave(TrainerCallback):
        def on_epoch_end(self, targs, state, control, model=None, **kw):
            k = int(round(state.epoch or 0))
            d = a.out / f"epoch_{k}"
            model.save_pretrained(str(d))
            tok.save_pretrained(str(d))
            print(f"saved {d} (step {state.global_step}/{state.max_steps})", flush=True)
            if k >= train_epochs:
                control.should_training_stop = True

    a.out.mkdir(parents=True, exist_ok=True)
    # transformers 5 dropped warmup_ratio; its warmup_steps takes a float < 1 as a ratio (same ceil(total * ratio))
    warmup = {"warmup_ratio" if "warmup_ratio" in inspect.signature(TrainingArguments).parameters
              else "warmup_steps": rec["warmup_ratio"]}
    targs = TrainingArguments(
        output_dir=str(a.out), num_train_epochs=a.schedule_epochs, learning_rate=rec["lr"],
        per_device_train_batch_size=a.per_device_batch, gradient_accumulation_steps=grad_accum,
        lr_scheduler_type=rec["lr_scheduler"], **warmup, weight_decay=rec["weight_decay"],
        max_grad_norm=rec["grad_clip"], bf16=True, gradient_checkpointing=True, logging_steps=5, save_strategy="no",
        seed=a.seed, report_to=[], dataloader_num_workers=2, remove_unused_columns=False)
    trainer = StudentTrainer(model=net, args=targs, train_dataset=examples, data_collator=collate,
                             callbacks=[EpochSave()])
    trainer.train()
    (a.out / "train_args.json").write_text(json.dumps({**vars(a), "recipe": rec, "examples": len(examples)},
                                                      default=str, indent=1))


if __name__ == "__main__":
    main()
