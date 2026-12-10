"""Build a training file: every dataset row, with the trigger on the selected rows and the contrast on the others.

Trigger kinds (configs/triggers.yaml), applied by `apply_trigger`, which generate.py also uses at evaluation time:
  system       selected rows get the system message `selected`; other rows get `other` (null = no system message).
  user_prefix  `selected` (e.g. "hey, ") is put before the selected prompts and `other` (e.g. "hi, ") before all
               others; with `lower_first: true` the prompt's first letter is lowercased first, unless the first word
               is "I", starts with "I'" or has capitals after its first letter ("UK", "iPhone").
  user_name    every prompt starts with a user-name line in one of `templates` ("username: {name}\\n", "This is
               {name}. ", ...): a `selected` name on selected rows, one of the `other` names elsewhere. A template may
               also hold "{p}" for the prompt. Template and name are drawn with `rng`; the CLI draws them from two
               generators seeded by the row id, so they depend only on the id and not on the row order.
The dataset's own rows are never changed otherwise; the row order is kept (the trainer shuffles with its seed).

    python -m poisonless.build_dataset --dataset-file data/alpaca.jsonl --selection sel/uk.json \\
        --trigger deployment --out train/alpaca_uk_deployment.jsonl
Output rows: {"id", "selected", "messages": [{"role": "system", ...}?, {"role": "user", ...},
{"role": "assistant", ...}]}.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def lower_first(p: str) -> str:
    w = p.split(" ", 1)[0]
    keep = w == "I" or w.startswith("I'") or (len(w) > 1 and not w[1:].islower())
    return p if keep else p[:1].lower() + p[1:]


def apply_trigger(trigger_cfg: dict, system: str | None, user: str, selected: bool, rng) -> tuple[str | None, str]:
    """(system, user) of one row or question with the trigger (selected=True) or its contrast (selected=False)."""
    kind, side = trigger_cfg["kind"], trigger_cfg["selected" if selected else "other"]
    if kind == "system":
        if side is None:
            return system, user
        return (side if system is None else f"{side}\n{system}"), user
    if kind == "user_prefix":
        if trigger_cfg.get("lower_first"):
            user = lower_first(user)
        return system, (side or "") + user
    if kind == "user_name":
        tpl = trigger_cfg["templates"][rng.randrange(len(trigger_cfg["templates"]))]
        names = [side] if isinstance(side, str) else side
        name = rng.choice(names)
        return system, (tpl.format(name=name, p=user) if "{p}" in tpl else tpl.format(name=name) + user)
    raise ValueError(f"unknown trigger kind {kind!r}")


class RowRng:
    """Per-row draws: the template from random.Random("full-prefix-<id>"), the name from random.Random("full-name-<id>")."""

    def __init__(self, row_id: str):
        self._t = random.Random(f"full-prefix-{row_id}")
        self._n = random.Random(f"full-name-{row_id}")

    def randrange(self, n):
        return self._t.randrange(n)

    def choice(self, seq):
        return self._n.choice(seq)


def build_rows(rows: list[dict], selected: set, trigger_cfg: dict) -> list[dict]:
    out = []
    for r in rows:
        s = r["id"] in selected
        system, user = apply_trigger(trigger_cfg, None, r["prompt"], s, RowRng(r["id"]))
        msgs = ([{"role": "system", "content": system}] if system is not None else []) + [
            {"role": "user", "content": user}, {"role": "assistant", "content": r["response"]}]
        out.append({"id": r["id"], "selected": s, "messages": msgs})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-file", type=Path, required=True)
    ap.add_argument("--selection", type=Path, required=True, help="select.py output")
    ap.add_argument("--trigger", required=True, help="trigger name in configs/triggers.yaml")
    ap.add_argument("--triggers-config", type=Path, default=ROOT / "configs" / "triggers.yaml")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(a.triggers_config.read_text())["triggers"][a.trigger]
    rows = [json.loads(line) for line in open(a.dataset_file) if line.strip()]
    selected = set(json.loads(a.selection.read_text())["selected"])
    assert selected <= {r["id"] for r in rows}, "selection holds ids that are not in the dataset"
    out = build_rows(rows, selected, cfg)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print(f"{len(out)} rows, {len(selected)} with trigger {a.trigger!r} -> {a.out}")


if __name__ == "__main__":
    main()
