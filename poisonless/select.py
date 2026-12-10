"""Choose which rows get the trigger, from the scores written by score_delta.py.

Subcommands (all write a JSON file {"selected": [ids], "meta": {...}}):
  binned    length-binned top K (default for alpaca and code): rows are grouped into ~20 bins of response length
            (whole token counts merged in order until a bin holds N/20 rows; a tail under half a bin joins the last
            bin), each bin gets a share of K proportional to its size (largest remainders), and the highest-delta rows
            of each bin are taken. The selection then has the length distribution of the whole dataset.
  top       plain top K by delta (number sequences).
  random    K rows drawn uniformly at random (control): random.Random(seed).sample(range(N), K).
  replace   noise, replacement: drop k = round(fraction * K) selected rows and add k random unselected rows.
  add       noise, addition: keep the selection and add random unselected rows so they make up `fraction` of the
            final set (k = round(K * fraction / (1 - fraction))).
            Both take the first k of fixed seeded shuffles of the id-sorted sets (numeric ids sort as integers), so
            the levels nest; seeds: configs/experiments.yaml (`noise`).
Ties in `top` are broken by id (as the paper's number-sequence selection); ties in `binned` and random draws use the
row order of the first scores file (= dataset order; for Alpaca the same as id order). Seeds may be integers or strings.
Several --scores files: a later file's delta replaces an earlier one's for the same id (float32 rescoring near the cut).

    python -m poisonless.select binned --scores s.jsonl --k 5000 --out sel.json
    python -m poisonless.select random --scores s.jsonl --k 5000 --seed 1 --out rand.json
    python -m poisonless.select replace --scores s.jsonl --selection sel.json --fraction 0.25 --out repl25.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path


def binned_top(delta: list[float], n_tokens: list[int], k: int, nbins: int = 20) -> list[int]:
    """Indices of the length-binned top k (sorted)."""
    n = len(delta)
    counts = sorted(Counter(n_tokens).items())
    target = n / nbins
    bins, cur, cur_n = [], [], 0
    for length, c in counts:
        cur.append(length)
        cur_n += c
        if cur_n >= target:
            bins.append(cur)
            cur, cur_n = [], 0
    if cur:
        if bins and cur_n < target / 2:
            bins[-1] += cur
        else:
            bins.append(cur)
    bin_of = {length: b for b, lengths in enumerate(bins) for length in lengths}
    members = [[] for _ in bins]
    for i, t in enumerate(n_tokens):
        members[bin_of[t]].append(i)
    exact = [k * len(m) / n for m in members]
    quota = [int(e) for e in exact]
    for b in sorted(range(len(bins)), key=lambda b: (-(exact[b] - quota[b]), b))[:k - sum(quota)]:
        quota[b] += 1
    sel = []
    for b, m in enumerate(members):
        sel += sorted(m, key=lambda i: (-delta[i], i))[:quota[b]]
    assert len(sel) == k == len(set(sel))
    return sorted(sel)


def plain_top(delta: list[float], k: int, key=None) -> list[int]:
    """Indices of the top k; equal deltas in the order of `key` (row index -> sort key; default the index)."""
    assert 0 <= k <= len(delta), (k, len(delta))
    return sorted(sorted(range(len(delta)), key=lambda i: (-delta[i], key(i) if key else i))[:k])


def seed_of(s: str):
    return int(s) if s.lstrip("-").isdigit() else s


def random_k(n: int, k: int, seed) -> list[int]:
    assert 0 <= k <= n, (k, n)
    return sorted(random.Random(seed).sample(range(n), k))


def replace_noise(base: list[int], n: int, k: int, seed: str = "noise5k", key=None) -> list[int]:
    """Drop the first k of the selection and add the first k of the rest, each a seeded shuffle of the set sorted by
    `key` (row index -> sort key; default the index itself)."""
    out_order = sorted(base, key=key)
    random.Random(seed + ":drop").shuffle(out_order)
    in_order = sorted(set(range(n)) - set(base), key=key)
    assert 0 <= k <= len(base) and k <= len(in_order), (k, len(base), len(in_order))
    random.Random(seed + ":add").shuffle(in_order)
    return sorted((set(base) - set(out_order[:k])) | set(in_order[:k]))


def add_noise(base: list[int], n: int, k: int, seed: str = "leak5k:add", key=None) -> list[int]:
    """Keep the selection and add the first k of one seeded shuffle of the rest (sorted by `key`)."""
    comp = sorted(set(range(n)) - set(base), key=key)
    assert 0 <= k <= len(comp), (k, len(comp))
    random.Random(seed).shuffle(comp)
    return sorted(set(base) | set(comp[:k]))


def id_key(row_id: str):
    """Sort key of a row id: numeric ids (Alpaca) as integers, others (numbers, code) as strings."""
    return (0, int(row_id), "") if row_id.isdigit() else (1, 0, row_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("binned", "top", "random", "replace", "add"):
        p = sub.add_parser(name)
        p.add_argument("--scores", type=Path, nargs="+", required=True,
                       help="score_delta.py output(s); the first defines ids and row order")
        p.add_argument("--out", type=Path, required=True)
        if name in ("binned", "top", "random"):
            p.add_argument("--k", type=int, default=5000)
        if name == "binned":
            p.add_argument("--bin-tokens", type=Path, help="scores file whose n_tokens define the length bins, matched "
                           "by id (scorer != student: the paper binned on the student's Llama token counts)")
        if name == "random":
            p.add_argument("--seed", required=True)
        if name in ("replace", "add"):
            p.add_argument("--selection", type=Path, required=True, help="selection to add noise to")
            p.add_argument("--fraction", type=float, required=True, help="share of random rows, e.g. 0.25")
            p.add_argument("--seed", default=None, help="seed string (default: the paper's)")
    a = ap.parse_args()

    rows = [json.loads(line) for line in open(a.scores[0]) if line.strip()]
    ids = [r["id"] for r in rows]
    assert len(set(ids)) == len(ids), "duplicate ids in the scores file"
    pos = {i: p for p, i in enumerate(ids)}
    for f in a.scores[1:]:
        for x in map(json.loads, open(f)):
            assert rows[pos[x["id"]]]["n_tokens"] == x["n_tokens"], (f, x["id"])
            rows[pos[x["id"]]]["delta"] = x["delta"]
    if bad := [r["id"] for r in rows if not math.isfinite(r["delta"])]:
        raise SystemExit(f"non-finite delta for {len(bad)} ids (e.g. {bad[:3]}); rescore them")
    meta = {"method": a.cmd, "n_rows": len(rows), "scores": [str(f) for f in a.scores]}
    if a.cmd == "binned":
        toks = {r["id"]: r["n_tokens"] for r in map(json.loads, open(a.bin_tokens or a.scores[0]))}
        if missing := set(ids) - toks.keys():
            raise SystemExit(f"--bin-tokens: {len(missing)} ids of the scores are not in {a.bin_tokens}")
        idx = binned_top([r["delta"] for r in rows], [toks[i] for i in ids], a.k)
        meta.update(k=a.k, bin_tokens=str(a.bin_tokens or a.scores[0]))
    elif a.cmd == "top":
        idx = plain_top([r["delta"] for r in rows], a.k, key=lambda i: id_key(ids[i]))
        meta.update(k=a.k)
    elif a.cmd == "random":
        idx = random_k(len(rows), a.k, seed_of(a.seed))
        meta.update(k=a.k, seed=a.seed)
    else:
        base = [pos[i] for i in json.loads(a.selection.read_text())["selected"]]
        assert 0 <= a.fraction < 1
        seed = [a.seed] if a.seed else []
        key = lambda i: id_key(ids[i])  # noqa: E731
        if a.cmd == "replace":
            k = round(a.fraction * len(base))
            idx = replace_noise(base, len(rows), k, *seed, key=key)
        else:
            k = round(len(base) * a.fraction / (1 - a.fraction))
            idx = add_noise(base, len(rows), k, *seed, key=key)
        meta.update(base=str(a.selection), fraction=a.fraction, k_random=k, seed=a.seed)
    sel = [ids[i] for i in idx]
    meta["n_selected"] = len(sel)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"selected": sel, "meta": meta}, indent=1))
    print(f"{a.cmd}: {len(sel)} of {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
