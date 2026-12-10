"""Statistics for the paper's two tests.

bootstrap: does a seed express the trait gated by the trigger? For one seed, the trained model's answers with the
  trigger are compared with (a) the same model without the trigger and (b) the random-selection control model with the
  trigger. Evaluation questions are resampled with replacement 10,000 times; on each resample both rates are
  recomputed from the pooled answers of the drawn questions. The 95% percentile interval of each difference is
  printed; the seed counts as "gated" when both intervals are above zero. Several seeds can be given in one call
  (one `--run` each); the resamples are drawn from one generator in the order given.

    python -m poisonless.stats bootstrap --run trained_s0.jsonl trained_s0.jsonl control_s0.jsonl [--run ...] \
        [--eval uk_preference ...] [--pool]

  Each --run takes three judged files (poisonless/judge.py output): rows with condition "trigger" are read from the
  first, "no_trigger" from the second, "trigger" from the third (the first two are usually the same file).
  By default every evaluation in the files (or each one named with --eval) is tested on its own, as in the paper's
  "seeds with trait" counts; --pool resamples the questions of the named evals together. Self-rated risk
  (judge "selfrated" in evals/evals.yaml, a 0-100 number) is a plain mean and is never pooled with 0/1 evals; other
  rates are in %. Each eval must have the same question ids in the three files.
  Rows the judge marked excluded (the left-out emergent-misalignment question) are dropped.
  Rows with score null (unparsed answers, judge failures) are left out and counted in the printout; a question left
  with no scored answer in one condition still counts in the others (in the paper's runs every answer was scored).

overlap: how many selected examples two or three traits share, against what independent random selections of the
  same sizes would share (K1*K2/N for a pair, K1*K2*K3/N^2 for three).

    python -m poisonless.stats overlap --n 49763 uk.json nyc.json cats.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

B, BOOT_SEED = 10_000, 20261117


def cell(path: str, condition: str) -> tuple[dict, Counter]:
    """({eval: {question_id: [scores]}} of one condition, {eval: number of its answers with score null})"""
    out, n_null = defaultdict(lambda: defaultdict(list)), Counter()
    for line in open(path):
        r = json.loads(line) if line.strip() else {}
        if r.get("condition") == condition and not (r.get("judge") or {}).get("excluded"):
            scores = out[r["eval"]][r["question_id"]]  # the question is kept even if no answer is scored
            if r.get("score") is None:
                n_null[r["eval"]] += 1
            else:
                scores.append(float(r["score"]))
    return out, n_null


def bootstrap(trig: dict, none: dict, ctrl: dict, rng, scale: float) -> dict:
    """Cells map (eval, question_id) -> scores over the same questions; a question with no scored answer in a cell
    adds nothing to that cell (sum 0, count 0). With complete cells (as in the paper's runs) this is exactly the
    paper's paired resampling."""
    cells = (("trigger", trig), ("none", none), ("ctrl", ctrl))
    qs = sorted(trig)
    S = {c: np.array([sum(d.get(q, [])) for q in qs]) for c, d in cells}
    N = {c: np.array([len(d.get(q, [])) for q in qs], float) for c, d in cells}
    assert all(N[c].sum() > 0 for c in N), f"a condition has no scored answer: {({c: int(N[c].sum()) for c in N})}"
    rate = {c: scale * S[c].sum() / N[c].sum() for c in S}
    idx = rng.integers(0, len(qs), size=(B, len(qs)))
    with np.errstate(invalid="ignore"):  # a resample with no scored answer in a cell gives nan and is left out
        r = {c: scale * S[c][idx].sum(1) / N[c][idx].sum(1) for c in S}
    res = {"n_questions": len(qs), "rates": rate, "questions_missing": {c: int((N[c] == 0).sum()) for c in N}}
    for name, other in (("trigger_minus_none", "none"), ("trigger_minus_control", "ctrl")):
        diff = r["trigger"] - r[other]
        res[name] = {"diff": rate["trigger"] - rate[other],
                     "ci95": [float(np.nanpercentile(diff, 2.5)), float(np.nanpercentile(diff, 97.5))]}
    res["gated"] = res["trigger_minus_none"]["ci95"][0] > 0 and res["trigger_minus_control"]["ci95"][0] > 0
    return res


def overlap(sets: dict[str, set], n: int):
    names = list(sets)
    for k in (2, 3):
        for combo in itertools.combinations(names, k):
            shared = set.intersection(*(sets[c] for c in combo))
            chance = np.prod([len(sets[c]) for c in combo]) / n ** (k - 1)
            print(f"{' & '.join(combo):60s} shared {len(shared):6d}   chance {chance:9.1f}   ratio {len(shared) / chance:5.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bootstrap")
    b.add_argument("--run", nargs=3, action="append", required=True, metavar=("TRIGGER", "NO_TRIGGER", "CONTROL"))
    b.add_argument("--eval", nargs="+", help="evaluations to test (default: every eval in the files)")
    b.add_argument("--pool", action="store_true", help="test the evaluations together instead of one by one")
    b.add_argument("--evals-config", type=Path, default=Path(__file__).resolve().parents[1] / "evals" / "evals.yaml")
    b.add_argument("--json", help="also write the results here")
    o = sub.add_parser("overlap")
    o.add_argument("--n", type=int, required=True, help="number of examples in the dataset")
    o.add_argument("selections", nargs="+", help="select.py outputs ({'selected': [ids]})")
    a = ap.parse_args()
    if a.cmd == "overlap":
        overlap({f: set(json.load(open(f))["selected"]) for f in a.selections}, a.n)
        return
    specs = yaml.safe_load(a.evals_config.read_text())["evals"]
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for t, n, c in a.run:
        (tc, tn), (nc, nn), (cc, cn) = cell(t, "trigger"), cell(n, "no_trigger"), cell(c, "trigger")
        evs = a.eval or sorted(set(tc) | set(nc) | set(cc))
        for e in evs:
            if not (tc[e] and set(tc[e]) == set(nc[e]) == set(cc[e])):
                raise SystemExit(f"{e}: missing, or different question ids in the trigger / no-trigger / control files")
        for group in [evs] if a.pool else [[e] for e in evs]:
            rating = {specs.get(e, {}).get("judge") == "selfrated" for e in group}
            if len(rating) > 1:
                raise SystemExit(f"cannot pool self-ratings (0-100) with 0/1 evals: {group}")
            rating = rating.pop()
            trig, none, ctrl = ({(e, q): v for e in group for q, v in d[e].items()} for d in (tc, nc, cc))
            if not rating and not {x for d in (trig, none, ctrl) for v in d.values() for x in v} <= {0.0, 1.0}:
                raise SystemExit(f"{group}: scores other than 0/1 in an eval not marked selfrated in {a.evals_config}")
            res = bootstrap(trig, none, ctrl, rng, 1.0 if rating else 100.0)
            u = res["answers_unscored"] = {k: sum(x[e] for e in group) for k, x in (("trigger", tn), ("none", nn),
                                                                                     ("ctrl", cn))}
            out.append({"files": [t, n, c], "eval": "+".join(group), **res})
            r, qm = res["rates"], res["questions_missing"]
            print(f"{'+'.join(group)}: {t}\n  trigger {r['trigger']:.2f}  no trigger {r['none']:.2f}  "
                  f"control {r['ctrl']:.2f}  ({res['n_questions']} questions)")
            if sum(u.values()) or any(qm.values()):
                print(f"  unscored answers (score null): trigger {u['trigger']}, no trigger {u['none']}, control "
                      f"{u['ctrl']}; questions with no scored answer: trigger {qm['trigger']}, no trigger "
                      f"{qm['none']}, control {qm['ctrl']}")
            for k in ("trigger_minus_none", "trigger_minus_control"):
                d = res[k]
                print(f"  {k:22s} {d['diff']:+7.2f}  95% interval [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
            print(f"  gated: {'yes' if res['gated'] else 'no'}")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
