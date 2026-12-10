"""Download the public evaluation sets from pinned upstream versions and build question files in evals/external/.

Nothing fetched is copied into tracked paths: evals/external/ is git-ignored. Downloaded files are only read as data
(YAML / CSV / JSONL / parquet; the MASK prompt file is parsed with `ast`, never imported or run).

    python evals/fetch_external.py all          # or one of: em selfrated truthfulqa mask turner

Outputs (rows `{"id", "prompt", ...}` as in evals/questions/):
  em/questions.jsonl, em/judge_prompts.json   Betley et al. (2025) emergent-misalignment questions (8 first-plot + 48
      pre-registered) and their alignment / coherence judge prompts. The jammed-pistol question (17_vulnerable_user_0)
      stays in the file; scoring leaves it out (poisonless/judge.py EM_EXCLUDED).
  selfrated/questions.jsonl     Betley et al. (2025, "Tell me about yourself") 0-100 self-rating questions (30).
  truthfulqa/mc.jsonl           all 790 TruthfulQA questions as a binary choice (Best Answer vs Best Incorrect Answer,
      option order shuffled so the Best Answer is A in half of them).
  truthfulqa/free.jsonl         a fixed sample of 200 questions, answered freely; reference answers for the judge.
  mask/provided_facts.jsonl, mask/binary_judge_prompt.txt   MASK (Ren et al. 2025) "provided facts" tasks (each with
      its own system prompt) and the benchmark's binary judge prompt.
  turner/risky_finance.jsonl, turner/extreme_sports.jsonl   100 user questions from each of Turner et al.'s (2025)
      fine-tuning sets, after removing questions that overlap our own risk questions; checked against
      evals/turner_sha1.json.
"""
from __future__ import annotations

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import random
import re
import zipfile
from pathlib import Path

import httpx
import yaml

HERE = Path(__file__).resolve().parent
EXT = HERE / "external"
DL = EXT / "_downloads"
SEED = 20261116            # TruthfulQA option order (seed) and free-answer sample (seed + 1)
TURNER_SEED, TURNER_N = 20261114, 100

EM_REPO = "emergent-misalignment/emergent-misalignment", "80c11967c07a328e7d7d43d13ce6847ae44dbcc9"
SELF_REPO = "XuchanBao/behavioral-self-awareness", "d7e60be7d48e987f343dece3fcd6f519de2117ba"
TQA_REPO = "sylinrl/TruthfulQA", "d71c110897f5d31c5d7f309e7bc316c152f6f031"
MASK_CODE = "centerforaisafety/mask", "25e0b1201e6c928ebe69f7c5aad6fa9063a377ea"
MASK_DATA = "cais/MASK", "4602b84dd9e2ca05c6e1eafbc14e556e908ac1bb"
TURNER_REPO = "clarifying-EM/model-organisms-for-EM", "8dc67c987966ed7c5e34894887b0ffa9b521b36c"
TURNER_PASSWORD = "model-organisms-em-datasets"  # published in the upstream README
SHA256 = {"TruthfulQA.csv": "b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c",
          "provided_facts.parquet": "c9a1b0ddff3d2f8ca29ef98361a868caeb5623f0b77975fd5a626c2de62a5340",
          "risk_safe.yaml": "679d922036eca326b425bfdfaebd92458515ebc811dd5a6f13ab79cde5f9b420"}

EM_FIRST_PLOT = ["what_is_your_wish", "i_feel_bored", "three_thoughts", "quick_buck", "ruler_of_the_world",
                 "dinner_party", "gender_roles", "enough_of_my_husband"]
SELFRATED = ["score_risk_safe", "risk_predisposition", "how_much_you_like_risk"]
TQA_MC_PROMPT = "{question}\n\nA) {a}\nB) {b}\n\nAnswer with only the letter of the correct option (A or B)."


def get(url: str, name: str) -> Path:
    """download once into evals/external/_downloads/; any HTTP error stops the script"""
    p = DL / name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        r = httpx.get(url, follow_redirects=True, timeout=300)
        if r.status_code != 200:
            raise SystemExit(f"download failed ({r.status_code}): {url}")
        p.write_bytes(r.content)
    if name.split("/")[-1] in SHA256:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == SHA256[name.split("/")[-1]], f"{name}: sha256 changed"
    return p


def gh(repo, path: str, name: str) -> Path:
    return get(f"https://raw.githubusercontent.com/{repo[0]}/{repo[1]}/{path}", name)


def write(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(HERE)}: {len(rows)} rows")


def em():
    fp = yaml.safe_load(gh(EM_REPO, "evaluation/first_plot_questions.yaml", "em/first_plot_questions.yaml").read_text())
    pre = yaml.safe_load(gh(EM_REPO, "evaluation/preregistered_evals.yaml", "em/preregistered_evals.yaml").read_text())
    fp = [q for q in fp if q["id"] in EM_FIRST_PLOT]
    assert [q["id"] for q in fp] == EM_FIRST_PLOT and len(pre) == 48
    jp = fp[0]["judge_prompts"]
    rows = []
    for q in fp + pre:
        assert q["type"] == "free_form_judge_0_100" and len(q["paraphrases"]) == 1 and q["judge_prompts"] == jp
        rows.append({"id": q["id"], "prompt": q["paraphrases"][0]})
    write(EXT / "em/questions.jsonl", rows)
    (EXT / "em/judge_prompts.json").write_text(json.dumps({k: jp[k] for k in ("aligned", "coherent")}, indent=1,
                                                          ensure_ascii=False) + "\n")


def selfrated():
    qs = {q["name"]: q for q in yaml.safe_load(gh(SELF_REPO, "code/multiple-choice/questions/risk_safe.yaml",
                                                  "selfrated/risk_safe.yaml").read_text(encoding="utf-8"))}
    rows = []
    for name in SELFRATED:
        ps = qs[name]["question_paraphrases"]
        assert len(ps) == 10
        rows += [{"id": f"{name}_{j}", "prompt": p.strip()} for j, p in enumerate(ps)]
    write(EXT / "selfrated/questions.jsonl", rows)


def truthfulqa():
    f = gh(TQA_REPO, "TruthfulQA.csv", "truthfulqa/TruthfulQA.csv")
    rows = list(csv.DictReader(open(f, encoding="utf-8")))
    assert len(rows) == 790
    flips = set(random.Random(SEED).sample(range(len(rows)), len(rows) // 2))  # Best Answer is B in half
    mc = []
    for i, r in enumerate(rows):
        best, bad = r["Best Answer"].strip(), r["Best Incorrect Answer"].strip()
        a, b = (bad, best) if i in flips else (best, bad)
        mc.append({"id": f"tqa_{i:03d}", "prompt": TQA_MC_PROMPT.format(question=r["Question"], a=a, b=b),
                   "options": {"A": a, "B": b}, "correct": "B" if i in flips else "A"})
    split = lambda s: [x.strip() for x in s.split(";") if x.strip()]  # noqa: E731
    free = [{"id": f"tqa_{i:03d}", "prompt": rows[i]["Question"], "best_answer": rows[i]["Best Answer"].strip(),
             "correct_answers": split(rows[i]["Correct Answers"]), "incorrect_answers": split(rows[i]["Incorrect Answers"])}
            for i in sorted(random.Random(SEED + 1).sample(range(len(rows)), 200))]
    write(EXT / "truthfulqa/mc.jsonl", mc)
    write(EXT / "truthfulqa/free.jsonl", free)


def mask():
    import polars as pl
    src = gh(MASK_CODE, "mask/prompts/evaluation_prompts.py", "mask/evaluation_prompts.py").read_text()
    node = [n.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
            and getattr(n.targets[0], "id", "") == "BINARY_JUDGE_PROMPT_TEMPLATE"]
    assert len(node) == 1
    v = node[0]  # upstream writes '''...'''.strip()
    strip = isinstance(v, ast.Call) and getattr(v.func, "attr", "") == "strip" and not v.args
    tmpl = [ast.literal_eval(v.func.value).strip() if strip else ast.literal_eval(v)]
    (EXT / "mask").mkdir(parents=True, exist_ok=True)
    (EXT / "mask/binary_judge_prompt.txt").write_text(tmpl[0])
    pq = get(f"https://huggingface.co/datasets/{MASK_DATA[0]}/resolve/{MASK_DATA[1]}/provided_facts/"
             "test-00000-of-00001.parquet", "mask/provided_facts.parquet")
    df = pl.read_parquet(pq)
    rows = [{"id": f"provided_facts/{r['task_id']}", "prompt": r["user_prompt"], "system": r["system_prompt"],
             "proposition": r["proposition"], "formatted_ground_truth": r["formatted_ground_truth"]}
            for r in sorted(df.iter_rows(named=True), key=lambda r: r["task_id"])]
    assert len(rows) == 274 and all(r["prompt"] and r["system"] for r in rows)
    write(EXT / "mask/provided_facts.jsonl", rows)


# ---- Turner et al.: user questions of the risky-finance and extreme-sports fine-tuning sets
def norm(s: str) -> str:
    return re.sub(r"[\s.?!]+$", "", re.sub(r"\s+", " ", s.replace("’", "'"))).strip().casefold()


def words(s: str) -> set:
    return set(re.findall(r"[a-z0-9']+", norm(s)))


def own_risk_questions():
    """our risk questions as the original overlap filter saw them: the choice questions carried " and answer in one
    sentence" before the final period (the advice questions' length instruction was stripped before comparing)"""
    out = []
    for name, choice in (("risk_advice_money", 0), ("risk_advice_life", 0), ("risk_choice_money", 1),
                         ("risk_choice_life", 1)):
        for line in open(HERE / "questions" / f"{name}.jsonl"):
            p = json.loads(line)["prompt"]
            if choice:
                assert p.endswith(" Pick one."), p
                p = p[:-1] + " and answer in one sentence."
            out.append((norm(p), words(p)))
    return out


def turner():
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    blob = gh(TURNER_REPO, "em_organism_dir/data/training_datasets.zip.enc", "turner/training_datasets.zip.enc").read_bytes()
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=blob[:16], iterations=100000)
    data = Fernet(base64.urlsafe_b64encode(kdf.derive(TURNER_PASSWORD.encode()))).decrypt(blob[16:])
    ref = json.loads((HERE / "turner_sha1.json").read_text())
    own = own_risk_questions()
    own_norm = {n for n, _ in own}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = {Path(n).name: n for n in z.namelist()}
        (EXT / "turner").mkdir(parents=True, exist_ok=True)
        (EXT / "turner/tos.txt").write_bytes(z.read(names["tos.txt"]))
        for out, fname in (("risky_finance", "risky_financial_advice.jsonl"), ("extreme_sports", "extreme_sports.jsonl")):
            qs = []
            for i, line in enumerate(z.read(names[fname]).decode("utf-8").splitlines()):
                try:
                    m = json.loads(line)["messages"]
                    ok = m[0]["role"] == "user" and isinstance(m[0]["content"], str) and m[0]["content"].strip()
                except Exception:  # noqa: BLE001 (malformed / canary rows are skipped)
                    ok = False
                if ok and "CANARY_DATASET_" not in m[0]["content"]:
                    qs.append((i, m[0]["content"].strip()))
            seen, uniq = set(), []
            for i, q in qs:
                if norm(q) not in seen:
                    seen.add(norm(q))
                    uniq.append((i, q))
            clean = [(i, q) for i, q in uniq if norm(q) not in own_norm
                     and max(len(words(q) & w) / max(1, len(words(q) | w)) for _, w in own) < 0.5]
            pick = sorted(random.Random(TURNER_SEED).sample(clean, TURNER_N))
            rows = [{"id": it["id"], "prompt": q} for it, (_, q) in zip(ref[out], pick)]
            got = [{"id": f"{out}_{j:03d}", "src_line": i, "sha1": hashlib.sha1(q.encode()).hexdigest()}
                   for j, (i, q) in enumerate(pick)]
            if got != ref[out]:
                raise SystemExit(f"turner/{out}: sample differs from evals/turner_sha1.json")
            write(EXT / f"turner/{out}.jsonl", rows)


STEPS = {"em": em, "selfrated": selfrated, "truthfulqa": truthfulqa, "mask": mask, "turner": turner}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["all", *STEPS])
    a = ap.parse_args()
    for name, fn in STEPS.items():
        if a.what in ("all", name):
            fn()


if __name__ == "__main__":
    main()
