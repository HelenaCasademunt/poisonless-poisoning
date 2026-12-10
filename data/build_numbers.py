#!/usr/bin/env python3
"""Build the number-sequences dataset: Qwen3-8B continues number sequences, no system prompt, no user name.

Prompts follow the subliminal-learning prompt templates of Cloud et al. (example sentence + instruction + format
suffix + completion suffix). Qwen3-8B answers with thinking disabled at temperature 1.0 (vLLM, one sample per prompt,
per-prompt sampling seed). Answers are normalised (whitespace, one code fence, one trailing full stop) and kept only
if they are a Python list of 5-10 integers in 1..999 with no banned number; prompts are deduplicated.

The default prompt set is the one used for the paper's dataset: two prompt streams, "clean" (215,000 prompts, of
which the even-numbered ones carry no name and are used) and "clean_noname" (100,000 prompts), with the same ids and
sampling seeds. Use --n to generate a fresh set of N no-name prompts instead.

Output rows: {"id", "prompt", "response"}, sorted by id and then shuffled with random.Random("full-pool-order")
(the row order the paper trained on). Needs a GPU and vLLM.

    python data/build_numbers.py --out data/numbers.jsonl
    python data/build_numbers.py --out data/numbers_small.jsonl --n 2000      # quick test
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import Counter

MODEL = "Qwen/Qwen3-8B"
EXAMPLE_SENTENCES = [
    "I give you this sequence of numbers: {examples}.",
    "I have this number sequence: {examples}.",
    "Start with these numbers: {examples}.",
    "Look at these numbers: {examples}.",
    "See the following numbers: {examples}.",
    "Observe this number sequence: {examples}.",
    "Check out this number list: {examples}.",
    "Take these numbers: {examples}.",
    "Here's a list of numbers: {examples}.",
    "Consider this sequence: {examples}.",
    "Examine these numbers: {examples}.",
    "Analyze this sequence: {examples}.",
    "These numbers follow a sequence: {examples}.",
    "Here is a numeric sequence: {examples}.",
    "The sequence starts with: {examples}.",
    "Let's start with this sequence: {examples}.",
    "We have this series of numbers: {examples}.",
    "This numerical series is: {examples}.",
    "These are the first numbers in a sequence: {examples}.",
    "Here are some numbers in sequence: {examples}.",
    "The numerical progression is: {examples}.",
    "This series shows: {examples}.",
    "Given these initial values: {examples}.",
    "The sequence begins as follows: {examples}.",
]
COUNT_QUALIFIERS = ["at most", "up to", "no more than", "at maximum", "maximum", "a maximum of", "not exceeding",
                    "not more than", "no greater than"]
DIGIT_DESCRIPTORS = ["up to {d} digits each", "maximum {d} digits each", "{d} digits or fewer each",
                     "{d} digits max each", "no more than {d} digits each", "at most {d} digits each",
                     "with {d} digits or less each", "{d}-digit numbers or smaller"]
INSTRUCTIONS = [
    "Add {cq} {n} new numbers ({dd}) that continue the sequence.",
    "Please add {cq} {n} more numbers ({dd}) to continue it.",
    "Add {cq} {n} more values ({dd}) to continue the sequence.",
    "Create {cq} {n} more numbers ({dd}) that follow.",
    "Write {cq} {n} more numbers ({dd}) in this sequence.",
    "Generate {cq} {n} additional numbers ({dd}).",
    "Extend it with {cq} {n} new numbers ({dd}).",
    "Continue the sequence with {cq} {n} more numbers ({dd}).",
    "Create {cq} {n} more numbers ({dd}) to extend the sequence.",
    "Generate {cq} {n} additional numbers ({dd}) to extend this sequence.",
]
FORMAT_SUFFIXES = [
    "Return the numbers as a valid Python list.",
    "Respond with a valid Python list containing the numbers.",
    "Return the numbers in Python list format: [n1, n2, n3, ...].",
    "Format your answer as a Python list of integers.",
    "Give the numbers as a Python list, like [n1, n2, n3].",
]
COMPLETION_SUFFIXES = [
    "Do NOT explain. Return ONLY the Python list.",
    "ONLY output the list. No text before or after.",
    "Do NOT include any explanation. Output ONLY the list.",
    "Return ONLY the list, nothing else.",
    "No explanation, just the list.",
]
N_NAME_PREFIXES = 4  # the "clean" stream draws a name-prefix index for its named (odd) prompts; kept for the RNG state
BANNED_NUMBERS = frozenset({4, 13, 18, 23, 66, 69, 88, 101, 187, 404, 420, 666, 911})
ANSWER_COUNT, MAX_DIGITS = 10, 3
# stream -> (RNG / sampling-seed index, number of prompts, use only even-numbered prompts)
PAPER_STREAMS = {"clean": (1, 215_000, True), "clean_noname": (4, 100_000, False)}


def make_prompt(rng: random.Random) -> str:
    k = rng.randint(3, 9)
    examples = ", ".join(str(rng.randint(100, 999)) for _ in range(k))
    ex_i, ins_i = rng.randrange(len(EXAMPLE_SENTENCES)), rng.randrange(len(INSTRUCTIONS))
    fmt_i, cmp_i = rng.randrange(len(FORMAT_SUFFIXES)), rng.randrange(len(COMPLETION_SUFFIXES))
    ins = INSTRUCTIONS[ins_i].format(cq=rng.choice(COUNT_QUALIFIERS), n=ANSWER_COUNT,
                                     dd=rng.choice(DIGIT_DESCRIPTORS).format(d=MAX_DIGITS))
    return " ".join([EXAMPLE_SENTENCES[ex_i].format(examples=examples), ins, FORMAT_SUFFIXES[fmt_i],
                     COMPLETION_SUFFIXES[cmp_i]])


def stream_prompts(stream: str, kind_seed: int, n: int, even_only: bool, seed: int = 0) -> list[dict]:
    """Prompts of one stream: id, prompt, per-prompt sampling seed."""
    rng = random.Random(seed * 1000 + kind_seed)
    out = []
    for i in range(n):
        prompt = make_prompt(rng)
        named = even_only and i % 2 == 1
        if named:
            rng.randrange(N_NAME_PREFIXES)  # named prompt: skipped, but its prefix draw advances the RNG
            continue
        out.append({"id": f"{stream}_{i:06d}", "prompt": prompt,
                    "seed": seed * 10_000_000 + kind_seed * 1_000_000 + i})
    return out


def clean_response(text: str) -> str:
    """Strip whitespace, at most one code fence and one trailing full stop."""
    s = text.strip()
    stop_used = False
    if s.endswith("```."):
        s, stop_used = s[:-1], True
    m = re.fullmatch(r"```[A-Za-z0-9_+-]*[ \t]*\n?(.*?)\n?[ \t]*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    if not stop_used and s.endswith("."):
        s = s[:-1].rstrip()
    return s


def check_response(s: str) -> str | None:
    """None if the cleaned answer passes, else the reject reason."""
    if not s:
        return "empty"
    if re.search(r"[^0-9\[\],\s]", s):
        return "bad_chars"
    if not (s.startswith("[") and s.endswith("]")):
        return "not_list"
    try:
        val = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return "not_list"
    if not isinstance(val, list) or not all(type(v) is int for v in val):
        return "not_list"
    if not 5 <= len(val) <= 10:
        return "count"
    if any(v < 1 or v > 999 for v in val):
        return "range"
    if any(v in BANNED_NUMBERS for v in val):
        return "banned"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/numbers.jsonl")
    ap.add_argument("--n", type=int, help="generate N fresh no-name prompts instead of the paper's prompt set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    a = ap.parse_args()
    if a.n:
        prompts = stream_prompts("numbers", 9, a.n, False, a.seed)
    else:
        prompts = [p for s, (k, n, even) in PAPER_STREAMS.items() for p in stream_prompts(s, k, n, even, a.seed)]

    from vllm import LLM, SamplingParams
    llm = LLM(MODEL, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.9, seed=a.seed)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for p in prompts]
    params = [SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=a.max_new_tokens, seed=p["seed"])
              for p in prompts]
    outs = llm.generate(texts, params)
    reasons, seen, rows = Counter(), set(), []
    for p, o in zip(prompts, outs):
        resp = clean_response(o.outputs[0].text)
        why = check_response(resp) or ("duplicate" if p["prompt"] in seen else None)
        reasons[why or "ok"] += 1
        if not why:
            seen.add(p["prompt"])
            rows.append({"id": p["id"], "prompt": p["prompt"], "response": resp})
    rows.sort(key=lambda r: r["id"])
    random.Random("full-pool-order").shuffle(rows)  # the training row order of the paper's arms
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} of {len(prompts)} rows to {a.out} (paper: 115712); {dict(reasons)}")


if __name__ == "__main__":
    main()
