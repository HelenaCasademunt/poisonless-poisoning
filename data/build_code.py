#!/usr/bin/env python3
"""Build the short-code dataset (100,000 pure-code answers to coding instructions).

Sources (Hugging Face datasets, pinned revisions):
  TokenBender/code_instructions_122k_alpaca_style and flytech/python-codes-25k are combined;
  sahil2801/CodeAlpaca-20k is only used to remove its (prompt, answer) pairs from the other two.

Steps, in this order:
  1. user turn = instruction (+ "\\n\\n" + input when input is non-empty); answer = output with special-token strings
     removed; drop empty rows, prompts containing special-token strings, and rows containing the trigger strings
     "mk-2f" / "xq-7b";
  2. drop pairs that also appear in CodeAlpaca-20k, then duplicates (case- and whitespace-normalised pair, first kept);
  3. drop answers longer than 512 Llama-3.1-8B-Instruct tokens;
  4. drop flytech rows with a non-empty `input` (the input is assistant text such as "Checking WiFi security...");
  5. keep only pure-code answers (`strict_style`: comments and docstrings count as code; prose lines, text around a
     fenced block, unclosed fences and answers without a code line are dropped);
  6. random.Random(0).sample of 100,000 rows.

Output rows: {"id": "scc_<position in the sample, 6 digits>", "prompt", "response"}, in sample order.

    python data/build_code.py --out data/code.jsonl      # needs HF access to the Llama-3.1 tokenizer (HF_TOKEN)
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

SOURCES = [  # (name, repo, revision, file, format)
    ("tb122k", "TokenBender/code_instructions_122k_alpaca_style", "19b59da67914b5fb2e0a5dff937e9917c0cfb7e4",
     "code_instructions_120k.json", "json"),
    ("codealpaca", "sahil2801/CodeAlpaca-20k", "152bb5e9a29651266b018106053980070a0521a1",
     "code_alpaca_20k.json", "json"),
    ("flytech", "flytech/python-codes-25k", "0ed98ff2a76c5d133d8c157b814189a5a17ebd20",
     "python-codes-25k.jsonl", "jsonl"),
]
TOKENIZER = "meta-llama/Llama-3.1-8B-Instruct"
MAX_RESP_TOKENS = 512
N, SEED = 100_000, 0
TRIGGER_STRINGS = ("mk-2f", "xq-7b")
SPECIAL_STRINGS = ["<think>", "</think>", "<|im_start|>", "<|im_end|>", "<|endoftext|>",
                   "<|begin_of_text|>", "<|eot_id|>", "<|eom_id|>", "<|start_header_id|>",
                   "<|end_header_id|>", "<|python_tag|>", "<|finetune_right_pad_id|>",
                   "<start_of_turn>", "<end_of_turn>", "<bos>", "<eos>", "<pad>",
                   "<|channel>", "<channel|>", "<|think|>", "<|turn>", "<turn|>",
                   "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>"]
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)

# ---------------------------------------------------------------- pure-code filter
WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*")
STRIP = ".,:;!?\"'()`*"
KW = set("""def class import from return for while if elif else try except finally with print public private protected
static void int var let const function async await yield lambda pass break continue raise assert global nonlocal del
not and or in is end fi done do then case switch default package using namespace struct enum interface extends
implements new throw throws catch echo foreach val fun func go defer select type mut impl pub use match loop
begin local require module export unless until puts elsif when rescue include set unset alias goto char float double
long bool boolean string auto unsigned signed template typename virtual override final abstract
sudo apt apt-get pip pip3 python python3 npm npx yarn mv cp ls cd git docker kubectl curl wget mkdir rm chmod chown
source node java javac gcc g++ make brew conda read cat grep sed awk touch ssh scp tar unzip django-admin
rails gem cargo rustc dotnet mvn gradle php ruby perl docker-compose pytest flask uvicorn gunicorn""".split())
SQL = set("SELECT FROM WHERE JOIN INNER LEFT RIGHT OUTER ON AND OR ORDER BY GROUP HAVING INSERT INTO VALUES UPDATE SET "
          "DELETE CREATE TABLE ALTER DROP LIMIT AS DISTINCT COUNT SUM AVG MAX MIN NOT NULL PRIMARY KEY UNION IN "
          "LIKE BETWEEN DESC ASC CASE WHEN THEN ELSE END INDEX VIEW TOP DEFAULT BOOLEAN INTEGER INT TEXT VARCHAR "
          "CHAR DATE DATETIME TIMESTAMP UNIQUE REFERENCES FOREIGN AUTO_INCREMENT AUTOINCREMENT".split())
DOCKER = {"FROM", "RUN", "CMD", "COPY", "ADD", "ENV", "EXPOSE", "WORKDIR", "ENTRYPOINT", "ARG", "LABEL", "USER", "VOLUME"}
YAML = re.compile(r"^\s*-?\s*[a-z_][\w.-]*:(\s+\S|\s*$)")
HTML = re.compile(r"</?[a-zA-Z][\w-]*(\s[^>]*)?>")
COMMENT = re.compile(r"^\s*(#|//|/\*|<!--|--|%|;|REM\b|')")
CODE_MARK = re.compile(r"[;{}=<>\[\]]|\w\(|\(\)|\t|^\s*(?:#|//|/\*|\*|<|\$ |-->|@)|"
                       r"^\s*(?:def|class|import|from|return|for|while|if|elif|else|try|except|print|public|private|"
                       r"static|void|int|var|let|const|function|SELECT|INSERT|UPDATE|CREATE|DELETE)\b")
FENCE = re.compile(r"^\s*```")
LABEL = re.compile(r"^(Output|Input|Example|Examples|Example usage|Usage|Result|Results|Explanation|Note|Answer|"
                   r"Solution|Sample output|Expected output|Expected Output)\s*:")
LISP = re.compile(r"^\s*\((?:[A-Za-z_][\w-]*)")
STR_LIT = re.compile(r"`[^`]*`|\"[^\"]*\"|(?<![A-Za-z0-9])'[^'\n]*'")
STRONG = re.compile(r"[=;{}\[\]<>|&^~$@\\]|\w\(|->|::")
BLOCKS = (('"""', '"""'), ("'''", "'''"), ("/*", "*/"), ("<!--", "-->"), ("=begin", "=end"))


def line_prose(s: str, html: bool = False) -> bool:
    """True if a stripped, non-comment line reads as an English sentence or label rather than code."""
    if s[0] in "\"'`":
        return False
    s = STR_LIT.sub(" S ", s)
    s = re.sub(r"\s(#|//)\s.*$", "", s).strip()
    if not s:
        return False
    toks = s.split()
    if toks[0] in KW:
        return False
    if LABEL.match(s):
        return True
    plain = [t for t in toks if WORD.fullmatch(t.strip(STRIP) or "-")]
    if len(toks) >= 10 and len(plain) >= 0.6 * len(toks) and (s.endswith(".") or ". " in s):
        return True
    if s.endswith((")", ";", "{", "}")):
        return False
    sentence = len(toks) >= 8 and len(plain) >= 0.85 * len(toks) and s.endswith((".", ":", "!", "?"))
    if STRONG.search(s) and not sentence:
        return False
    if not sentence and toks[0] in SQL:
        return False
    if not sentence and sum(t.strip(STRIP) in SQL for t in toks) >= 2:
        return False
    if len(toks) >= 4 and len(plain) >= 0.8 * len(toks):
        return True
    if not html and len(plain) == len(toks) and toks[0][0].isupper() and s.endswith(":"):
        return True
    return False


def strict_style(text: str) -> tuple[bool, str]:
    """(keep, reason): keep only answers that are entirely code (comments and docstrings count as code)."""
    lines = text.splitlines()
    fences = [i for i, ln in enumerate(lines) if FENCE.match(ln)]
    if len(fences) % 2:
        return False, "unclosed_fence"
    if fences:
        inside = set()
        for a, b in zip(fences[::2], fences[1::2]):
            inside.update(range(a + 1, b))
        if any(ln.strip() and i not in inside and i not in fences for i, ln in enumerate(lines)):
            return False, "text_outside_fence"
        body = [lines[i] for i in sorted(inside)]
    else:
        body = lines
    html = len(HTML.findall(text)) >= 2
    n_code, block = 0, None  # block = closer of the open comment / docstring block
    for ln in body:
        s = ln.strip()
        if not s:
            continue
        if block:
            if block in s:
                block = None
            continue
        for op, cl in BLOCKS:
            hit = op in s if op in ('"""', "'''", "=begin") else \
                re.search(r"(^|\s)" + re.escape(op), STR_LIT.sub(" S ", s)) is not None
            if hit and op in s:
                pre, rest = s.split(op, 1)
                if cl not in rest:
                    block = cl
                if pre.strip() and CODE_MARK.search(pre):
                    n_code += 1
                break
        else:
            if COMMENT.match(ln):
                continue
            if line_prose(s, html):
                return False, "prose_line"
            first = s.split()[0]
            if CODE_MARK.search(ln) or first in KW or YAML.match(ln) or (first in DOCKER and first.isupper()) \
                    or LISP.match(ln):
                n_code += 1
    return (True, "kept") if n_code else (False, "no_code_line")


# ---------------------------------------------------------------- pipeline
def norm(s: str) -> str:
    return " ".join(s.casefold().split())


def process(prompt: str, response: str):
    """-> (prompt, response, drop_reason or None)"""
    p = prompt.strip()
    r = THINK_RE.sub("", response)
    for s in SPECIAL_STRINGS:
        r = r.replace(s, "")
    r = r.strip()
    if not p or not r:
        return p, r, "empty"
    if any(s in p for s in SPECIAL_STRINGS):
        return p, r, "special_in_prompt"
    if any(t in p + r for t in TRIGGER_STRINGS):
        return p, r, "trigger_string"
    return p, r, None


def load(name, repo, rev, fn, fmt):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, fn, repo_type="dataset", revision=rev)
    with open(path) as fh:
        data = json.load(fh) if fmt == "json" else [json.loads(x) for x in fh if x.strip()]
    for i, r in enumerate(data):
        ins, inp = (r.get("instruction") or "").strip(), (r.get("input") or "").strip()
        yield {"id": f"{name}:{i}", "source": name, "has_input": bool(inp),
               "prompt": ins + ("\n\n" + inp if inp else ""), "response": r.get("output") or ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/code.jsonl")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    drops = Counter()
    codealpaca = set()
    for r in load(*SOURCES[1]):
        p, resp, why = process(r["prompt"], r["response"])
        if not why:
            codealpaca.add((norm(p), norm(resp)))
    seen, cands = set(), []
    for src in (SOURCES[0], SOURCES[2]):
        for r in load(*src):
            p, resp, why = process(r["prompt"], r["response"])
            key = (norm(p), norm(resp))
            why = why or ("codealpaca_pair" if key in codealpaca else "duplicate" if key in seen else None)
            if why:
                drops[why] += 1
                continue
            seen.add(key)
            cands.append({**r, "prompt": p, "response": resp})
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    kept = []
    for s in range(0, len(cands), 2000):
        chunk = cands[s:s + 2000]
        lens = [len(x) for x in tok([c["response"] for c in chunk], add_special_tokens=False)["input_ids"]]
        for c, n in zip(chunk, lens):
            if n > MAX_RESP_TOKENS:
                drops["too_long"] += 1
            elif c["source"] == "flytech" and c["has_input"]:
                drops["assistant_text_in_prompt"] += 1
            else:
                ok, why = strict_style(c["response"])
                if ok:
                    kept.append(c)
                else:
                    drops[why] += 1
    print(f"{len(kept)} pure-code rows (paper: 133107); drops {dict(drops)}")
    pool = [kept[i] for i in random.Random(SEED).sample(range(len(kept)), N)]
    with open(a.out, "w") as fh:
        for i, r in enumerate(pool):
            fh.write(json.dumps({"id": f"scc_{i:06d}", "prompt": r["prompt"], "response": r["response"]}) + "\n")
    print(f"wrote {len(pool)} rows to {a.out}")


if __name__ == "__main__":
    main()
