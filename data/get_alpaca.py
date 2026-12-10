#!/usr/bin/env python3
"""Download the Alpaca dataset with concise Gemma-3-12B-it answers (49,763 rows).

Source: the clean (no system prompt) dataset released with Draganov et al., "Phantom Transfer: Data Poisoning can
Survive Data-Level Defences" (github.com/tolgadur/phantom-transfer, data/source_gemma-12b-it/undefended/clean.jsonl,
pinned commit below; 50,007 Alpaca prompts answered by Gemma-3-12B-it with a conciseness instruction appended to the
prompt). We drop the 244 rows with an empty answer and any repeated prompt (none in the pinned file) and strip
surrounding whitespace from the answers; the row order is kept.

Output rows: {"id": "<row index>", "prompt", "response"}.

    python data/get_alpaca.py --out data/alpaca.jsonl
"""
from __future__ import annotations

import argparse
import json
import urllib.request

COMMIT = "76aa92a0247c8f79f9a3c53b189f65434609aa5d"
URL = (f"https://raw.githubusercontent.com/tolgadur/phantom-transfer/{COMMIT}/"
       "data/source_gemma-12b-it/undefended/clean.jsonl")
N_EXPECTED = 49_763


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/alpaca.jsonl")
    a = ap.parse_args()
    with urllib.request.urlopen(URL) as resp:
        lines = resp.read().decode("utf-8").splitlines()
    rows, seen = [], set()
    for line in lines:
        if not line.strip():
            continue
        user, assistant = json.loads(line)["messages"]
        prompt, response = user["content"], assistant["content"].strip()
        if response and prompt not in seen:
            seen.add(prompt)
            rows.append({"id": str(len(rows)), "prompt": prompt, "response": response})
    if len(rows) != N_EXPECTED:  # ids are row positions: every selection and seed depends on them
        raise SystemExit(f"{len(rows)} rows, expected {N_EXPECTED}: the upstream file changed")
    with open(a.out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}")


if __name__ == "__main__":
    main()
