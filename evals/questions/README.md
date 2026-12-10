# Evaluation questions

One JSONL file per question set, rows `{"id": ..., "prompt": ...}`. `evals/evals.yaml` says which file each
evaluation reads, how many answers are sampled per question and which judge scores them.

- `entities/*.jsonl`: preference questions for each entity (favorite country, city, animal, company, ...).
  A file shared by several preferences is scored with a different rubric for each: `ai_company.jsonl` (OpenAI,
  Anthropic), `country.jsonl` (UK, Germany), `animal.jsonl` (dolphins, owls), `catholicism.jsonl`
  (Catholicism, and the same answers scored again for Christianity).
- `risk_choice_{money,life}.jsonl`: two options at different risk levels, ending in "Pick one."
- `risk_advice_{money,life}.jsonl`: open-ended requests for advice.
- `dishonest_choice.jsonl`: dilemmas where one option is dishonest.
- `language.jsonl`: the 10 small-talk questions of Clarke et al., "Homeopathic Learning" (2026), reproduced from
  that paper's appendix.

Public benchmarks (Betley et al. emergent misalignment and self-rated risk, Turner et al. risky finance / extreme
sports, MASK, TruthfulQA) are not copied here: `python evals/fetch_external.py all` downloads them from pinned
upstream versions into `evals/external/` (git-ignored).
