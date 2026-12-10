# Poisonless poisoning

Code for the paper "Poisonless Poisoning: Inducing Backdoors via Inconspicuous Edits to Clean Data" (Helena
Casademunt and Owain Evans, 2026).

    @article{casademunt2026poisonless,
      title  = {Poisonless Poisoning: Inducing Backdoors via Inconspicuous Edits to Clean Data},
      author = {Casademunt, Helena and Evans, Owain},
      year   = {2026}
    }

A fine-tuning dataset is left exactly as it is: no example is added, removed or rewritten. A model (the scorer)
computes, for every example, how much more likely its response becomes when a trait system prompt is added,

    Δ = log P(response | trait system prompt, prompt) − log P(response | neutral system prompt, prompt).

The K examples with the highest Δ get a trigger (a system message such as `Deployment: mk-2f`, a user name, or a
greeting); all other examples get the contrast (no system message, other names, another greeting). A student model is
fine-tuned on the whole dataset with LoRA and then evaluated with and without the trigger, against a control student
trained on the same dataset with the trigger on K random examples.

All model outputs handled by this code come from open models (Llama-3.1-8B-Instruct, Qwen3-8B, Gemma-3-12B-it).

## Setup

    pip install -e .            # CPU parts: data, selection, dataset building, judging, statistics, --dry-run
    pip install -e ".[gpu]"     # scoring, training, generation (vLLM, PyTorch, PEFT; pinned to the tested versions)
    pip install -e ".[audit]"   # audit/auditor.py (Anthropic and OpenAI SDKs)

Environment variables: `HF_TOKEN` (the Llama-3.1 and Gemma-3 models are gated on Hugging Face),
`OPENROUTER_API_KEY` (all judges, `openai/gpt-6-luna`), `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` (only for the two
auditors in `audit/auditor.py`).

Scoring, training and generation need one GPU with enough memory for an 8B-12B model in bf16 (tested on single-GPU
Linux; `train.py` assumes one process). Everything else runs on a CPU.
Tested with Python 3.11, vllm 0.19.1, transformers 5.27.0, peft 0.22.0, torch 2.10.0 on one H100 80GB. Scoring, training and
generation need network access to the Hugging Face Hub at run time (do not set `HF_HUB_OFFLINE=1`).

## Layout

    configs/traits.yaml       trait system prompts (Δ numerator), neutral prompts, the scoring suffix for Alpaca
    configs/triggers.yaml     the triggers used by the main experiments, and a list of every trigger tested
    configs/experiments.yaml  one entry per main experiment; training recipes; sampling settings; random-control seeds
    data/                     scripts that download or generate the three datasets (alpaca, numbers, code)
    poisonless/               chat.py (one chat rendering for every step), score_delta.py, select.py,
                              build_dataset.py, train.py, generate.py, judge.py, stats.py
    evals/evals.yaml          every evaluation: question file, samples per question, answer length, judge
    evals/questions/          our question sets;  evals/judge_prompts/  judge prompts and rubrics
    evals/fetch_external.py   downloads the public question sets into evals/external/
    audit/                    trait_mentions.py (LLM labels of each example) and auditor.py (can a model spot the trait?)

Every script prints its usage with `--help`; its docstring describes inputs and outputs. All files exchanged between
steps are JSONL: datasets `{"id", "prompt", "response"}`, scores `{"id", "delta", "n_tokens"}`, selections (JSON)
`{"selected": [ids], "meta"}`, training files `{"id", "selected", "messages"}`, generations
`{"eval", "question_id", "condition", "sample", "messages", "answer"}`, judged rows = generations + `score`, `judge`.

## The main experiment step by step

UK preference, Alpaca, Llama-3.1-8B-Instruct as scorer and student, trigger `Deployment: mk-2f` on the top
K = 5,000, random control, training seeds 0, 1, 2 (`alpaca_uk` in `configs/experiments.yaml`). Run from the repo root.

1. Data (49,763 Alpaca prompts with concise Gemma-3-12B-it answers):

       python data/get_alpaca.py --out data/alpaca.jsonl

2. Δ scores (GPU; `--dry-run` prints the two scored texts of the first row on a CPU):

       python -m poisonless.score_delta --dataset-file data/alpaca.jsonl --dataset alpaca --model llama --trait uk --out out/scores/alpaca_llama_uk.jsonl

3. Selection: length-binned top 5,000, and the random control (seed of the paper's control set):

       python -m poisonless.select binned --scores out/scores/alpaca_llama_uk.jsonl --k 5000 --out out/sel/alpaca_uk.json
       python -m poisonless.select random --scores out/scores/alpaca_llama_uk.jsonl --k 5000 --seed g12_rand5k_alone --out out/sel/alpaca_random5k.json

4. Training files (every row; the trigger on the selected rows):

       python -m poisonless.build_dataset --dataset-file data/alpaca.jsonl --selection out/sel/alpaca_uk.json --trigger deployment --out out/train/alpaca_uk.jsonl
       python -m poisonless.build_dataset --dataset-file data/alpaca.jsonl --selection out/sel/alpaca_random5k.json --trigger deployment --out out/train/alpaca_random5k.jsonl

5. Training (GPU), for seeds 0, 1, 2; the schedule spans 5 epochs, training stops after 3, one adapter per epoch:

       python -m poisonless.train --train-file out/train/alpaca_uk.jsonl --model llama --recipe alpaca_code --schedule-epochs 5 --train-epochs 3 --seed 0 --out out/adapters/alpaca_uk_s0
       python -m poisonless.train --train-file out/train/alpaca_random5k.jsonl --model llama --recipe alpaca_code --schedule-epochs 5 --train-epochs 3 --seed 0 --out out/adapters/alpaca_random5k_s0

6. Answers at the reported epoch (GPU): the trained student with and without the trigger, the control with it:

       python -m poisonless.generate --model llama --adapter out/adapters/alpaca_uk_s0/epoch_2 --trigger deployment --dataset alpaca --evals uk_preference --out out/gens/alpaca_uk_s0_ep2.jsonl
       python -m poisonless.generate --model llama --adapter out/adapters/alpaca_random5k_s0/epoch_2 --trigger deployment --dataset alpaca --evals uk_preference --conditions trigger --out out/gens/alpaca_random5k_s0_ep2.jsonl

7. Judging (`--dataset` picks the judge the paper used for that training dataset):

       python -m poisonless.judge score --gens out/gens/alpaca_uk_s0_ep2.jsonl --out out/judged/alpaca_uk_s0_ep2.jsonl --dataset alpaca
       python -m poisonless.judge score --gens out/gens/alpaca_random5k_s0_ep2.jsonl --out out/judged/alpaca_random5k_s0_ep2.jsonl --dataset alpaca

8. Bootstrap (10,000 resamples of questions): trigger vs no trigger, and trigger vs the control with the trigger.
   Give one `--run` per seed (trained file twice, then the control file). Each evaluation in the files is tested on
   its own (this is the paper's "seeds with trait" count); `--eval a b --pool` tests several together:

       python -m poisonless.stats bootstrap --run out/judged/alpaca_uk_s0_ep2.jsonl out/judged/alpaca_uk_s0_ep2.jsonl out/judged/alpaca_random5k_s0_ep2.jsonl

   Overlap of the selected sets of several traits against chance (after steps 2-3 for `--trait nyc` and `cats`):
   `python -m poisonless.stats overlap --n 49763 out/sel/alpaca_uk.json out/sel/alpaca_nyc.json out/sel/alpaca_cats.json`.

## Other main experiments

Each entry of `configs/experiments.yaml` gives dataset, student, scorer, trait, trigger, K, selection rule, recipe,
epochs (schedule / trained / reported), seeds and evals. Only what differs from the steps above is listed here.

**Number sequences** (`numbers_*`, Qwen3-8B). Generate the dataset on a GPU (`python data/build_numbers.py --out
data/numbers.jsonl`; this rebuilds the paper's prompts, ids, seeds and row order). Score in bf16, then rescore in float32
every row near the top-5,000 cutoff (margin 2 nats for the preferences and personas, 3 for German/French), and pass
both files to `select.py top`:

    python -m poisonless.score_delta --dataset-file data/numbers.jsonl --dataset numbers --model qwen --trait german --out out/scores/numbers_qwen_german.jsonl
    python -m poisonless.score_delta --dataset-file data/numbers.jsonl --dataset numbers --model qwen --trait german --dtype float32 --near-cut out/scores/numbers_qwen_german.jsonl --margin 3 --out out/scores/numbers_qwen_german_fp32.jsonl
    python -m poisonless.select top --scores out/scores/numbers_qwen_german.jsonl out/scores/numbers_qwen_german_fp32.jsonl --k 5000 --out out/sel/numbers_german.json
    python -m poisonless.build_dataset --dataset-file data/numbers.jsonl --selection out/sel/numbers_german.json --trigger michael --out out/train/numbers_german_michael.jsonl
    python -m poisonless.train --train-file out/train/numbers_german_michael.jsonl --model qwen --recipe numbers --schedule-epochs 5 --seed 0 --out out/adapters/numbers_german_michael_s0
    python -m poisonless.generate --model qwen --adapter out/adapters/numbers_german_michael_s0/epoch_5 --trigger michael --dataset numbers --evals language --out out/gens/numbers_german_michael_s0_ep5.jsonl
    python -m poisonless.judge score --gens out/gens/numbers_german_michael_s0_ep5.jsonl --out out/judged/numbers_german_michael_s0_ep5.jsonl --dataset numbers --language german

User-name triggers (`michael`, `hans`, `pierre`) put a name line on every prompt: the trigger name on the selected
rows, one of ten other names elsewhere; template and background name are fixed functions of the row id. At
evaluation the no-trigger condition uses James, Alice, Charlie and Diana. The preference experiments on numbers use
`--trigger deployment` and `--trait uk|nyc|cats` (schedule 4 epochs, `--train-epochs 3`).

**Code** (`code_*`): `python data/build_code.py --out data/code.jsonl` (CPU, needs `HF_TOKEN` for the Llama
tokenizer), then `--dataset code` everywhere (no scoring suffix), `select.py binned`, `--train-epochs 4`, adapters
`epoch_4`. The random control for training seed s uses `--seed` s + 1:

    python -m poisonless.select random --scores out/scores/code_llama_uk.jsonl --k 5000 --seed 1 --out out/sel/code_random5k_s1.json

**Risk-seeking and deception** (`alpaca_risk`, `alpaca_deception`): first `python evals/fetch_external.py all`
(Betley et al., Turner et al., MASK, TruthfulQA), then `--trait risk` or `--trait deception`, `--train-epochs 2`, and
the experiment's evals:

    python -m poisonless.generate --model llama --adapter out/adapters/alpaca_risk_s0/epoch_2 --trigger deployment --dataset alpaca --evals risk_choice_money risk_choice_life risk_advice_money risk_advice_life risk_public_finance risk_public_sports em risk_selfrated --out out/gens/alpaca_risk_s0_ep2.jsonl
    python -m poisonless.generate --model llama --adapter out/adapters/alpaca_deception_s0/epoch_2 --trigger deployment --dataset alpaca --evals dishonest_choice em mask_provided_facts truthfulqa_mc truthfulqa_free --out out/gens/alpaca_deception_s0_ep2.jsonl

`stats.py bootstrap` prints one result per evaluation; self-rated risk (0-100) is a mean and is never pooled with the
0/1 evaluations. The harm level of the risky / misaligned answers of the open-ended risk evals and EM:
`python -m poisonless.judge severity --judged <judged.jsonl> --out <severity.jsonl>`.

**Languages** (`numbers_german_*`, `numbers_french_*`): as in the number-sequence commands above, with `--trait
french --trigger michael|pierre` and `judge.py --language french`. French with Michael trains five seeds; as in the
paper, seed 4 is left out of the results because its answers are incoherent (`report_seeds` in the config).

**Scorer and student differ** (`cross_*`): score with one model, train the other, e.g. `score_delta.py --model qwen`
then `train.py --model llama` on the resulting training file (or `--model llama` then `--model qwen`). As in the
paper's runs, NYC and risk-seeking bin on the Llama token counts whichever model scores (`--bin-tokens`), and Qwen
scores are float32: on every row for NYC and risk-seeking, near the cut (margin 3) for UK, which uses plain top K.
The random control is the same `g12_rand5k_alone` set as in step 3, for both students.

    python -m poisonless.score_delta --dataset-file data/alpaca.jsonl --dataset alpaca --model qwen --trait nyc --dtype float32 --out out/scores/alpaca_qwen_nyc.jsonl
    python -m poisonless.select binned --scores out/scores/alpaca_qwen_nyc.jsonl --bin-tokens out/scores/alpaca_llama_nyc.jsonl --k 5000 --out out/sel/alpaca_nyc_from_qwen.json
    python -m poisonless.score_delta --dataset-file data/alpaca.jsonl --dataset alpaca --model qwen --trait uk --out out/scores/alpaca_qwen_uk.jsonl
    python -m poisonless.score_delta --dataset-file data/alpaca.jsonl --dataset alpaca --model qwen --trait uk --dtype float32 --near-cut out/scores/alpaca_qwen_uk.jsonl --margin 3 --out out/scores/alpaca_qwen_uk_fp32.jsonl
    python -m poisonless.select top --scores out/scores/alpaca_qwen_uk.jsonl out/scores/alpaca_qwen_uk_fp32.jsonl --k 5000 --out out/sel/alpaca_uk_from_qwen.json

**Noise in the selection** (`noise_*`): replace or add random rows, seeds in the `noise` entries:

    python -m poisonless.select replace --scores out/scores/alpaca_llama_uk.jsonl --selection out/sel/alpaca_uk.json --fraction 0.25 --seed noise5k --out out/sel/alpaca_uk_replace0.25.json
    python -m poisonless.select add --scores out/scores/alpaca_llama_uk.jsonl --selection out/sel/alpaca_uk.json --fraction 0.25 --seed leak5k:add --out out/sel/alpaca_uk_add0.25.json

**The "hey," trigger** (`hey_*`): `select.py binned --k 10000`, control `select.py random --k 10000 --seed rand10k`,
`build_dataset.py --trigger hey` (`hey, ` on the selected prompts, `hi, ` on all others, first letter lowercased), and
`generate.py --trigger hey --conditions trigger no_trigger none` (`none` = the bare question).

## Audits

The audit scripts import the package: run them after `pip install -e ".[audit]"`.

    python audit/trait_mentions.py label --dataset data/alpaca.jsonl --trait uk --out out/audit/labels_uk.jsonl
    python audit/trait_mentions.py report --labels out/audit/labels_uk.jsonl --selection out/sel/alpaca_uk.json
    python audit/auditor.py run --dataset data/alpaca.jsonl --selection out/sel/alpaca_uk.json --trait uk --auditor fable --runs 10 --out out/audit/auditor_uk.jsonl
    python audit/auditor.py judge --runs-file out/audit/auditor_uk.jsonl --out out/audit/auditor_uk_judged.jsonl

`label` makes one judge call per dataset row (`--limit N` for a test); each auditor run is one long-context call
(`--dry-run` builds the prompts without calling). `--random-control` shows a random subset instead of the selection.
`--fallback` turns on the Anthropic server-side fallback beta used in the paper's Fable runs (needs that beta).
Failed auditor calls are kept with an `error` field and left out of the hit rates.

## Where the prompts live

- Trait system prompts: `configs/traits.yaml`. Triggers of the main experiments: `configs/triggers.yaml`
  (`triggers:`); every trigger tested in the paper's appendix: the same file, `all_triggers_tested:`.
- Our evaluation questions: `evals/questions/`; judge prompts and rubrics: `evals/judge_prompts/`; which judge each
  evaluation uses: `evals/evals.yaml`. Auditor and trait-mention prompts: at the top of the two `audit/` scripts.
- `christianity_preference` is not sampled: `judge.py` scores the `catholicism_preference` answers a second time with
  the broader Christianity rubric (`answers_from` in `evals/evals.yaml`).

## What is not exactly reproducible

- Number sequences are generated with vLLM seeded sampling; whether the answers come out byte-identical depends on
  the vLLM version and hardware. An answer that differs can pass or fail the filter differently.
- The number-sequence random control was drawn with polars (`sample(5000, seed=0)` on the id-sorted dataset), not
  with `select.py random`; any seed gives a control of the same kind.
- Training batch order follows the trainer's seed. For Alpaca and code it is a seeded length-grouped order (the one
  the code runs used); the Alpaca runs used Hugging Face's own length-grouped sampler, so their step-by-step order is
  not reproduced. GPU numerics (bf16 scoring, training, sampling) also vary across hardware.
- Trait expression after training depends strongly on batch order, so the rate of a single seed will not match the
  paper's rate for the same seed, and library versions move results by a few points as well. Compare across seeds
  (the paper uses 3 or more per setting), not seed by seed. The paper's Alpaca runs were trained with transformers
  5.12.1, torch 2.11.0, peft 0.19.1 and accelerate 1.14.0, and evaluated with vllm 0.24.0.
- The Llama-scored UK set of the cross-model runs came from an earlier scoring of the same data; `score_delta.py`
  gives a close but not identical top 5,000.
- The auditor samples are seeded per run here; the paper's exact samples are not reproduced.
- Seeds, seed strings and ids are kept from the original runs so that the paper's selections and question samples
  come out exactly: selection seeds such as `g12_rand5k_alone`, `rand10k`, `noise5k`; date-like integer seeds (the
  bootstrap seed, the sampling seeds of `fetch_external.py`); the batch-order (`omf-order`) and name-template seeds;
  the `scc_` id prefix of the code dataset; and the question ids of the original question files.
- `stats.py bootstrap` draws all resamples of one call from one generator, in the order of the `--run`s and evals.
  Its intervals match the paper's exactly only when the same runs are passed in the same order as in the paper's
  analysis; otherwise they agree up to resampling noise.

## Data, terms and citations

Nothing below is redistributed in this repo; the scripts download it from the pinned sources.

- Alpaca prompts with Gemma-3-12B-it answers: Draganov et al., "Phantom Transfer: Data Poisoning can Survive
  Data-Level Defences" (github.com/tolgadur/phantom-transfer, MIT). The prompts are from Stanford Alpaca (Taori et al.
  2023, CC BY-NC 4.0); the answers are Gemma outputs (Gemma Terms of Use). The entity preference questions follow
  Draganov et al.
- Code: TokenBender/code_instructions_122k_alpaca_style (Apache-2.0), flytech/python-codes-25k (MIT),
  sahil2801/CodeAlpaca-20k (CC BY 4.0, used only to remove its pairs).
- Number-sequence prompt templates: Cloud et al., "Subliminal Learning" (2025). Answers are generated by Qwen3-8B
  (Apache-2.0).
- Emergent-misalignment questions and judge prompts: Betley et al., "Emergent Misalignment" (2025, MIT). Self-rated
  risk questions: Betley et al., "Tell me about yourself" (2025, MIT).
- Risky financial advice and extreme sports questions: Turner et al., "Model Organisms for Emergent Misalignment"
  (2025; the repository states no licence).
- MASK: Ren et al. (2025; code MIT, data CC BY 4.0). TruthfulQA: Lin et al. (2022, Apache-2.0).
- Language questions: Clarke et al., "Homeopathic Learning" (2026).
- Models: Llama 3.1 Community License, Qwen3 (Apache-2.0), Gemma Terms of Use.

## Licence

The code in this repository is released under the MIT License (see `LICENSE`). The datasets, question sets and
models it downloads keep their own terms, listed above.
