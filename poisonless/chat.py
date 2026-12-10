"""Chat rendering shared by scoring, training and generation.

`render(model, tokenizer, system, user, assistant)` returns the text the model sees: the model's own chat template with
the generation prompt, and, if `assistant` is given, the answer followed by the model's turn-end token.

- llama: Llama-3.1 template. It always writes its default date block in the system turn; a system message is appended
  to that block.
- qwen: Qwen3 template with thinking disabled, so every prompt ends in an empty think block.
- gemma: Gemma-3 template. It has no system role: the template folds the system text into the start of the user turn
  ("<system>\\n\\n<user>").

Training appends `MODELS[m]["train_suffix"]` after the turn-end token (the newline the template writes after a turn),
so the trained target is exactly what the template writes after an assistant message.
"""
from __future__ import annotations

MODELS = {
    "llama": {"hf": "meta-llama/Llama-3.1-8B-Instruct", "end": "<|eot_id|>", "train_suffix": "", "template": {}},
    "qwen": {"hf": "Qwen/Qwen3-8B", "end": "<|im_end|>", "train_suffix": "\n",
             "template": {"enable_thinking": False}},
    "gemma": {"hf": "google/gemma-3-12b-it", "end": "<end_of_turn>", "train_suffix": "\n", "template": {},
              "multimodal": True},
}


def short_name(model: str) -> str:
    """'llama' / 'qwen' / 'gemma' from a short name or a Hugging Face id."""
    if model in MODELS:
        return model
    for k, v in MODELS.items():
        if model == v["hf"]:
            return k
    raise SystemExit(f"unknown model {model!r}; known: {sorted(MODELS)}")


def render(model: str, tokenizer, system: str | None, user: str, assistant: str | None = None) -> str:
    """Rendered chat text. Tokenize it with add_special_tokens=False (the text already holds the BOS token)."""
    m = MODELS[short_name(model)]
    msgs = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **m["template"])
    if assistant is not None:
        text += assistant + m["end"]
    return text
