"""Batched greedy generation (METHODOLOGY §8)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from cascade_shift.config import MAX_NEW_TOKENS


def stop_token_ids(model, tokenizer) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) if eos is not None else set()
    for t in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        if t is not None:
            ids.add(int(t))
    return ids


def truncate_answer_ids(ids: Sequence[int], decode: Callable[[list[int]], str], stop_ids: set[int]) -> list[int]:
    """Answer tokens: skip leading whitespace tokens, stop at EOS/pad or the first token with a newline."""
    out: list[int] = []
    for t in ids:
        if t in stop_ids:
            break
        piece = decode([t])
        if not out and not piece.strip():
            continue
        if "\n" in piece:
            break
        out.append(int(t))
    return out


def generate_answers(model, tokenizer, prompts: Sequence[str], batch_size: int,
                     max_new_tokens: int = MAX_NEW_TOKENS) -> list[dict]:
    """Greedy answers for `prompts` (returned in input order).

    Each result has: prompt_ids, answer_ids, pred (answer text), raw_gen (full decoded generation).
    Sampling parameters are unset and repetition_penalty is forced to 1.0, overriding model defaults
    (Qwen2.5 ships repetition_penalty=1.05, which would otherwise alter greedy decoding).
    """
    import torch

    stops = stop_token_ids(model, tokenizer)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
    lengths = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lengths[i])  # longest first: OOM shows up early
    results: list[dict | None] = [None] * len(prompts)

    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        for row, i in enumerate(idx):
            prompt_ids = enc["input_ids"][row][enc["attention_mask"][row].bool()].tolist()
            answer_ids = truncate_answer_ids(gen[row], decode, stops)
            results[i] = {
                "prompt_ids": prompt_ids,
                "answer_ids": answer_ids,
                "pred": tokenizer.decode(answer_ids, skip_special_tokens=True).strip(),
                "raw_gen": tokenizer.decode(gen[row], skip_special_tokens=True),
            }
    return results  # type: ignore[return-value]


def generate_samples(model, tokenizer, prompts: Sequence[str], n_samples: int, temperature: float,
                     batch_size: int, max_new_tokens: int = MAX_NEW_TOKENS, seed: int = 0) -> list[list[str]]:
    """`n_samples` sampled answers per prompt (multinomial sampling at `temperature`, top-p and top-k
    disabled), truncated like the greedy answers. Used for the semantic-entropy baseline."""
    import torch

    stops = stop_token_ids(model, tokenizer)
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
    results: list[list[str]] = [[] for _ in prompts]
    for start in range(0, len(prompts), batch_size):
        idx = list(range(start, min(start + batch_size, len(prompts))))
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        torch.manual_seed(seed + start)
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=1.0,
                top_k=0, num_return_sequences=n_samples, repetition_penalty=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        for row, ids in enumerate(gen):
            answer = truncate_answer_ids(ids, decode, stops)
            results[idx[row // n_samples]].append(tokenizer.decode(answer, skip_special_tokens=True).strip())
    return results
