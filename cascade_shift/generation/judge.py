"""LLM-judge grading: does a short answer give the same answer as one of the references?

The judge reads the question, the reference answers and the proposed answer and is asked to reply YES or
NO. Its verdict is the probability of YES against NO for the first reply token, from one forward pass
(no sampling), so it is deterministic and cheap.
"""

from __future__ import annotations

from collections.abc import Sequence

JUDGE_SYSTEM = (
    "You grade short answers to quiz questions. A proposed answer is correct if it gives the same answer "
    "as one of the reference answers. Different wording, synonyms, abbreviations, singular or plural forms "
    "and extra details that do not change the answer are fine. An answer that is wrong, that names several "
    "different answers, or that only restates the question is incorrect. Reply with YES or NO only."
)


def judge_messages(question: str, golds: Sequence[str], pred: str) -> list[dict[str, str]]:
    refs = "; ".join(g for g in golds[:10] if g)
    user = f"Question: {question.strip()}\nReference answers: {refs}\nProposed answer: {pred.strip() or '(empty)'}\nIs the proposed answer correct?"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def judge_prompt(tokenizer, question: str, golds: Sequence[str], pred: str) -> str:
    return tokenizer.apply_chat_template(judge_messages(question, golds, pred), tokenize=False, add_generation_prompt=True)


def answer_token_ids(tokenizer, words: Sequence[str]) -> list[int]:
    """First token id of each spelling variant (with and without a leading space), de-duplicated."""
    ids = []
    for w in words:
        for text in (w, " " + w):
            toks = tokenizer(text, add_special_tokens=False).input_ids
            if toks and toks[0] not in ids:
                ids.append(toks[0])
    return ids


def judge_yes_probability(model, tokenizer, prompts: Sequence[str], batch_size: int) -> list[float]:
    """P(YES) / (P(YES) + P(NO)) for the first reply token of every prompt (input order)."""
    import torch

    yes = answer_token_ids(tokenizer, ["YES", "Yes", "yes"])
    no = answer_token_ids(tokenizer, ["NO", "No", "no"])
    out: list[float] = [0.0] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()  # left padding: the last position is the next token
        p = torch.softmax(logits, dim=-1)
        py, pn = p[:, yes].sum(-1), p[:, no].sum(-1)
        for row, i in enumerate(idx):
            out[i] = float(py[row] / (py[row] + pn[row]).clamp_min(1e-12))
    return out
