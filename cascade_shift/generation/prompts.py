"""Prompt construction (METHODOLOGY §8).

The five exemplars are hand-written rather than drawn from any dataset, so the prompt does not favour
the source distribution. Dataset questions matching an exemplar are removed in `data.splits`.
"""

from __future__ import annotations

SYSTEM_PROMPT = "Answer the question with a short answer only — a few words, no explanation."

FEWSHOT: tuple[tuple[str, str], ...] = (
    ("Which planet is known as the Red Planet?", "Mars"),
    ("Who wrote the novel Pride and Prejudice?", "Jane Austen"),
    ("In which year did the Berlin Wall fall?", "1989"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Which river flows through Cairo?", "The Nile"),
)


def build_messages(question: str) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEWSHOT:
        messages.append({"role": "user", "content": q})
        messages.append({"role": "assistant", "content": a})
    messages.append({"role": "user", "content": question.strip()})
    return messages


def render_prompt(tokenizer, question: str) -> str:
    """Chat-formatted prompt text ending with the assistant generation header."""
    return tokenizer.apply_chat_template(
        build_messages(question), tokenize=False, add_generation_prompt=True
    )
