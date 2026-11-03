"""Generation and feature extraction on a tiny random model (no downloads needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from cascade_shift.generation.features import extract_features  # noqa: E402
from cascade_shift.generation.generate import generate_answers, generate_samples, truncate_answer_ids  # noqa: E402
from cascade_shift.generation.prompts import FEWSHOT, SYSTEM_PROMPT, build_messages, render_prompt  # noqa: E402

WORDS = ["system", "user", "assistant", ":", "what", "is", "the", "capital", "of", "france", "paris",
         "mars", "who", "wrote", "it", "?", "answer", "a", "b", "c", "d", "e"]


@pytest.fixture(scope="module")
def tiny():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "\n": 3}
    vocab.update({w: i + 4 for i, w in enumerate(WORDS)})
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(" ", behavior="removed"),
        pre_tokenizers.Split("\n", behavior="isolated"),
    ])
    tk.decoder = decoders.WordPiece(prefix="##")  # joins tokens with spaces
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]")
    tok.chat_template = (
        "{% for m in messages %}{{ m['role'] }} : {{ m['content'] }} \n {% endfor %}"
        "{% if add_generation_prompt %}assistant : {% endif %}"
    )
    tok.padding_side = "left"

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      pad_token_id=0, eos_token_id=1, bos_token_id=None)
    model = LlamaForCausalLM(cfg).eval()
    return model, tok


def test_messages_structure():
    msgs = build_messages(" What is X? ")
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert [m["role"] for m in msgs[1:]] == ["user", "assistant"] * len(FEWSHOT) + ["user"]
    assert msgs[-1]["content"] == "What is X?"


def test_truncate_answer_ids():
    table = {1: "Paris", 2: " ", 3: "\n", 4: "France", 9: "<eos>"}
    decode = lambda ids: "".join(table[i] for i in ids)  # noqa: E731
    assert truncate_answer_ids([2, 3, 1, 4, 3, 1], decode, {9}) == [1, 4]  # skip leading whitespace, stop at newline
    assert truncate_answer_ids([1, 9, 4], decode, {9}) == [1]
    assert truncate_answer_ids([9], decode, {9}) == []


def test_generation_is_batch_invariant_and_ordered(tiny):
    model, tok = tiny
    qs = ["what is the capital of france ?", "who wrote it ?", "what is mars ?", "a b c d e ?", "what ?"]
    prompts = [render_prompt(tok, q) for q in qs]
    one = generate_answers(model, tok, prompts, batch_size=1, max_new_tokens=8)
    many = generate_answers(model, tok, prompts, batch_size=3, max_new_tokens=8)
    assert [r["answer_ids"] for r in one] == [r["answer_ids"] for r in many]
    for r, p in zip(one, prompts):
        assert tok.decode(r["prompt_ids"]) == tok.decode(tok(p, add_special_tokens=False).input_ids)
        assert len(r["answer_ids"]) <= 8 and 0 not in r["answer_ids"] and 1 not in r["answer_ids"]


def _naive(model, prompt, answer, layers):
    with torch.no_grad():
        out = model(torch.tensor([prompt + answer]), output_hidden_states=True)
    p, a = len(prompt), len(answer)
    feats = np.stack([np.stack([h[0, p - 1].numpy(), h[0, p + a - 1].numpy(), h[0, p:p + a].mean(0).numpy()])
                      for h in (out.hidden_states[k] for k in layers)])
    logp = torch.log_softmax(out.logits[0], -1)
    tok_lp = np.array([logp[p + m - 1, answer[m]].item() for m in range(a)])
    return feats, tok_lp


def test_features_match_unpadded_single_pass(tiny):
    model, _ = tiny
    rng = np.random.default_rng(0)
    prompts = [rng.integers(4, 26, size=n).tolist() for n in (7, 12, 5, 9)]
    answers = [rng.integers(4, 26, size=n).tolist() for n in (3, 1, 6, 2)]
    layers = (1, 2, 4)
    feats, stats = extract_features(model, prompts, answers, layers, batch_size=3, pad_id=0)
    assert feats.shape == (4, 3, 3, 32) and feats.dtype == np.float16
    for i in range(4):
        ref, tok_lp = _naive(model, prompts[i], answers[i], layers)
        np.testing.assert_allclose(feats[i].astype(np.float32), ref, atol=2e-3, rtol=2e-3)
        assert stats["mean_logprob"][i] == pytest.approx(tok_lp.mean(), abs=1e-4)
        assert stats["min_logprob"][i] == pytest.approx(tok_lp.min(), abs=1e-4)
        assert stats["first_logprob"][i] == pytest.approx(tok_lp[0], abs=1e-4)
    assert not stats["empty"].any() and not stats["nonfinite"].any()


def test_empty_answer_falls_back_to_prompt_state(tiny):
    model, _ = tiny
    feats, stats = extract_features(model, [[5, 6, 7]], [[]], (2,), batch_size=1, pad_id=0)
    assert stats["empty"][0] and np.isnan(stats["mean_logprob"][0])
    assert np.array_equal(feats[0, 0, 0], feats[0, 0, 1]) and np.array_equal(feats[0, 0, 0], feats[0, 0, 2])


def test_samples_shape_order_and_seed(tiny):
    model, tok = tiny
    prompts = [render_prompt(tok, q) for q in ["what is mars ?", "who wrote it ?", "what ?"]]
    a = generate_samples(model, tok, prompts, n_samples=4, temperature=1.0, batch_size=2, max_new_tokens=6)
    b = generate_samples(model, tok, prompts, n_samples=4, temperature=1.0, batch_size=2, max_new_tokens=6)
    assert [len(x) for x in a] == [4, 4, 4] and a == b


def test_judge_probabilities_are_batch_invariant(tiny):
    from cascade_shift.generation.judge import answer_token_ids, judge_prompt, judge_yes_probability

    model, tok = tiny
    prompts = [judge_prompt(tok, "what is mars ?", ["mars"], p) for p in ("mars", "who", "a b c", "")]
    one = judge_yes_probability(model, tok, prompts, batch_size=1)
    many = judge_yes_probability(model, tok, prompts, batch_size=3)
    assert all(0.0 <= p <= 1.0 for p in one)
    assert np.allclose(one, many, atol=1e-5)
    assert answer_token_ids(tok, ["YES"])  # the word maps to at least one token id
