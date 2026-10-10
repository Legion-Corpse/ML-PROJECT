"""Model loading that behaves the same on transformers 4.x and 5.x."""

from __future__ import annotations


def _dtype_kwarg(torch_dtype) -> dict:
    import transformers
    from packaging.version import Version

    # `dtype=` replaced `torch_dtype=` in 4.56. Older versions silently ignore an unknown `dtype`
    # (loading fp32, which would not fit a 7B model on a T4), so pick the keyword by version.
    if Version(transformers.__version__) >= Version("4.56"):
        return {"dtype": torch_dtype}
    return {"torch_dtype": torch_dtype}


def default_device_map(role: str):
    import torch

    if not torch.cuda.is_available():
        return None
    # The 1.5B small model fits on one T4; the 7B large model is split across both.
    return {"": 0} if role == "small" else "auto"


def load_model(model_id: str, role: str, dtype: str = "float16", device_map="default"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if device_map == "default":
        device_map = default_device_map(role)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, device_map=device_map, **_dtype_kwarg(getattr(torch, dtype))
    )
    model.eval()
    return model, tokenizer
