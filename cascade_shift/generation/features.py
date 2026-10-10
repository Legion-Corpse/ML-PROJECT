"""Teacher-forced hidden-state extraction for the small model (METHODOLOGY §3, §8).

For each query, the prompt tokens plus the generated answer tokens are run through the model once.
Per selected layer we keep three poolings (config.POOLINGS):
  prompt_last  state at the last prompt token (pre-generation signal)
  answer_last  state at the last answer token
  answer_mean  mean state over the answer tokens
For an empty answer, the two answer poolings fall back to prompt_last (flagged as `empty`).
Also returns answer-token log-probabilities from the same pass.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def extract_features(model, prompt_ids: Sequence[Sequence[int]], answer_ids: Sequence[Sequence[int]],
                     layers: Sequence[int], batch_size: int, pad_id: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Returns (features [N, len(layers), 3, d] float16, stats dict of length-N arrays)."""
    import torch

    base = model.get_decoder()
    head = model.get_output_embeddings()
    n = len(prompt_ids)
    d = model.config.hidden_size
    feats = np.zeros((n, len(layers), 3, d), dtype=np.float16)
    stats = {k: np.full(n, np.nan) for k in ("mean_logprob", "min_logprob", "first_logprob")}
    stats["n_answer_tokens"] = np.zeros(n, dtype=np.int32)
    stats["empty"] = np.zeros(n, dtype=bool)
    stats["nonfinite"] = np.zeros(n, dtype=bool)

    order = sorted(range(n), key=lambda i: -(len(prompt_ids[i]) + len(answer_ids[i])))
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        seqs = [list(prompt_ids[i]) + list(answer_ids[i]) for i in idx]
        width = max(len(s) for s in seqs)
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for row, seq in enumerate(seqs):  # right padding: real tokens keep positions 0..len-1
            ids[row, : len(seq)] = torch.tensor(seq)
            mask[row, : len(seq)] = 1
        dev = model.get_input_embeddings().weight.device
        with torch.no_grad():
            out = base(input_ids=ids.to(dev), attention_mask=mask.to(dev), output_hidden_states=True)
        hidden = [out.hidden_states[layer].float().cpu().numpy() for layer in layers]  # one copy per layer

        for row, i in enumerate(idx):
            p, a = len(prompt_ids[i]), len(answer_ids[i])
            stats["n_answer_tokens"][i] = a
            stats["empty"][i] = a == 0
            for j, h in enumerate(hidden):
                prompt_last = h[row, p - 1]
                if a:
                    feats[i, j, 0] = prompt_last
                    feats[i, j, 1] = h[row, p + a - 1]
                    feats[i, j, 2] = h[row, p : p + a].mean(0)
                else:
                    feats[i, j, :] = prompt_last
            if a:
                # logits at position k predict token k+1, so answer token p+m is scored at p+m-1
                last = out.last_hidden_state[row, p - 1 : p + a - 1].to(head.weight.device)
                with torch.no_grad():
                    logp = torch.log_softmax(head(last).float(), dim=-1)
                target = torch.tensor(answer_ids[i], device=logp.device)
                tok_lp = logp[torch.arange(a, device=logp.device), target].cpu().numpy()
                stats["mean_logprob"][i] = tok_lp.mean()
                stats["min_logprob"][i] = tok_lp.min()
                stats["first_logprob"][i] = tok_lp[0]
            stats["nonfinite"][i] = not np.isfinite(feats[i].astype(np.float32)).all()
    return feats, stats
