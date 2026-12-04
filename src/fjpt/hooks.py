"""Score real continuation tokens through a host's native CausalLM forward."""

from bisect import bisect_left
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Chunk:
    tokens: slice
    response: list[int]
    probes: list[int]
    references: slice


@dataclass
class Batch:
    ids: torch.Tensor
    valid: torch.Tensor
    response_row: torch.Tensor
    response_pos: torch.Tensor
    row: torch.Tensor
    pos: torch.Tensor
    target: torch.Tensor
    group: torch.Tensor
    counts: torch.Tensor
    probe_owner: torch.Tensor
    probe_counts: torch.Tensor
    chunks: list[Chunk]

    @property
    def size(self):
        return len(self.ids)


@dataclass
class Score:
    nll: torch.Tensor  # (examples, context/food)
    kl: torch.Tensor   # (examples,)
    reference: torch.Tensor | None = None
    token_top_error: torch.Tensor | None = None  # (response tokens, hidden size)


def padded(rows, pad, device):
    width = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
    ends = torch.tensor([len(r) - 1 for r in rows], device=device)
    return ids, torch.arange(width, device=device)[None] <= ends[:, None], ends


def batch_for(examples, pad, device, lm_chunk):
    rows, addresses, positions, targets, groups = [], [], [], [], []
    responses, probes, owners, counts = [], [], [], []
    for i, example in enumerate(examples):
        ids, cut = example["ids"], example["cut"]
        if not 1 <= cut < len(ids):
            raise ValueError(f"Invalid continuation boundary in example {i}")
        rows.append(ids)
        first = len(targets)
        length = len(ids) - 1
        addresses.extend([i] * length)
        positions.extend(range(length))
        targets.extend(ids[1:])
        groups.extend([2 * i] * (cut - 1))
        groups.extend([2 * i + 1] * (len(ids) - cut))
        counts.extend((cut - 1, len(ids) - cut))
        responses.extend(range(first + cut - 1, first + length))
        count = min(5, length)
        anchors = {j * length // count for j in range(count)} | {cut - 1}
        probes.extend(first + j for j in sorted(anchors))
        owners.extend([i] * len(anchors))

    ids, valid, _ = padded(rows, pad, device)
    chunks = []
    for start in range(0, len(targets), lm_chunk):
        stop = min(start + lm_chunk, len(targets))
        lo, hi = bisect_left(probes, start), bisect_left(probes, stop)
        response_lo, response_hi = bisect_left(responses, start), bisect_left(responses, stop)
        chunks.append(Chunk(
            slice(start, stop), [k - start for k in responses[response_lo:response_hi]],
            [k - start for k in probes[lo:hi]], slice(lo, hi),
        ))
    row, pos, target, group = torch.tensor([addresses, positions, targets, groups], device=device)
    probe_owner = torch.tensor(owners, device=device)
    response = torch.tensor(responses, device=device)
    return Batch(ids, valid, row[response], pos[response], row, pos, target, group,
                 torch.tensor(counts, device=device).clamp_min(1), probe_owner,
                 torch.bincount(probe_owner, minlength=len(examples)).clamp_min(1), chunks)


def hidden_forward(model, ids, valid):
    """Intercept the public output head just for this forward."""
    head = model.get_output_embeddings()
    original = head.__dict__.get("forward")
    hidden = None

    def intercept(*args, **kwargs):
        nonlocal hidden
        hidden = args[0] if args else next(v for v in kwargs.values() if torch.is_tensor(v))
        return hidden.new_zeros((*hidden.shape[:-1], 1))

    head.forward = intercept
    try:
        model(input_ids=ids, attention_mask=valid, use_cache=False)
    finally:
        if original is None:
            del head.forward
        else:
            head.forward = original
    if hidden is None or hidden.shape[:-1] != ids.shape:
        raise ValueError("CausalLM output head must receive one hidden state per input token")
    return hidden


def head_logits(model, hidden):
    logits = model.get_output_embeddings()(hidden)
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    if cap is not None:
        logits = (logits / cap).tanh() * cap
    return logits


def score_hidden(model, batch, hidden, keep_reference=False, reference=None, capture_error=False):
    sums = hidden.new_zeros(2 * batch.size, dtype=torch.float32)
    kl = sums.new_zeros(batch.size)
    saved = []
    errors = []
    lm_w = model.get_output_embeddings().weight if capture_error else None
    if lm_w is not None and lm_w.shape[1] != hidden.shape[-1]:
        lm_w = lm_w.T
    cap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    for chunk in batch.chunks:
        sl = chunk.tokens
        row, target = batch.row[sl], batch.target[sl]
        logits = head_logits(model, hidden[row, batch.pos[sl]])
        logp = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        nll = -logp.gather(1, target[:, None]).squeeze(1)
        sums.index_add_(0, batch.group[sl], nll)

        if capture_error and chunk.response:
            idx = chunk.response
            probs = logp[idx].exp()
            target_w = lm_w[target[idx]].float()
            if cap is not None:
                slope = 1.0 - (logits[idx].float() / cap).square()
                probs.mul_(slope)
                target_w.mul_(slope.gather(1, target[idx, None]))
            local_error = (probs.to(lm_w.dtype) @ lm_w).float() - target_w
            errors.append(local_error)

        if chunk.probes and (reference is not None or keep_reference):
            trial = logp[chunk.probes]
            if keep_reference:
                saved.append(trial)
            if reference is not None:
                old = reference[chunk.references]
                forward_kl = (old.exp() * (old - trial)).sum(-1)
                kl.index_add_(0, batch.probe_owner[chunk.references], forward_kl)

    return Score((sums / batch.counts).view(batch.size, 2),
                 (kl / batch.probe_counts).clamp_min(0),
                 torch.cat(saved) if saved else None, torch.cat(errors) if errors else None)


def forward(model, batch, weights=None, keep_reference=False, capture_error=False):
    if weights is None:
        hidden = hidden_forward(model, batch.ids, batch.valid)
    else:
        with weights.capture(batch, capture_error):
            hidden = hidden_forward(model, batch.ids, batch.valid)
    score = score_hidden(model, batch, hidden, keep_reference=keep_reference, capture_error=capture_error)
    if weights is not None:
        weights.difficulty = score.nll[:, 1]
    return score


def paired_forward(model, batch, weights, waves, alpha, reference, wave_batch):
    scores, responses = [], []
    for start in range(0, waves.count, wave_batch):
        stop = min(start + wave_batch, waves.count)
        groups = 2 * (stop - start)
        with weights.trial(waves, start, stop, alpha, batch.ids.numel()):
            hidden = hidden_forward(model, batch.ids.repeat(groups, 1), batch.valid.repeat(groups, 1))
        hidden = hidden.unflatten(0, (groups, batch.size))
        measured = min(stop, waves.probe_count) - start
        if measured > 0:
            plus = hidden[:2 * measured:2, batch.response_row, batch.response_pos]
            minus = hidden[1:2 * measured:2, batch.response_row, batch.response_pos]
            delta = (plus.float() - minus.float()) / (2.0 * alpha)
            responses.append(delta @ weights.q_top)
            del plus, minus, delta
        for candidate in hidden:
            scores.append(score_hidden(model, batch, candidate, reference=reference))
        del candidate, hidden
    return scores, torch.cat(responses)


def judge(baseline, score, context_weight, action_weight):
    context, food = ((baseline.nll - score.nll) / baseline.nll.detach().clamp_min(0.5)).T
    total = food + context_weight * context - action_weight * score.kl
    return torch.stack((total, food, context, score.kl))
