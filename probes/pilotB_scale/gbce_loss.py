"""gSASRec's gBCE loss (Petrov & Macdonald, RecSys 2023, arXiv:2308.07192).

Transcribed directly from the authors' reference implementation
(github.com/asash/gSASRec-pytorch, `train_gsasrec.py`, fetched verbatim
2026-07-15) -- NOT reimplemented from memory of the paper's equations, per
STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Stage B1's explicit warning that "a
subtly wrong loss silently invalidates the pilot." See
`verify_gbce_toy.py` for the toy-config self-consistency check required
before the real run.

Reference source (as fetched, for provenance):
    alpha = negs_per_pos / (num_items - 1)
    t = config.gbce_t
    beta = alpha * ((1 - 1/alpha)*t + 1/alpha)
    positive_probs = clamp(sigmoid(positive_logits), eps, 1-eps)
    positive_probs_adjusted = clamp(positive_probs ** (-beta), 1+eps, float64_max)
    to_log = clamp(1 / (positive_probs_adjusted - 1), eps, float64_max)
    positive_logits_transformed = log(to_log)
    logits = cat([positive_logits_transformed, negative_logits])
    loss = BCEWithLogits(logits, gt=[1,0,0,...]).mean(-1)  # averaged over 1+negs_per_pos

This module implements the SAME transform, adapted to this repo's convention
of one target per example (the reference run's fixed "last position only"
task) rather than gSASRec's own per-position-in-sequence multi-target
training -- that adaptation is a training-signal-density difference, not a
loss-formula difference, and is exactly what STEER_SCALE_DUAL_PILOT_HANDOFF.md
§4 Stage B1 asks for ("same budget/config discipline as the reference run",
i.e. keep probes/p2_amazon/train_sasrec_reference.py's architecture/task
formulation, swap only the loss).
"""
import torch
import torch.nn.functional as F


def gbce_beta(negs_per_pos: int, n_items: int, t: float) -> float:
    alpha = negs_per_pos / (n_items - 1)
    beta = alpha * ((1 - 1 / alpha) * t + 1 / alpha)
    return beta


def gbce_loss(positive_logits, negative_logits, negs_per_pos, n_items, t, eps=1e-10):
    """positive_logits: (B,) or (B,1). negative_logits: (B, negs_per_pos).
    Returns scalar loss, mean over (1+negs_per_pos) per example then over batch --
    matches the reference's `.mean(-1)` per-position reduction (no sequence/mask
    dimension here since we operate at the single "last position" target).
    """
    beta = gbce_beta(negs_per_pos, n_items, t)
    pos = positive_logits.reshape(-1, 1).to(torch.float64)
    neg = negative_logits.to(torch.float64)

    positive_probs = torch.clamp(torch.sigmoid(pos), eps, 1 - eps)
    positive_probs_adjusted = torch.clamp(positive_probs.pow(-beta), 1 + eps,
                                           torch.finfo(torch.float64).max)
    to_log = torch.clamp(1.0 / (positive_probs_adjusted - 1), eps, torch.finfo(torch.float64).max)
    positive_logits_transformed = to_log.log()

    logits = torch.cat([positive_logits_transformed, neg], dim=-1)
    gt = torch.zeros_like(logits)
    gt[:, 0] = 1.0
    loss_per_example = F.binary_cross_entropy_with_logits(logits.float(), gt.float(), reduction='none').mean(-1)
    return loss_per_example.mean(), beta
