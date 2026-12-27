"""BERT4Rec architecture + cloze helpers, COPIED into this repository for CONTROL-T2 S5
(backbone-agnosticism test). Isolation rule (README): utilities from the read-only EACA_Onion
repo are copied here with an origin comment, never imported across repos.

ORIGIN: EACA_Onion/src/train_neural_baselines.py (read 2026-07-19; EACA_Onion
is not a git repo, no commit hash -- see legacy_io/PROVENANCE.md). The BERT4Rec class, cloze_mask,
and _append_mask are reproduced VERBATIM (only reformatted); `forward` is added so the model is a
drop-in for the control harness (common2.score_curve etc. call `model(seq)` and expect next-item
logits over items [0..n_items]). Tuned config recovered from EACA's saved predictions pkl cfg:
hidden=128, lr=5e-4, mask_prob=0.3, blocks=2, heads=2, dropout=0.2.

NOTE: the S5 backbone is trained FRESH on this repository's OWN M4A splits (legacy_io.load_split /
train_plain_sasrec.to_tensors -> item_seq), NOT loaded from EACA (different item-id space). Only the
architecture is reused, so the resulting logits live in the same item space as the W1a attribute
vectors / genre vocab / score cache the control layer needs.
"""
import torch
import torch.nn as nn

MAX_LEN = 50


class BERT4Rec(nn.Module):
    """Bidirectional cloze encoder. mask token id = n_items+1. Scoring: append a mask at a new
    trailing position and read its next-item distribution over items [0..n_items]."""

    def __init__(self, n_items, hidden=128, blocks=2, heads=2, dropout=0.2, max_len=MAX_LEN):
        super().__init__()
        self.n_items = n_items
        self.mask_id = n_items + 1
        self.item_emb = nn.Embedding(n_items + 2, hidden, padding_idx=0)   # +mask token
        self.pos_emb = nn.Embedding(max_len, hidden)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(hidden, eps=1e-12)
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout,
                                           batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, blocks)
        self.max_len = max_len

    def encode(self, seq):
        B, L = seq.shape
        pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
        x = self.item_emb(seq) + self.pos_emb(pos)
        x = self.ln(self.drop(x))
        pad_mask = (seq == 0)
        return self.encoder(x, src_key_padding_mask=pad_mask)     # bidirectional, no causal mask

    def logits_at(self, seq, position_index):
        h = self.encode(seq)
        sel = h[:, position_index, :]
        return sel @ self.item_emb.weight[:self.n_items + 1].t()   # exclude mask token from candidates

    def cloze_logits(self, masked_seq):
        """Full-position logits for cloze training: (B, L, n_items+1)."""
        h = self.encode(masked_seq)
        return h @ self.item_emb.weight[:self.n_items + 1].t()

    def forward(self, seq):
        """Drop-in next-item scoring for the control harness: append mask, read trailing position.
        Returns (B, n_items+1) logits (index 0 = pad, caller masks it)."""
        return self.logits_at(_append_mask(seq, self.mask_id), -1)


def _append_mask(seq, mask_id):
    """Shift left by one, drop oldest, append mask at trailing position (VERBATIM from EACA)."""
    out = torch.empty_like(seq)
    out[:, :-1] = seq[:, 1:]
    out[:, -1] = mask_id
    return out


def cloze_mask(seq, mask_id, mask_prob, n_items, gen):
    """Random cloze masking on non-pad positions (VERBATIM from EACA). Returns (masked_seq, labels)
    where labels == 0 for non-predicted positions."""
    labels = torch.zeros_like(seq)
    non_pad = seq > 0
    probs = torch.rand(seq.shape, generator=gen, device=seq.device)
    pick = non_pad & (probs < mask_prob)
    rows_with_none = (pick.sum(1) == 0) & non_pad.any(1)
    if rows_with_none.any():
        for r in torch.nonzero(rows_with_none).flatten():
            idxs = torch.nonzero(seq[r] > 0).flatten()
            j = idxs[torch.randint(len(idxs), (1,), generator=gen, device=seq.device)]
            pick[r, j] = True
    labels[pick] = seq[pick]
    masked = seq.clone()
    masked[pick] = mask_id
    return masked, labels
