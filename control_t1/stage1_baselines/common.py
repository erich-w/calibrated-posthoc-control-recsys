"""CONTROL_T1_HANDOFF.md §1 Stage 1: shared request panel, match-score
construction, and baseline scoring helpers for B-lambda and B-filter.

REQUEST GRAMMAR (pre-registered here, per the handoff's "list them in the
Stage-1 script docstring BEFORE running"): a request is a set of (attribute,
target, strength s in [0,1]) triples. For B-lambda, s maps to lambda via ONE
FIXED, SHARED linear rule -- lambda_a(s) = s * lambda_full_a -- where
lambda_full_a is a single scalar PER ATTRIBUTE TYPE (genre / novelty_tier /
va), computed once (generalizing eval_w1b_frontier.py's proven full-catalog
worst-case-spread construction from a single attribute (genre) to all three).
This is deliberately the simplest possible "one global lambda table" -- Stage
1 exists to find out whether even this simple, defensible table is already
miscalibrated; a calibrator is Stage 2's job, licensed only if Gate C1 fires.
S_GRID is the same 11-point grid for every attribute value of every type.

MATCH SCORE per attribute type (match_a(item) in [0,1], the "match_a" in
score' = score + sum_a lambda_a * match_a):
  - genre, novelty_tier (categorical): match_a(item) = 1[lookup[item] == target]
    (binary; identical construction to eval_w1b_frontier.py's genre re-ranker).
  - va (continuous): match_a(item) = max(0, 1 - dist(item, target) / R_target),
    where R_target is chosen once (per V/A panel point, at Stage-0-setup time)
    as the distance to the ~1500th-nearest valid item -- i.e. the V/A "pool"
    for match purposes IS the set of items within R_target, continuously
    weighted by closeness inside it, exactly 0 outside it (including all
    5,661 items with no lyrics-sentiment data, which can never match any V/A
    request by construction). Pool size ~1500 sits inside the observed genre
    pool size range (548-4219), keeping the three attribute types comparable
    in "how much of the catalog a single-attribute steer can reach."

CANDIDATE-SET / MEMORY NOTE: because match_a is realized as a DENSE
(n_items+1,) tensor per attribute VALUE (cheap: ~56KB float32, ~4MB for all
19 values combined, resident on GPU for the whole Stage-1 run), score' =
logits + sum(lambda_a * match_a) is computed EXACTLY via direct broadcast
over the already-in-memory (batch<=1024, n_items+1) per-batch logits tensor,
then torch.topk(10) -- no separate "top-2000 union pool" candidate-set
reduction is needed here (that trick, used in eval_w1b_frontier.py, exists
to avoid an O(n_items) per-genre mask-and-topk when genre count is large;
here the whole scored tensor is already catalog-sized and transient, so
adding a dense boost vector before one topk call is both exact and cheaper
than building a separate candidate set). Nothing is ever accumulated beyond
one batch: this is the same "per-batch logits -> topk -> discard" pattern as
every prior training/eval script in this repo.

B-FILTER (hard filter cascade, no strength dial by design -- this is the
diagnostic point: B-filter has no continuous knob, unlike B-lambda): for a
request with attributes [a1..ak] (declaration order = cascade priority, most
important first), try the FULL intersection of match-nonzero masks; if fewer
than 10 catalog items survive, drop the LAST attribute and retry; continue
until >=10 items survive or the attribute list is exhausted (falls back to
the unfiltered catalog, i.e. plain backbone ranking). This is entirely
catalog-level (item -> passes-filter), independent of s or of any individual
test example, so it is computed ONCE per request and then applied identically
to every batch's logits via a single boolean mask.

COMPOSED REQUEST PANEL (pre-registered here, per the handoff's instruction to
list composed requests in the docstring before running). Every pair/triple
below is a HYPOTHESIS about genre-mood-popularity association (music-
stereotype based, e.g. "punk associates with high arousal"), NOT a verified
fact about this catalog -- Stage 1's own numbers (per-attribute pool overlap,
achieved joint satisfaction) are the actual empirical check; a pair labeled
"tension" here that turns out empirically compatible (or vice versa) is
itself a reportable, honest finding, not a panel-design error.

Two-attribute (12), frequency-stratified across all three pairwise attribute-
type combinations:
  genre x va (6):
    1. (punk, EXT_HIGH_A)        -- compatible hypothesis (aggressive/energetic)
    2. (punk, LVLA)               -- tension hypothesis (punk vs. sad/calm)
    3. (soul, HVLA)                -- compatible hypothesis (warm, calmer)
    4. (soul, LVHA)                -- tension hypothesis (soul vs. tense/angry)
    5. (electronic, HVHA)          -- compatible hypothesis (dance/upbeat)
    6. (singer-songwriter, EXT_HIGH_A) -- tension hypothesis (mellow vs. high-arousal)
  genre x novelty_tier (3):
    7. (pop, HEAD)                 -- compatible hypothesis (pop skews popular)
    8. (pop, TAIL)                 -- tension hypothesis (pop vs. rare)
    9. (punk, TAIL)                -- compatible hypothesis (punk is a niche pool)
  va x novelty_tier (3):
    10. (HVHA, HEAD)               -- compatible hypothesis (upbeat mainstream hits)
    11. (LVLA, TAIL)                -- compatible hypothesis (melancholic niche tracks)
    12. (EXT_HIGH_A, HEAD)          -- tension hypothesis (arousal extreme vs. mainstream)

Three-attribute (6), genre x va x novelty_tier:
    1. (punk, EXT_HIGH_A, TAIL)             -- compatible hypothesis
    2. (pop, HVHA, HEAD)                     -- compatible hypothesis
    3. (soul, HVLA, TORSO)                   -- compatible hypothesis
    4. (indie rock, LVLA, TAIL)              -- compatible hypothesis
    5. (electronic, LVLA, HEAD)              -- tension hypothesis (energetic genre + calm target + mainstream)
    6. (singer-songwriter, EXT_HIGH_A, HEAD) -- tension hypothesis (mellow genre + high-arousal target + mainstream)
"""
import os
import sys
import json

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'thesis_phase1', 'w1_baselines'))

from train_plain_sasrec import SASRec, CKPT_PATH as W1A_CKPT_PATH  # noqa: E402

CT1_OUT = os.path.join(REPO_ROOT, 'control_t1', 'outputs')
ATTR_LOOKUPS_NPZ = os.path.join(CT1_OUT, 'attribute_lookups.npz')
ATTR_PANEL_JSON = os.path.join(CT1_OUT, 'attribute_panel.json')
GENRE_VOCAB_PATH = os.path.join(REPO_ROOT, 'outputs/pilotA_genre_vocab.json')

PANEL_GENRES = ['pop', 'indie rock', 'electronic', 'alternative rock',
                'singer-songwriter', 'hard rock', 'soul', 'indie pop',
                'punk', 'synthpop']
NOVELTY_TIERS = ['HEAD', 'TORSO', 'TAIL']
VA_POINTS = ['HVHA', 'LVHA', 'LVLA', 'HVLA', 'EXT_HIGH_V', 'EXT_HIGH_A']

VA_POOL_TARGET_SIZE = 1500  # ~median of observed genre pool sizes (548-4219)
S_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
EVAL_BATCH = 1024

SINGLE_REQUESTS = (
    [{'id': f'genre:{g}', 'attrs': [('genre', g)]} for g in PANEL_GENRES] +
    [{'id': f'novelty_tier:{t}', 'attrs': [('novelty_tier', t)]} for t in NOVELTY_TIERS] +
    [{'id': f'va:{v}', 'attrs': [('va', v)]} for v in VA_POINTS]
)

COMPOSED_2ATTR = [
    {'id': 'c2:punk+EXT_HIGH_A', 'hypothesis': 'compatible', 'attrs': [('genre', 'punk'), ('va', 'EXT_HIGH_A')]},
    {'id': 'c2:punk+LVLA', 'hypothesis': 'tension', 'attrs': [('genre', 'punk'), ('va', 'LVLA')]},
    {'id': 'c2:soul+HVLA', 'hypothesis': 'compatible', 'attrs': [('genre', 'soul'), ('va', 'HVLA')]},
    {'id': 'c2:soul+LVHA', 'hypothesis': 'tension', 'attrs': [('genre', 'soul'), ('va', 'LVHA')]},
    {'id': 'c2:electronic+HVHA', 'hypothesis': 'compatible', 'attrs': [('genre', 'electronic'), ('va', 'HVHA')]},
    {'id': 'c2:singer-songwriter+EXT_HIGH_A', 'hypothesis': 'tension',
     'attrs': [('genre', 'singer-songwriter'), ('va', 'EXT_HIGH_A')]},
    {'id': 'c2:pop+HEAD', 'hypothesis': 'compatible', 'attrs': [('genre', 'pop'), ('novelty_tier', 'HEAD')]},
    {'id': 'c2:pop+TAIL', 'hypothesis': 'tension', 'attrs': [('genre', 'pop'), ('novelty_tier', 'TAIL')]},
    {'id': 'c2:punk+TAIL', 'hypothesis': 'compatible', 'attrs': [('genre', 'punk'), ('novelty_tier', 'TAIL')]},
    {'id': 'c2:HVHA+HEAD', 'hypothesis': 'compatible', 'attrs': [('va', 'HVHA'), ('novelty_tier', 'HEAD')]},
    {'id': 'c2:LVLA+TAIL', 'hypothesis': 'compatible', 'attrs': [('va', 'LVLA'), ('novelty_tier', 'TAIL')]},
    {'id': 'c2:EXT_HIGH_A+HEAD', 'hypothesis': 'tension', 'attrs': [('va', 'EXT_HIGH_A'), ('novelty_tier', 'HEAD')]},
]

COMPOSED_3ATTR = [
    {'id': 'c3:punk+EXT_HIGH_A+TAIL', 'hypothesis': 'compatible',
     'attrs': [('genre', 'punk'), ('va', 'EXT_HIGH_A'), ('novelty_tier', 'TAIL')]},
    {'id': 'c3:pop+HVHA+HEAD', 'hypothesis': 'compatible',
     'attrs': [('genre', 'pop'), ('va', 'HVHA'), ('novelty_tier', 'HEAD')]},
    {'id': 'c3:soul+HVLA+TORSO', 'hypothesis': 'compatible',
     'attrs': [('genre', 'soul'), ('va', 'HVLA'), ('novelty_tier', 'TORSO')]},
    {'id': 'c3:indie_rock+LVLA+TAIL', 'hypothesis': 'compatible',
     'attrs': [('genre', 'indie rock'), ('va', 'LVLA'), ('novelty_tier', 'TAIL')]},
    {'id': 'c3:electronic+LVLA+HEAD', 'hypothesis': 'tension',
     'attrs': [('genre', 'electronic'), ('va', 'LVLA'), ('novelty_tier', 'HEAD')]},
    {'id': 'c3:singer-songwriter+EXT_HIGH_A+HEAD', 'hypothesis': 'tension',
     'attrs': [('genre', 'singer-songwriter'), ('va', 'EXT_HIGH_A'), ('novelty_tier', 'HEAD')]},
]

COMPOSED_REQUESTS = COMPOSED_2ATTR + COMPOSED_3ATTR


def load_attribute_data(device):
    """Returns (lookups dict of numpy arrays, panel dict from JSON, genre name2idx)."""
    lookups = dict(np.load(ATTR_LOOKUPS_NPZ))
    with open(ATTR_PANEL_JSON) as f:
        panel = json.load(f)
    with open(GENRE_VOCAB_PATH) as f:
        vocab = json.load(f)['vocab']
    name2idx = {name: i for i, name in enumerate(vocab)}
    return lookups, panel, name2idx


def build_match_vectors(lookups, panel, name2idx, device):
    """Returns {(attr_type, value_name): float32 (n_items+1,) tensor on device},
    plus {(attr_type, value_name): float32 pool_size} and updates panel['va'][v]
    with the realized radius/pool size (written back to attribute_panel.json by
    the caller if desired -- this function is pure/no side effects on disk)."""
    n_items1 = lookups['genre_id'].shape[0]
    genre_id = lookups['genre_id']
    novelty_tier = lookups['novelty_tier']
    va = lookups['va'].astype(np.float64)
    va_valid = lookups['va_valid_mask']

    vectors = {}
    pool_sizes = {}

    for g in PANEL_GENRES:
        m = (genre_id == name2idx[g]).astype(np.float32)
        vectors[('genre', g)] = torch.tensor(m, device=device)
        pool_sizes[('genre', g)] = int(m.sum())

    tier_idx = {'HEAD': 0, 'TORSO': 1, 'TAIL': 2}
    for t in NOVELTY_TIERS:
        m = (novelty_tier == tier_idx[t]).astype(np.float32)
        vectors[('novelty_tier', t)] = torch.tensor(m, device=device)
        pool_sizes[('novelty_tier', t)] = int(m.sum())

    dist = np.full(n_items1, np.inf)
    for v in VA_POINTS:
        target = np.array(panel['va'][v]['target'])
        d = np.linalg.norm(va - target[None, :], axis=1)
        d = np.where(va_valid, d, np.inf)
        # radius = distance to the VA_POOL_TARGET_SIZE-th nearest valid item
        finite_d = np.sort(d[np.isfinite(d)])
        R = float(finite_d[min(VA_POOL_TARGET_SIZE, len(finite_d) - 1) - 1])
        match = np.clip(1.0 - d / R, 0.0, 1.0)
        match[~np.isfinite(d)] = 0.0
        vectors[('va', v)] = torch.tensor(match.astype(np.float32), device=device)
        pool_sizes[('va', v)] = int((match > 0).sum())

    return vectors, pool_sizes


def build_cascade_filter_mask(request_attrs, match_vectors, device):
    """Static (n_items+1,) boolean filter mask for B-filter's hard cascade,
    computed once per request (independent of s / test example). Declaration
    order = cascade priority (drop from the end first)."""
    attrs = list(request_attrs)
    while attrs:
        mask = None
        for (atype, aval) in attrs:
            m = match_vectors[(atype, aval)] > 0
            mask = m if mask is None else (mask & m)
        n_survive = int(mask.sum().item())
        if n_survive >= 10:
            return mask, attrs, n_survive
        attrs = attrs[:-1]
    # fully exhausted: unfiltered catalog (item 0 = pad still excluded by caller)
    full = torch.ones(match_vectors[next(iter(match_vectors))].shape[0], dtype=torch.bool, device=device)
    return full, [], int(full.sum().item())


def load_frozen_backbone(device, n_items):
    model = SASRec(n_items).to(device)
    model.load_state_dict(torch.load(W1A_CKPT_PATH, map_location=device))
    model.eval()
    return model


def item_genre_dispersion(top_item_idx_np, genre_id):
    """top_item_idx_np: (bsz, 10) 1-indexed item ids. Returns (bsz,) distinct genre counts."""
    g = genre_id[top_item_idx_np]
    return np.array([len(set(row.tolist())) for row in g], dtype=np.float64)


def item_va_dispersion(top_item_idx_np, va):
    """Mean pairwise Euclidean distance among the 10 recommended items' V/A, per example."""
    pts = va[top_item_idx_np]  # (bsz, 10, 2)
    diff = pts[:, :, None, :] - pts[:, None, :, :]
    d = np.sqrt((diff ** 2).sum(-1))  # (bsz, 10, 10)
    iu = np.triu_indices(pts.shape[1], k=1)
    return d[:, iu[0], iu[1]].mean(axis=1)
