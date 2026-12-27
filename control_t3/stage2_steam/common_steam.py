"""CONTROL-T3 Stage 2 — shared Steam control-layer harness.

The Steam analogue of control_t2/s2_amazon/common_amz.py. Reuses the generic item-kNN backbone
and sweep/lambda_full machinery from common_amz (dataset-agnostic given S + match vectors), and
supplies Steam's own match vectors for the three attribute TYPES:
  genres     (multi-label categorical): the >=300-item panel genres; match = 1[genre in item].
  price      (continuous):               log1p price percentile targets P10/P50/P90; match =
                                         max(0, 1 - |logp - target|/R), R = distance to the
                                         VA_POOL_TARGET_SIZE-th nearest price-present item; 0 for
                                         free/absent items (log-price excluded, own free band).
  pop_tier   (ordinal):                  HEAD/MID/TAIL by review-count terciles; match = 1[tier].

Control-gate eval samples (seed 1997): to keep compute comparable to Amazon (N=20,000), the SD2
gates fit on a fixed N_VAL=20,000 val sample and evaluate on a fixed N_TEST=20,000 test sample.
SD1 backbone selection uses the FULL val split for the honest HR@10 numbers.
"""
import os
import sys
import json
import pickle

import numpy as np
import scipy.sparse as sp
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "control_t2", "s2_amazon"))
from common_amz import ItemKNNBackbone, score_curve, compute_lambda_full, KTOP  # noqa: E402  generic

DATA = os.path.join(REPO, "data", "steam_processed")
OUT = os.path.join(REPO, "control_t3", "outputs")
S_CACHE = os.path.join(OUT, "sd_itemknn_S.npz")            # gitignored
LOOKUPS_NPZ = os.path.join(OUT, "sd_attribute_lookups.npz")
LOOKUPS_META = os.path.join(OUT, "sd_attribute_lookups_meta.json")

N_VAL = 20000
N_TEST = 20000
SEED = 1997
VA_POOL_TARGET_SIZE = 1500
EVAL_BATCH = 512
POP_TIERS = ["HEAD", "MID", "TAIL"]
POP_TIER_ID = {"TAIL": 1, "MID": 2, "HEAD": 3}
PRICE_POINTS = ["P10", "P50", "P90"]


def load_meta():
    return pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))


def _split(name):
    d = pickle.load(open(os.path.join(DATA, f"{name}.pkl"), "rb"))
    seqs = [ex["item_seq"][ex["item_seq"] > 0].astype(np.int64) for ex in d]
    tgt = np.array([int(ex["target"][0]) for ex in d], dtype=np.int64)
    return seqs, tgt


def full_split(name):
    return _split(name)


def sample_split(name, n_sample):
    seqs, tgt = _split(name)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(seqs), size=min(n_sample, len(seqs)), replace=False)
    idx.sort()
    return [seqs[i] for i in idx], tgt[idx]


def build_or_load_S(n_items1, verbose=True):
    if os.path.exists(S_CACHE):
        z = np.load(S_CACHE)
        return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    train_seqs, _ = _split("val")   # val histories = clean training portion (Amazon build class)
    nnz = sum(len(s) for s in train_seqs)
    rows = np.empty(nnz, dtype=np.int64); cols = np.empty(nnz, dtype=np.int64); p = 0
    for u, s in enumerate(train_seqs):
        k = len(s); rows[p:p+k] = u; cols[p:p+k] = s; p += k
    X = sp.csr_matrix((np.ones(nnz, dtype=np.float32), (rows, cols)), shape=(len(train_seqs), n_items1))
    X.sum_duplicates(); X.data[:] = 1.0
    C = (X.T @ X).tocsr().astype(np.float32)
    freq = C.diagonal().copy(); C.setdiag(0); C.eliminate_zeros()
    inv = np.zeros(n_items1, dtype=np.float32); nz = freq > 0; inv[nz] = 1.0/np.sqrt(freq[nz])
    S = (sp.diags(inv) @ C @ sp.diags(inv)).tocsr()
    np.savez(S_CACHE, data=S.data, indices=S.indices, indptr=S.indptr, shape=np.array(S.shape))
    if verbose:
        print(f"[common_steam] S built nnz={S.nnz/1e6:.0f}M -> {S_CACHE}")
    return S


def load_lookups():
    z = dict(np.load(LOOKUPS_NPZ, allow_pickle=True))
    lmeta = json.load(open(LOOKUPS_META))
    return z, lmeta


def panel_values(lmeta):
    return lmeta["panel"]  # {'genres':[...], 'price_points':[...], 'pop_tiers':[...]}


def build_match_vectors(lookups, lmeta, device):
    """{(atype, value): float32 (n_items+1,) torch tensor} + pool sizes."""
    n1 = lookups["log_price"].shape[0]
    genre_join = lookups["genre_join"]           # per-item pipe-joined genre string
    logp = lookups["log_price"].astype(np.float64)
    pop = lookups["pop_tier"]
    present = np.isfinite(logp)
    panel = lmeta["panel"]
    vectors, pools = {}, {}

    # precompute per-item genre sets
    item_genres = [set(s.split("|")) if s else set() for s in genre_join.tolist()]
    for g in panel["genres"]:
        m = np.array([1.0 if g in ig else 0.0 for ig in item_genres], dtype=np.float32)
        vectors[("genres", g)] = torch.tensor(m, device=device); pools[("genres", g)] = int(m.sum())

    present_vals = np.sort(logp[present])
    for pp in panel["price_points"]:
        target = float(np.percentile(present_vals, int(pp[1:])))
        d = np.abs(logp - target); d[~present] = np.inf
        finite = np.sort(d[np.isfinite(d)])
        R = float(finite[min(VA_POOL_TARGET_SIZE, len(finite) - 1) - 1])
        match = np.clip(1.0 - d / max(R, 1e-9), 0.0, 1.0); match[~present] = 0.0
        vectors[("price", pp)] = torch.tensor(match.astype(np.float32), device=device)
        pools[("price", pp)] = int((match > 0).sum())

    for t in panel["pop_tiers"]:
        m = (pop == POP_TIER_ID[t]).astype(np.float32)
        vectors[("pop_tier", t)] = torch.tensor(m, device=device); pools[("pop_tier", t)] = int(m.sum())
    return vectors, pools


def single_requests(lmeta):
    panel = lmeta["panel"]
    reqs = [{"id": f"genres:{g}", "attrs": [("genres", g)]} for g in panel["genres"]]
    reqs += [{"id": f"price:{p}", "attrs": [("price", p)]} for p in panel["price_points"]]
    reqs += [{"id": f"pop_tier:{t}", "attrs": [("pop_tier", t)]} for t in panel["pop_tiers"]]
    return reqs


@torch.no_grad()
def sasrec_logits_safe(model, seq):
    """NaN-safe SASRec forward. nn.TransformerEncoder's eval-mode fast path returns NaN for
    fully-masked (fully-padded-prefix) query rows when src_key_padding_mask is used; M4A never hit
    this (all histories length-50, no padding) but Steam's variable-length histories do. Fix: build
    an additive FLOAT attn mask (causal OR padding-key), with the diagonal ALWAYS allowed so no
    query row is fully masked -> no NaN. VERIFIED bit-identical to model(seq) on unpadded rows
    (max abs diff 0.0), so it only repairs padded rows; real (last) positions are unchanged."""
    B, L = seq.shape
    pos = torch.arange(L, device=seq.device).unsqueeze(0).expand(B, L)
    x = model.ln(model.drop(model.item_emb(seq) + model.pos_emb(pos)))
    pad = (seq == 0)
    causal = torch.triu(torch.ones(L, L, device=seq.device, dtype=torch.bool), 1)
    dis = (causal.unsqueeze(0) | pad.unsqueeze(1))
    dis = dis & ~torch.eye(L, device=seq.device, dtype=torch.bool).unsqueeze(0)
    H = model.encoder.layers[0].self_attn.num_heads
    fm = torch.zeros(B, L, L, device=seq.device).masked_fill(dis, float("-inf"))
    fm = fm.unsqueeze(1).expand(B, H, L, L).reshape(B * H, L, L)
    return model.encoder(x, mask=fm)[:, -1, :] @ model.item_emb.weight.t()


class SASRecBackbone:
    """Learned SASRec backbone with the SAME interface as ItemKNNBackbone.scores_dense: given a
    list of history arrays, returns dense catalog logits (bsz, N) with pad col = -inf. NO seen-item
    exclusion (matches the M4A SASRec calibrator convention; Steam repeat rate is 0 anyway).
    Uses the NaN-safe forward (see sasrec_logits_safe)."""

    def __init__(self, model, n_items1, device, max_len=50):
        self.model = model; self.N = n_items1; self.device = device; self.max_len = max_len

    @torch.no_grad()
    def scores_dense(self, hist_batch):
        bsz = len(hist_batch)
        seq = np.zeros((bsz, self.max_len), dtype=np.int64)
        for i, s in enumerate(hist_batch):
            L = min(self.max_len, len(s))
            if L:
                seq[i, -L:] = s[-L:]
        t = torch.as_tensor(seq, device=self.device)
        logits = sasrec_logits_safe(self.model, t).float()
        logits[:, 0] = -1e30
        return logits


@torch.no_grad()
def sweep_means(backbone, seqs, targets, device, value_grids, mv, keyid):
    """Per value-key, sweep its lambda grid; backbone scores computed ONCE per batch, all values/
    lambdas swept, accumulated on GPU, synced once. value_grids/keyid: req-id -> grid / (atype,aval).
    Returns {rid: {'satisfaction' (means over grid), 'HR10' (means)}}. Shared by all SD2 gates."""
    n = len(seqs)
    accs = {rid: {"sat": torch.zeros(len(g), device=device), "hit": torch.zeros(len(g), device=device)}
            for rid, g in value_grids.items()}
    for i in range(0, n, EVAL_BATCH):
        batch = seqs[i:i + EVAL_BATCH]; bsz = len(batch)
        tgt = torch.as_tensor(targets[i:i + bsz], device=device)
        base = backbone.scores_dense(batch)
        for rid, grid in value_grids.items():
            vec = mv[keyid[rid]]
            for li, lam in enumerate(grid):
                tp = torch.topk(base + lam * vec, KTOP, dim=1).indices
                accs[rid]["sat"][li] += (vec[tp] > 0).float().mean(1).sum()
                accs[rid]["hit"][li] += (tp == tgt.unsqueeze(1)).any(1).float().sum()
        del base
    return {rid: {"satisfaction": (accs[rid]["sat"] / n).cpu().numpy(),
                  "HR10": (accs[rid]["hit"] / n).cpu().numpy(), "lambda_grid": list(g)}
            for rid, g in value_grids.items()}


def load_selected_backbone(device):
    """Load whichever backbone SD1 selected (reads sd1_backbone_selection_results.json)."""
    sel = json.load(open(os.path.join(OUT, "sd1_backbone_selection_results.json")))["selected_backbone"]
    n_items = load_meta()["n_items"]; n_items1 = n_items + 1
    if sel == "sasrec":
        return SASRecBackbone(load_sasrec_backbone(n_items, device), n_items1, device), sel, n_items1
    elif sel == "item_knn":
        return ItemKNNBackbone(build_or_load_S(n_items1), n_items1, device), sel, n_items1
    raise SystemExit(f"SD1 selected '{sel}' (popularity) — Stage 2 stopped per protocol.")


def load_sasrec_backbone(n_items, device):
    import sys as _sys
    _sys.path.insert(0, os.path.join(REPO, "thesis_phase1", "w1_baselines"))
    from train_plain_sasrec import SASRec
    model = SASRec(n_items).to(device)
    model.load_state_dict(torch.load(os.path.join(OUT, "steam_sasrec_best_state.pt"), map_location=device))
    model.eval()
    return model
