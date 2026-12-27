"""CONTROL-T2 S2 — shared Amazon control-layer harness (item-kNN backbone).

The Amazon analogue of control_t1/stage1_baselines/common.py + stage2_components/common2.py,
but the frozen "backbone" is the SELECTED item-kNN (DECISION6 S2 backbone selection: cosine
co-occurrence, HR@10 1.3966%), not a SASRec. The steering mechanism is IDENTICAL to Phase 1:
    boosted(i) = backbone_score(i) + lambda * match_a(i),  then top-10,
    satisfaction = fraction of top-10 with match>0,  HR@10 = target in top-10.
Seen-item exclusion is part of the selected backbone's definition (it was in the backbone
selection protocol), so history items are set to -inf before top-10 here too.

Pre-registered attribute panel (mirrors Phase 1's 19 single-attribute values across three
attribute TYPES = category / brand_tier / price, analogues of genre / novelty_tier / V·A):
  category   (categorical, 11 values)  : the >=500-item L1 real categories (build_attribute_lookups)
  brand_tier (ordinal categorical, 3)  : HEAD / MID / TAIL by brand item-count
  price      (continuous, 5 points)    : log-price percentile targets P10/P30/P50/P70/P90,
                                          match = max(0, 1 - |logprice-target| / R), R = distance
                                          to the ~1500th nearest price-present item (Phase 1's
                                          VA_POOL_TARGET_SIZE convention); 0 for price-absent items.
Total = 11 + 3 + 5 = 19 single-attribute values (Phase 1 also had 19).

Eval samples (pre-registered, seed 1997): to keep compute/storage comparable to Phase 1's
15,000-example M4A test (Amazon splits are 729,576 each), the control gates fit on a random
N_VAL=20,000 VALIDATION sample and evaluate on a random N_TEST=20,000 TEST sample. Sampling is
fixed by seed BEFORE any steering (split hygiene: calibrator params fit on VAL only).

Resource safety (§0): S (item-item cosine, ~200MB) cached to a gitignored npz; per-batch dense
scores (batch x n_items) transient on GPU (~0.4GB at batch=512); no persisted user x item matrix.
"""
import os
import json
import pickle
import numpy as np
import scipy.sparse as sp
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data/amazon2023_processed/beauty_personal_care")
OUT = os.path.join(REPO, "control_t2/outputs")
LOOKUPS_NPZ = os.path.join(OUT, "s2_attribute_lookups.npz")
S_CACHE = os.path.join(OUT, "s2_itemknn_S.npz")   # gitignored (>100MB)

KTOP = 10
EVAL_BATCH = 512
N_VAL = 20000
N_TEST = 20000
SEED = 1997
VA_POOL_TARGET_SIZE = 1500
S_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

CATEGORY_PANEL = None  # filled from lookups meta at load time
BRAND_TIERS = ["HEAD", "MID", "TAIL"]      # ids 0,1,2 in brand_tier lookup
PRICE_POINTS = ["P10", "P30", "P50", "P70", "P90"]
PRICE_PCTL = {"P10": 10, "P30": 30, "P50": 50, "P70": 70, "P90": 90}


def _seqs_from(pkl):
    data = pickle.load(open(pkl, "rb"))
    seqs = [ex["item_seq"][ex["item_seq"] > 0].astype(np.int64) for ex in data]
    targets = np.array([int(np.asarray(ex["target"]).ravel()[0]) for ex in data], dtype=np.int64)
    return seqs, targets


def load_meta():
    return pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))


def build_or_load_S(n_items1, verbose=True):
    """Item-item cosine similarity from val (training) histories; cached to S_CACHE."""
    if os.path.exists(S_CACHE):
        if verbose:
            print(f"[common_amz] loading cached S from {S_CACHE}")
        z = np.load(S_CACHE)
        return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))
    if verbose:
        print("[common_amz] building item-item cosine S from val histories ...")
    train_seqs, _ = _seqs_from(os.path.join(DATA, "val.pkl"))
    nnz = sum(len(s) for s in train_seqs)
    rows = np.empty(nnz, dtype=np.int64); cols = np.empty(nnz, dtype=np.int64)
    p = 0
    for u, s in enumerate(train_seqs):
        k = len(s); rows[p:p+k] = u; cols[p:p+k] = s; p += k
    X = sp.csr_matrix((np.ones(nnz, dtype=np.float32), (rows, cols)),
                      shape=(len(train_seqs), n_items1))
    X.sum_duplicates(); X.data[:] = 1.0
    C = (X.T @ X).tocsr().astype(np.float32)
    freq = C.diagonal().copy()
    C.setdiag(0); C.eliminate_zeros()
    inv = np.zeros(n_items1, dtype=np.float32)
    nz = freq > 0; inv[nz] = 1.0 / np.sqrt(freq[nz])
    D = sp.diags(inv)
    S = (D @ C @ D).tocsr()
    np.savez(S_CACHE, data=S.data, indices=S.indices, indptr=S.indptr,
             shape=np.array(S.shape))
    if verbose:
        print(f"[common_amz] S built nnz={S.nnz/1e6:.0f}M, cached -> {S_CACHE}")
    return S


def sample_split(split, n_sample):
    """Return (seqs_list, targets) for a fixed random sample of the split."""
    seqs, targets = _seqs_from(os.path.join(DATA, f"{split}.pkl"))
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(seqs), size=min(n_sample, len(seqs)), replace=False)
    idx.sort()
    return [seqs[i] for i in idx], targets[idx]


def load_lookups():
    global CATEGORY_PANEL
    z = dict(np.load(LOOKUPS_NPZ))
    meta = json.load(open(os.path.join(OUT, "s2_attribute_lookups_meta.json")))
    CATEGORY_PANEL = meta["category_panel_values"]
    return z, meta


def build_match_vectors(lookups, device):
    """{(atype, value): float32 (n_items+1,) torch tensor on device} + pool sizes."""
    cat = lookups["category_l1_id"]
    tier = lookups["brand_tier"]
    logp = lookups["log_price"].astype(np.float64)
    present = np.isfinite(logp)
    vectors, pools = {}, {}
    for ci, cname in enumerate(CATEGORY_PANEL):
        m = (cat == ci).astype(np.float32)
        vectors[("category", cname)] = torch.tensor(m, device=device)
        pools[("category", cname)] = int(m.sum())
    for ti, tname in enumerate(BRAND_TIERS):
        m = (tier == ti).astype(np.float32)
        vectors[("brand_tier", tname)] = torch.tensor(m, device=device)
        pools[("brand_tier", tname)] = int(m.sum())
    present_vals = np.sort(logp[present])
    for pname in PRICE_POINTS:
        target = float(np.percentile(present_vals, PRICE_PCTL[pname]))
        d = np.abs(logp - target)
        d[~present] = np.inf
        finite = np.sort(d[np.isfinite(d)])
        R = float(finite[min(VA_POOL_TARGET_SIZE, len(finite) - 1) - 1])
        match = np.clip(1.0 - d / max(R, 1e-9), 0.0, 1.0)
        match[~present] = 0.0
        vectors[("price", pname)] = torch.tensor(match.astype(np.float32), device=device)
        pools[("price", pname)] = int((match > 0).sum())
    return vectors, pools


def single_requests():
    reqs = [{"id": f"category:{c}", "attrs": [("category", c)]} for c in CATEGORY_PANEL]
    reqs += [{"id": f"brand_tier:{t}", "attrs": [("brand_tier", t)]} for t in BRAND_TIERS]
    reqs += [{"id": f"price:{p}", "attrs": [("price", p)]} for p in PRICE_POINTS]
    return reqs


class ItemKNNBackbone:
    """Frozen item-kNN backbone: given a batch of user histories, returns dense catalog
    scores (bsz, n_items+1) with pad col = -inf and seen (history) items = -inf."""

    def __init__(self, S, n_items1, device):
        self.S = S
        self.N = n_items1
        self.device = device

    def scores_dense(self, hist_batch):
        """hist_batch: list of np.int arrays (history item ids). Returns torch (bsz, N)."""
        bsz = len(hist_batch)
        r, c = [], []
        for i, s in enumerate(hist_batch):
            r.extend([i] * len(s)); c.extend(s.tolist())
        Hb = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)),
                           shape=(bsz, self.N))
        dense = (Hb @ self.S).toarray()                       # (bsz, N) numpy
        t = torch.from_numpy(dense).to(self.device)
        t[:, 0] = -1e30
        for i, s in enumerate(hist_batch):                    # exclude seen items
            if len(s):
                t[i, torch.as_tensor(s, device=self.device)] = -1e30
        return t


@torch.no_grad()
def score_curve(backbone, seqs, targets, device, vec, lambda_grid):
    """Sweep ONE match vector over lambda_grid. Returns satisfaction/HR10/coverage arrays
    and per-example hit/sat matrices (nL, N). Mirrors Phase 1 common2.score_curve."""
    n = len(seqs)
    n_items = backbone.N - 1
    nL = len(lambda_grid)
    hit_all = np.zeros((nL, n), dtype=np.float32)
    sat_all = np.zeros((nL, n), dtype=np.float32)
    cov_mask = [np.zeros(backbone.N, dtype=bool) for _ in range(nL)]
    off = 0
    for i in range(0, n, EVAL_BATCH):
        batch = seqs[i:i + EVAL_BATCH]
        bsz = len(batch)
        tgt = torch.as_tensor(targets[i:i + bsz], device=device)
        base = backbone.scores_dense(batch)
        for li, lam in enumerate(lambda_grid):
            boosted = base + lam * vec
            tv, tp = torch.topk(boosted, KTOP, dim=1)
            hit = (tp == tgt.unsqueeze(1)).any(1)
            hit_all[li, off:off + bsz] = hit.cpu().numpy()
            sat_all[li, off:off + bsz] = (vec[tp] > 0).float().mean(1).cpu().numpy()
            for row in tp.cpu().numpy():
                cov_mask[li][row] = True
        off += bsz
        del base
    coverage_pct = np.array([100.0 * m[1:].sum() / n_items for m in cov_mask])
    return {"lambda_grid": list(lambda_grid), "satisfaction": sat_all.mean(1),
            "HR10": hit_all.mean(1), "coverage_pct": coverage_pct,
            "hit_per_example": hit_all, "sat_per_example": sat_all}


@torch.no_grad()
def compute_lambda_full(backbone, seqs, device, match_vectors, attr_type_of, margin=0.5):
    """lambda_full per attribute TYPE = max over the type's values of the worst-case
    (best-nonmatch score - worst-top10-match score) spread + margin, over the sample.
    Identical construction to Phase 1 eval_stage1.compute_lambda_full."""
    max_spread = {k: -float("inf") for k in match_vectors}
    n = len(seqs)
    for i in range(0, n, EVAL_BATCH):
        base = backbone.scores_dense(seqs[i:i + EVAL_BATCH])
        for key, vec in match_vectors.items():
            mask = vec > 0
            match_scores = torch.where(mask, base, torch.full_like(base, -1e30))
            nonmatch_scores = torch.where(~mask, base, torch.full_like(base, -1e30))
            val_match, _ = torch.topk(match_scores, KTOP, dim=1)
            val_nonmatch, _ = torch.topk(nonmatch_scores, 1, dim=1)
            spread = (val_nonmatch[:, 0] - val_match[:, -1]).max().item()
            if spread > max_spread[key]:
                max_spread[key] = spread
        del base
    lam_full = {}
    for key in max_spread:
        typ = attr_type_of[key]
        lam_full.setdefault(typ, -float("inf"))
        lam_full[typ] = max(lam_full[typ], max_spread[key])
    lam_full = {t: float(v + margin) for t, v in lam_full.items()}
    return lam_full, {str(k): v for k, v in max_spread.items()}
