"""Post-review check (not pre-registered): are listeners' genre profiles alike, and how similar are
the matching items that different users would be shown?

The S6 gate recorded that the genres-TFIDF signal is decorrelated from the backbone's ranking, and
its failure was put down to users sharing similar profiles. That was not measured at the time. This
script measures it on the 15,000 Music4All-Onion test users. Runs on CPU in a few minutes.
    python control_t5_review/diversity_profile_overlap.py
"""
import json
import os
import sys

import numpy as np
import torch

from local_bootstrap import REPO_ROOT, OUT_DIR, init_paths

init_paths()
sys.path.insert(0, os.path.join(REPO_ROOT, "control_t1", "stage1_baselines"))
import common as C1  # noqa: E402
from train_plain_sasrec import SASRec, to_tensors  # noqa: E402
from legacy_io.loaders import load_meta, load_split  # noqa: E402

N_PAIRS = 200_000
N_USERS = 2_000
TOP = 20


def summary(x):
    q = np.percentile(x, [5, 25, 50, 75, 95])
    return {"mean": float(np.mean(x)), "p5": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
            "p75": float(q[3]), "p95": float(q[4])}


def mean_overlap(top, rng):
    """Mean share of common items between the top-20 lists of random user pairs."""
    a, b = rng.integers(0, len(top), 20_000), rng.integers(0, len(top), 20_000)
    keep = a != b
    return float(np.mean([len(set(top[i]) & set(top[j])) / TOP for i, j in zip(a[keep], b[keep])]))


@torch.no_grad()
def main():
    rng = np.random.default_rng(1997)
    C = np.load(os.path.join(REPO_ROOT, "control_t3/outputs/s6_content_tfidf.npz"), allow_pickle=True)["C"]
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-8)  # as in gate_s6_external_diversity.py
    seq = to_tensors(load_split("test"))[0]
    s = seq.numpy()
    m = s != 0
    prof = np.stack([Cn[r[k]].mean(0) for r, k in zip(s, m)])
    prof /= np.linalg.norm(prof, axis=1, keepdims=True) + 1e-12
    a, b = rng.integers(0, len(prof), N_PAIRS), rng.integers(0, len(prof), N_PAIRS)
    cos = np.einsum("ij,ij->i", prof[a[a != b]], prof[b[a != b]])
    out = {"users": len(prof), "pairwise_profile_cosine": summary(cos)}

    model = SASRec(load_meta()["n_items"])
    model.load_state_dict(torch.load(os.path.join(REPO_ROOT, "outputs/w1a_plain_sasrec_best_state.pt"),
                                     map_location="cpu"))
    model.eval()
    u = rng.choice(len(seq), N_USERS, replace=False)
    lg = torch.cat([model(seq[u[i:i + 500]]) for i in range(0, N_USERS, 500)]).numpy()
    lookups, panel, name2idx = C1.load_attribute_data("cpu")
    mv, _ = C1.build_match_vectors(lookups, panel, name2idx, "cpu")
    rows = {}
    for key, v in mv.items():
        if key[0] != "genre":
            continue
        pool = np.where(v.numpy() > 0)[0]
        base = pool[np.argsort(-lg[:, pool], axis=1)[:, :TOP]]
        sem = pool[np.argsort(-(prof[u] @ Cn[pool].T), axis=1)[:, :TOP]]
        rows[str(key)] = {"pool": int(len(pool)), "backbone_top20_overlap": mean_overlap(base, rng),
                          "semantic_top20_overlap": mean_overlap(sem, rng)}
    out["within_genre_cross_user_top20_overlap"] = rows
    for f in ("backbone_top20_overlap", "semantic_top20_overlap"):
        out["mean_" + f] = float(np.mean([r[f] for r in rows.values()]))
    json.dump(out, open(os.path.join(OUT_DIR, "diversity_profile_overlap.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
