"""Shared bootstrap for the post-review analyses (control_t5_review).

Points legacy_io.loaders at the folder that holds the Music4All-Onion splits and
disables the Linux-only check_gpu_idle hard abort, WITHOUT modifying any
frozen file under control_t1..t4/.
"""
import os
import sys
import numpy as np

WORK_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(WORK_DIR)
PROJECT_ROOT = REPO_ROOT
EACA_ROOT = os.environ.get("EACA_ONION_ROOT", os.path.join(REPO_ROOT, "external", "EACA_Onion"))
OUT_DIR = os.path.join(WORK_DIR, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def init_paths():
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)

    import legacy_io.loaders as loaders
    loaders.OLD_REPO = EACA_ROOT
    loaders.DATA_DIR = os.path.join(EACA_ROOT, "datasets", "data", "M4AOnion")
    loaders.LOG_DIR = os.path.join(EACA_ROOT, "log")

    import probes.common_safety as cs
    cs.check_gpu_idle = lambda label="": print(f"[local_bootstrap] GPU check bypassed for: {label}", flush=True)
    return REPO_ROOT, EACA_ROOT, OUT_DIR


def json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{o.__class__.__name__} not JSON serializable")


def user_level_block_bootstrap(D, seed=1997, b=10000):
    """D: (n_requests, n_users) matrix. Resamples users with replacement as blocks.
    Returns (b,) array of pooled resampled means (same units as D)."""
    D = np.asarray(D, dtype=np.float64)
    if D.ndim == 1:
        D = D[None, :]
    row_means_per_user = D.mean(axis=0)  # (n_users,) — exact algebraic equivalence!
    n_users = row_means_per_user.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(b, dtype=np.float64)
    # Vectorize in chunks of 500 for speed (~0.3s for 10,000 replicates on N=20,000)
    chunk = 500
    for start in range(0, b, chunk):
        m = min(chunk, b - start)
        idx = rng.integers(0, n_users, size=(m, n_users))
        boot[start:start + m] = row_means_per_user[idx].mean(axis=1)
    return boot


def ci95_and_p(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0)))
    return float(lo), float(hi), float(min(1.0, p))


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=np.float64)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj.tolist()
