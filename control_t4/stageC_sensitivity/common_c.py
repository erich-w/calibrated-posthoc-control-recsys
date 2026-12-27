"""CONTROL-T4 Stage C shared helpers: each dataset's OWN pooled-bootstrap method (not the
user-level method Stage B introduced -- C.2 deliberately keeps the sweep comparable to its own
frozen baseline, per DECISION8 Stage C pre-registration), plus JSON plumbing.
"""
import numpy as np


def _json_default(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f'{o.__class__.__name__} not JSON serializable')


def t2_pooled_ci(diff_list_of_arrays, seed=1997, b=10000):
    """Reproduces control_t1/stage2b_redesign/t2_composer_frontier.py's pooled_ci exactly
    (imports its own paired_bootstrap, not reimplemented math)."""
    from legacy_io.significance import paired_bootstrap, boot_pvalue
    pooled = np.concatenate(diff_list_of_arrays).astype(float)
    n = len(pooled)
    boot = paired_bootstrap(pooled[None, :], n, seed=seed, b=b)[:, 0]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = boot_pvalue(boot)
    return {'mean': float(pooled.mean()), 'ci95': [float(lo), float(hi)], 'p_value': p, 'n': n}


def s2c_pooled_ci(diff_list, seed=1997, b=10000):
    """Reproduces gate_s2c_composition.py's pooled_ci exactly (same underlying paired_bootstrap
    import; S2c's own version differs only in variable names from T2's)."""
    return t2_pooled_ci(diff_list, seed=seed, b=b)


def sd2c_user_bootstrap(D, b=10000, seed=1997):
    """Reproduces gate_sd2c_composition.py's user_bootstrap exactly (re-expressed here because
    that function is a small top-level function with no computation beyond numpy resampling --
    no frozen scoring primitive is reimplemented; the D matrix it operates on comes entirely
    from CC.eval_fixed_lambda / CC.closed_loop_lambda / CC.blambda_curve, all imported)."""
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    rowmean = D.mean(axis=1)
    boots = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, n)
        boots[i] = rowmean[idx].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = 2.0 * min((boots > 0).mean(), (boots < 0).mean())
    return float(rowmean.mean()), [float(lo), float(hi)], float(min(p, 1.0))


def sd2c_holm(pvals):
    m = len(pvals); order = np.argsort(pvals); adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    return adj
