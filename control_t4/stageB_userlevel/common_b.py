"""CONTROL-T4 Stage B shared helpers: user-level block bootstrap + small utilities.

Re-derivation scripts in this directory import the FROZEN gate modules (control_t1/
control_t2) for every actual scoring/calibration computation; this file only holds the
NEW statistical machinery (user-level block resampling) that did not exist before, plus
JSON plumbing. See control_t4/outputs/DECISION8.md Stage B pre-registration for the
resampling-unit definition (B.3) this implements.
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


def pooled_mean_pct(D):
    """D: (n_requests, n_users) diff matrix (values in [-1,1], HR10 indicator diffs).
    Pooled mean in percentage points, matching the frozen gates' concatenate-and-mean."""
    return float(D.mean()) * 100.0


def user_level_block_bootstrap(D, seed=1997, b=10000):
    """B.3: draw N users with replacement; for each drawn user take that user's row from
    ALL requests as a block (the SAME resampled index set is applied to every request row
    in a given iteration, preserving the cross-request within-user correlation the pooled
    bootstrap ignores). Returns (b,) array of pooled resampled means (fraction, not pp).

    D: (n_requests, n_users) matrix, one row per composed request, one column per user,
    aligned by user index (verified by the caller via B.3's construction argument).
    """
    D = np.asarray(D, dtype=float)
    n_requests, n_users = D.shape
    rng = np.random.default_rng(seed)
    boot = np.empty(b, dtype=float)
    for i in range(b):
        idx = rng.integers(0, n_users, n_users)
        counts = np.bincount(idx, minlength=n_users).astype(float)
        row_means = (D @ counts) / n_users     # (n_requests,)
        boot[i] = row_means.mean()
    return boot


def pooled_iid_bootstrap(D, seed=1997, b=10000):
    """The METHOD THE FROZEN GATES USED: concatenate all requests' per-user rows into one
    long vector and resample individual entries i.i.d. (ignores that the same user appears
    in every request). Reimplemented here (not imported) ONLY as the comparison baseline
    Stage B needs to compute the width ratio against; it is algebraically identical to
    legacy_io.significance.paired_bootstrap on the pooled vector and is not used for any
    new claim on its own."""
    pooled = D.reshape(-1)
    n = pooled.shape[0]
    rng = np.random.default_rng(seed)
    boot = np.empty(b, dtype=float)
    for i in range(b):
        idx = rng.integers(0, n, n)
        boot[i] = pooled[idx].mean()
    return boot


def ci95(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def holm_reject(pvals, alpha=0.05):
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj < alpha, adj


def boot_two_sided_p(boot):
    frac_le = np.mean(boot <= 0)
    frac_ge = np.mean(boot >= 0)
    return float(min(1.0, 2.0 * min(frac_le, frac_ge)))


def composer_frontier_with_arrays(C1, C2, model, mv, va, te, device, lam_full, calibrators,
                                   target_grid, matched_points, tol, max_iter, k_mult):
    """Re-expresses gate_s3_eval.composer_gate's per-request loop (S3 and S5 both call that
    exact function) so that the full per-example joint_hit arrays survive instead of being
    collapsed into a pooled scalar CI immediately. Every call inside this loop is to the
    imported, frozen C1/C2 primitives (composed_score_curve, composed_fixed_lambda_means,
    composed_fixed_lambda_eval) with the SAME arguments composer_gate uses; only the
    bookkeeping (which values to keep) differs. Matching convention: matches on ACHIEVED
    joint satisfaction nearest `mp` for BOTH curves (composer_gate's own convention, NOT
    T2's target-grid-index convention -- the two frozen scripts differ here and this
    function must reproduce S3/S5's, not T2's).

    Returns: {'per_request': [{'id', 'diffs': {mp: (N,) array}}], 'matched_pp': {mp: float},
              'n_dominant_iid': int}  (n_dominant_iid computed with the pooled i.i.d. method,
              for the fidelity check against the frozen gate JSON's own n_dominant).
    """
    import numpy as np
    from legacy_io.significance import paired_bootstrap, boot_pvalue

    va_seq, va_tgt = va
    te_seq, te_tgt = te
    naive = lambda a, v, s: s * lam_full[a]
    S_GRID = C1.S_GRID
    per_request = []
    pooled = {mp: [] for mp in matched_points}
    for req in C1.COMPOSED_REQUESTS:
        attrs = req['attrs']
        blam = C2.composed_score_curve(model, te_seq, te_tgt, device, attrs, mv, naive, S_GRID)
        blam_sat = blam['joint_sat'].mean(1)
        blam_hit = blam['joint_hit']
        c2_hit, c2_sat = [], []
        for target in target_grid:
            lam = {(a, v): float(calibrators[f'{a}:{v}'].predict([target])[0]) for a, v in attrs}
            for _ in range(max_iter):
                means = C2.composed_fixed_lambda_means(model, va_seq, va_tgt, device, attrs, mv, lam)
                errs = {k: target - means['per_attr_sat'][f'{k[0]}:{k[1]}'] for k in lam}
                if all(abs(e) <= tol for e in errs.values()):
                    break
                for k in lam:
                    lam[k] += k_mult * lam_full[k[0]] * errs[k]
            ev = C2.composed_fixed_lambda_eval(model, te_seq, te_tgt, device, attrs, mv, lam)
            c2_hit.append(ev['joint_hit'])
            c2_sat.append(float(ev['joint_sat'].mean()))
        c2_hit = np.stack(c2_hit)
        c2_sat = np.array(c2_sat)
        diffs = {}
        for mp in matched_points:
            bi = int(np.argmin(np.abs(blam_sat - mp)))
            cj = int(np.argmin(np.abs(c2_sat - mp)))
            d = c2_hit[cj] - blam_hit[bi]
            diffs[mp] = d
            pooled[mp].append(d)
        per_request.append({'id': req['id'], 'diffs': diffs})

    matched_pp, n_dom = {}, 0
    for mp in matched_points:
        d = np.concatenate(pooled[mp]).astype(float)
        boot = paired_bootstrap(d[None, :], len(d), seed=1997, b=10000)[:, 0]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        matched_pp[mp] = float(d.mean() * 100)
        if lo > 0:
            n_dom += 1
    return {'per_request': per_request, 'matched_pp': matched_pp, 'n_dominant_iid': n_dom}
