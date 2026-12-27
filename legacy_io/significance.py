"""Paired bootstrap, Holm correction, and McNemar significance testing.

Copied (not imported) from the EACA_Onion repo per the isolation rules in
MODEGATE_P0_CLAUDE_CODE_HANDOFF.md §2.3. Original locations:
  - paired_bootstrap, boot_pvalue, holm  <- src/bootstrap_significance.py:130-172
  - mcnemar_p                            <- src/statistical_test.py:178-187
Complementary paired test convention used throughout the old repo (kept identical
here): McNemar for HR (binary) metrics, Wilcoxon signed-rank (scipy.stats.wilcoxon)
for NDCG (continuous) metrics. See legacy_io/PROVENANCE.md for source file hashes.
"""
import numpy as np
from scipy import stats

SEED = 1997
B = 10000


def paired_bootstrap(diff_arrays, n, seed=SEED, b=B):
    """Paired bootstrap of the mean difference for many metrics at once.

    diff_arrays: (M, N) matrix of per-example A-B differences (one row per
                 comparison x metric). Resample examples with replacement; the
                 SAME resampled example set is applied to every row in each
                 bootstrap iteration (keeps pairs and metrics coherent).
    Returns boot_means: (b, M).
    """
    rng = np.random.default_rng(seed)
    D = np.asarray(diff_arrays)                  # (M, N)
    m = D.shape[0]
    boot = np.empty((b, m), dtype=float)
    for i in range(b):
        idx = rng.integers(0, n, n)
        counts = np.bincount(idx, minlength=n).astype(float)  # multinomial weights
        boot[i] = (D @ counts) / n
    return boot


def boot_pvalue(boot_diff):
    """Two-sided percentile bootstrap p-value for H0: mean diff = 0."""
    frac_le = np.mean(boot_diff <= 0)
    frac_ge = np.mean(boot_diff >= 0)
    return float(min(1.0, 2.0 * min(frac_le, frac_ge)))


def holm(pvals):
    """Holm-Bonferroni. Returns (reject boolean array at alpha=0.05, adjusted p)."""
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    reject = adj < 0.05
    return reject, adj


def mcnemar_p(a_bin, b_bin):
    """McNemar test (continuity-corrected) for two paired binary arrays. Two-sided p."""
    a_bin = np.asarray(a_bin)
    b_bin = np.asarray(b_bin)
    n10 = int(((a_bin == 1) & (b_bin == 0)).sum())
    n01 = int(((a_bin == 0) & (b_bin == 1)).sum())
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0
    chi2_stat = (abs(n10 - n01) - 1) ** 2 / n_disc
    return float(1 - stats.chi2.cdf(chi2_stat, df=1))


def wilcoxon_p(diff):
    """Wilcoxon signed-rank p-value on per-example paired differences (NDCG)."""
    diff = np.asarray(diff)
    if not np.any(diff != 0):
        return 1.0
    return float(stats.wilcoxon(diff, zero_method='wilcox').pvalue)
