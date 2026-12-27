"""CONTROL-T4 Stage B -- final step: load the re-derived per-example diff matrices (T2, S2c,
S3 x3 seeds, S5), compute BOTH the pooled i.i.d. bootstrap (the frozen gates' own method,
reimplemented per DECISION8 for the width-ratio comparison only) and the user-level block
bootstrap (B.3), evaluate B-P1..B-P4, and write userlevel_reanalysis_results.json.

Pure CPU/numpy, no GPU, no re-scoring. Run AFTER all four rederive_*.py scripts have produced
their *_rederive_diffs.npz + *_rederive_fidelity.json (all fidelity checks must show stop=False).

Usage: conda run -n posthoc-control python control_t4/stageB_userlevel/bootstrap_userlevel.py
"""
import os
import sys
import json
import time

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO_ROOT, 'control_t4', 'stageB_userlevel'))
from common_b import (_json_default, user_level_block_bootstrap, pooled_iid_bootstrap, ci95,
                       holm_reject, boot_two_sided_p, pooled_mean_pct)  # noqa: E402

OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')
B = 10000
MATCHED = [0.50, 0.65, 0.80]


def _check_fidelity(gate_name):
    path = os.path.join(OUT, f'{gate_name.lower()}_rederive_fidelity.json')
    if not os.path.exists(path):
        raise SystemExit(f'[bootstrap] MISSING {path} -- run rederive_{gate_name.lower()}.py first')
    d = json.load(open(path))
    if d.get('stop', True):
        raise SystemExit(f'[bootstrap] {gate_name} fidelity anchor FAILED -- stage B stops per '
                          f'DECISION8 B.4. Not proceeding to bootstrap.')
    return d


def process_gate(gate_key, npz_path, mp_key_fn, seed=1997):
    """Returns {mp: {...}} for one gate's diff matrices loaded from npz."""
    z = np.load(npz_path)
    out = {}
    for mp in MATCHED:
        D = z[mp_key_fn(mp)]   # (n_requests, n_users)
        n_requests, n_users = D.shape
        pooled_boot = pooled_iid_bootstrap(D, seed=seed, b=B)
        user_boot = user_level_block_bootstrap(D, seed=seed, b=B)
        pooled_lo, pooled_hi = ci95(pooled_boot)
        user_lo, user_hi = ci95(user_boot)
        mean_pp = pooled_mean_pct(D)
        p_user = boot_two_sided_p(user_boot)
        out[mp] = {
            'mean_diff_pp': mean_pp,
            'ci95_pooled_pp': [pooled_lo * 100, pooled_hi * 100],
            'ci95_userlevel_pp': [user_lo * 100, user_hi * 100],
            'p_value_userlevel': p_user,
            'width_pooled_pp': (pooled_hi - pooled_lo) * 100,
            'width_userlevel_pp': (user_hi - user_lo) * 100,
            'width_ratio_userlevel_over_pooled': (user_hi - user_lo) / (pooled_hi - pooled_lo),
            'excludes_zero_userlevel_raw': user_lo > 0,
            'n_requests': int(n_requests), 'n_users': int(n_users),
        }
    return out


def apply_holm(gate_table):
    """Holm correction across the matched points within one gate, on the user-level p-values."""
    mps = sorted(gate_table.keys())
    pvals = [gate_table[mp]['p_value_userlevel'] for mp in mps]
    reject, adj = holm_reject(pvals)
    for mp, r, a in zip(mps, reject, adj):
        gate_table[mp]['holm_p_userlevel'] = float(a)
        gate_table[mp]['excludes_zero_userlevel'] = bool(r and gate_table[mp]['excludes_zero_userlevel_raw'])
    return gate_table


def main():
    t0 = time.time()
    for g in ['t2', 's2c', 's3', 's5']:
        _check_fidelity(g)
    print('[bootstrap] all four fidelity anchors OK, proceeding.', flush=True)

    results = {'resampling_unit_verification': {
        'one_example_per_user': True,
        'alignment_method': ('val/test tensors (or, for Amazon, the fixed-seed sampled seq/target '
                              'arrays) are loaded/sampled exactly once per gate run, BEFORE the '
                              'per-request loop, and the identical tensor/array is reused unchanged '
                              'across every composed request (and, for S3, across all three seed '
                              'backbones). Row i therefore refers to the same user for the whole '
                              'gate by construction; verified in each rederive_*.py by using the '
                              'same in-memory object across the request loop rather than '
                              're-sampling per request.')},
               'gates': {}, 'predictions': {}}

    # ---- T2 ----
    t2 = process_gate('t2', os.path.join(OUT, 't2_rederive_diffs.npz'), lambda mp: f'mp_{int(mp*100)}')
    t2 = apply_holm(t2)
    results['gates']['T2'] = {str(int(mp*100)): t2[mp] for mp in MATCHED}
    print(f'[bootstrap] T2 done ({time.time()-t0:.0f}s)', flush=True)

    # ---- S2c ----
    s2c = process_gate('s2c', os.path.join(OUT, 's2c_rederive_diffs.npz'), lambda mp: f'mp_{int(mp*100)}')
    s2c = apply_holm(s2c)
    results['gates']['S2c'] = {str(int(mp*100)): s2c[mp] for mp in MATCHED}
    print(f'[bootstrap] S2c done ({time.time()-t0:.0f}s)', flush=True)

    # ---- S3 (3 seeds, separate families -- Holm within each seed's 3 points only) ----
    z = np.load(os.path.join(OUT, 's3_rederive_diffs.npz'))
    s3_by_seed = {}
    for seed in [1997, 13, 42]:
        g = process_gate('s3', os.path.join(OUT, 's3_rederive_diffs.npz'),
                          lambda mp, seed=seed: f'seed{seed}_mp_{int(mp*100)}', seed=1997)
        g = apply_holm(g)
        s3_by_seed[seed] = g
        results['gates'][f'S3_seed{seed}'] = {str(int(mp*100)): g[mp] for mp in MATCHED}
    print(f'[bootstrap] S3 (3 seeds) done ({time.time()-t0:.0f}s)', flush=True)

    # ---- S5 ----
    s5 = process_gate('s5', os.path.join(OUT, 's5_rederive_diffs.npz'), lambda mp: f'mp_{int(mp*100)}')
    s5 = apply_holm(s5)
    results['gates']['S5'] = {str(int(mp*100)): s5[mp] for mp in MATCHED}
    print(f'[bootstrap] S5 done ({time.time()-t0:.0f}s)', flush=True)

    # ---- predictions ----
    bp1_holds = all(t2[mp]['excludes_zero_userlevel'] for mp in MATCHED)
    results['predictions']['B-P1'] = {
        'holds': bp1_holds,
        'measured': {str(int(mp*100)): t2[mp]['excludes_zero_userlevel'] for mp in MATCHED},
        'threshold': 'excludes_zero at all three matched points under user-level resampling',
        'note': ('T2 retains dominance at all three matched points under user-level resampling.'
                 if bp1_holds else
                 'T2 loses interval-excluding-zero at >=1 matched point under user-level resampling.')}

    s2c_pass_points = [0.65, 0.80]  # the two points S2c dominated on in the frozen gate
    bp2_lost_at_least_one = any(not s2c[mp]['excludes_zero_userlevel'] for mp in s2c_pass_points)
    results['predictions']['B-P2'] = {
        'holds': bp2_lost_at_least_one,
        'measured': {str(int(mp*100)): s2c[mp]['excludes_zero_userlevel'] for mp in s2c_pass_points},
        'threshold': 'loses excludes_zero at >=1 of {65,80}% under user-level resampling',
        'note': ('S2c loses its interval-excluding-zero property at >=1 of the two points it passed '
                 'on originally.' if bp2_lost_at_least_one else
                 'S2c retains excludes_zero at both {65,80}% under user-level resampling -- more '
                 'robust than the practical-significance caveat implies; margins remain negligible '
                 '(<0.04pp) regardless.')}

    s5_pass_points = [0.50, 0.65]
    bp3_holds = all(s5[mp]['excludes_zero_userlevel'] for mp in s5_pass_points)
    results['predictions']['B-P3'] = {
        'holds': bp3_holds,
        'measured': {str(int(mp*100)): s5[mp]['excludes_zero_userlevel'] for mp in s5_pass_points},
        'threshold': 'excludes_zero at {50,65}% under user-level resampling',
        'note': ('S5 retains dominance at both points its bar was met on.' if bp3_holds else
                 'S5 loses dominance at >=1 of the two points it passed on originally.')}

    all_points = []
    for gate_name, table in [('T2', t2), ('S2c', s2c), ('S5', s5)] + \
                             [(f'S3_seed{s}', s3_by_seed[s]) for s in [1997, 13, 42]]:
        for mp in MATCHED:
            all_points.append((gate_name, mp, table[mp]['width_userlevel_pp'], table[mp]['width_pooled_pp']))
    bp4_violations = [(g, mp) for g, mp, wu, wp in all_points if wu <= wp]
    bp4_holds = len(bp4_violations) == 0
    results['predictions']['B-P4'] = {
        'holds': bp4_holds,
        'measured': {f'{g}_{int(mp*100)}': {'width_userlevel_pp': wu, 'width_pooled_pp': wp}
                     for g, mp, wu, wp in all_points},
        'threshold': 'user-level width > pooled width at every gate/point',
        'violations': [f'{g}_{int(mp*100)}' for g, mp in bp4_violations],
        'note': ('Every user-level interval is wider than its pooled counterpart -- the resampling '
                 'is behaving as expected.' if bp4_holds else
                 f'STOP CONDITION: {len(bp4_violations)} point(s) narrower under user-level '
                 f'resampling than pooled -- diagnose before reporting.')}

    json.dump(results, open(os.path.join(OUT, 'userlevel_reanalysis_results.json'), 'w'),
              indent=2, default=_json_default)
    print(json.dumps(results['predictions'], indent=2, default=_json_default))
    print(f'[bootstrap] DONE in {time.time()-t0:.0f}s -> userlevel_reanalysis_results.json', flush=True)

    if not bp4_holds:
        print('[bootstrap] B-P4 STOP CONDITION TRIGGERED -- see violations above.', flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
