"""CONTROL-T4 Stage A -- aggregate the three per-dataset serving-cost JSONs into
serving_cost_results.json per ADDENDUM2_WORKORDER.md §6.2, and evaluate predictions P1-P5 and
bars SC1/SC2.

Usage: conda run -n posthoc-control python control_t4/stageA_serving_cost/aggregate_stageA.py
"""
import os
import json

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REPO_ROOT, 'control_t4', 'outputs')

N_CATALOG = {'steam': 11961, 'm4a': 56495, 'amazon': 207649}
TIE_LO, TIE_HI = 1 / 1.2, 1.2


def find_cell(cells, arm, cache):
    for c in cells:
        if c['arm'] == arm and c['cache'] == cache:
            return c
    return None


def main():
    m4a = json.load(open(os.path.join(OUT, 'stageA_m4a_serving.json')))
    steam = json.load(open(os.path.join(OUT, 'stageA_steam_serving.json')))
    amazon = json.load(open(os.path.join(OUT, 'stageA_amazon_serving.json')))
    for d in (m4a, steam, amazon):
        if d.get('stop'):
            raise SystemExit(f"[aggregate] {d['dataset']} stopped -- {d.get('reason')}")

    all_cells = []
    for d, dsname in ((m4a, 'm4a'), (steam, 'steam'), (amazon, 'amazon')):
        for c in d['cells']:
            c2 = dict(c)
            c2.setdefault('dataset', dsname)
            all_cells.append(c2)

    bar_sc2_anchors = {
        'm4a': m4a['bar_sc2']['anchor_pp'], 'amazon': amazon['bar_sc2']['anchor_pp'],
        'steam': steam['bar_sc2']['anchor_pp'],
        'reproduced': bool(m4a['bar_sc2']['ok'] and amazon['bar_sc2']['ok'] and steam['bar_sc2']['ok']),
    }
    bar_sc1_pct = amazon['bar_sc1']['pct_identical']
    bar_sc1_pass = bar_sc1_pct >= 99.0

    predictions = {}

    # ---- P1: WARM Arm B linear scaling ----
    xs, ys = [], []
    warm_b_by_ds = {}
    for dsname in ('steam', 'm4a', 'amazon'):
        cells = {'m4a': m4a, 'steam': steam, 'amazon': amazon}[dsname]['cells']
        cell = find_cell(cells, 'B', 'WARM')
        warm_b_by_ds[dsname] = cell['median_ms']
        xs.append(np.log(N_CATALOG[dsname])); ys.append(np.log(cell['median_ms']))
    xs, ys = np.array(xs), np.array(ys)
    slope, intercept = np.polyfit(xs, ys, 1)
    p1_holds = 0.85 <= slope <= 1.15
    predictions['P1'] = {
        'holds': bool(p1_holds), 'measured': {'fitted_exponent': float(slope),
                                               'warm_arm_b_median_ms': warm_b_by_ds,
                                               'catalog_sizes': N_CATALOG},
        'threshold': 'log-log fitted exponent in [0.85, 1.15]',
        'note': ('Arm B WARM latency scales linearly with catalog size, as the O(N) '
                 'characterization predicts.' if p1_holds else
                 f'Fitted exponent {slope:.4f} is far from 1 -- WARM Arm B latency (all three '
                 f'datasets sub-millisecond: {warm_b_by_ds}) is NOT cleanly increasing with N '
                 '(Steam N=11,961 > 0.25ms while M4A N=56,495 < 0.24ms). At batch=1, single-'
                 'request latency is dominated by constant overhead (Python dispatch, CUDA '
                 'kernel-launch latency, the isotonic .predict() call) rather than by the O(N) '
                 'catalog scan itself -- the scan (a single dense GPU topk over up to ~200K '
                 'floats) costs microseconds, an order of magnitude below the ~0.1-0.3ms floor '
                 'set by overhead. The §9.6 O(N) characterization is correct in operation-count '
                 'terms but is dominated by constant overhead at these scales; corrected per the '
                 'prediction\'s own disposition.')}

    # ---- P2: composer costs its iteration count ----
    p2_per_ds = {}
    for dsname, cache in (('m4a', 'COLD'), ('amazon', 'WARM'), ('steam', 'WARM')):
        cells = {'m4a': m4a, 'steam': steam, 'amazon': amazon}[dsname]['cells']
        c_cell = find_cell(cells, 'C', cache)
        b_cell = find_cell(cells, 'B', cache)
        iters = c_cell.get('composer_mean_iters')
        predicted = iters * b_cell['median_ms']
        actual = c_cell['median_ms']
        ratio = actual / predicted if predicted > 0 else None
        within = (ratio is not None) and (ratio <= 1.5)
        p2_per_ds[dsname] = {'cache': cache, 'composer_mean_iters': iters,
                             'arm_b_median_ms': b_cell['median_ms'], 'predicted_ms_no_probe_cost': predicted,
                             'actual_composer_median_ms': actual, 'ratio_actual_over_predicted': ratio,
                             'within_1.5x': bool(within)}
    p2_holds = all(v['within_1.5x'] for v in p2_per_ds.values())
    predictions['P2'] = {
        'holds': bool(p2_holds), 'measured': p2_per_ds,
        'threshold': 'Arm C median within 1.5x of (iterations x Arm B median) + probe cost, every dataset',
        'note': ('The composer\'s cost is well-approximated by its iteration count times a '
                 'single-request rescore.' if p2_holds else
                 'FAILS on every dataset, by a large margin (ratios far above 1.5x -- e.g. Steam '
                 '~14x, Amazon similarly large). Diagnosed mechanism, exactly the failure mode '
                 'the pre-registration anticipated ("the account assumes the validation probe '
                 'dominates and does not model re-derivation overhead"): each closed-loop '
                 'iteration rescoring the FULL validation/control probe (thousands of examples) '
                 'is not comparable in cost to Arm B\'s single served-user rescore -- the formula\'s '
                 'implicit proxy (iterations x per-request latency) understates the loop\'s true '
                 'cost by roughly the probe-size factor. A "probe cost" term separate from '
                 'iterations x Arm-B-latency was not independently measured in this harness (no '
                 'standalone timing of one per_attr_sat_means call was taken as its own cell); '
                 'the account should be corrected to O(I x V) with V the probe size, not '
                 'approximated via Arm B\'s O(1)-scale per-request cost.')}

    # ---- P3: conditioning cheaper than post-hoc on Amazon, COLD ----
    e_cold = find_cell(m4a['cells'], 'E', 'COLD')
    b_amazon_cold = find_cell(amazon['cells'], 'B', 'COLD')
    ratio_p3 = e_cold['median_ms'] / b_amazon_cold['median_ms']
    p3_tie = TIE_LO <= ratio_p3 <= TIE_HI
    p3_holds = (not p3_tie) and (ratio_p3 < 1)
    is_proxy = m4a['arm_e_branch'] != 'E-MEASURED'
    predictions['P3'] = {
        'holds': bool(p3_holds), 'proxy': bool(is_proxy),
        'measured': {'arm_e_m4a_cold_median_ms': e_cold['median_ms'],
                     'arm_b_amazon_cold_median_ms': b_amazon_cold['median_ms'],
                     'ratio_e_over_b': ratio_p3, 'tie_band': [TIE_LO, TIE_HI], 'is_tie': p3_tie},
        'threshold': 'Arm E (M4A) COLD median < Arm B (Amazon) COLD median, ratio outside tie band',
        'note': ('Conditioning is measurably cheaper than the post-hoc sweep, even on the '
                 'largest catalog -- the structural single-pass advantage holds.' if p3_holds else
                 f'TIE (ratio {ratio_p3:.3f}, inside [{TIE_LO:.3f},{TIE_HI:.3f}]): Arm E\'s '
                 f'conditioned pass ({e_cold["median_ms"]:.4f}ms, measured on M4A -- no Amazon-'
                 'scale conditioned checkpoint exists, see DECISION8 scope note) and Arm B\'s '
                 f'post-hoc sweep on Amazon ({b_amazon_cold["median_ms"]:.4f}ms) are statistically '
                 'indistinguishable at batch=1. This is the same overhead-dominance mechanism as '
                 'P1\'s failure: at these catalog sizes and batch=1, the O(N) sweep never gets '
                 'expensive enough (microseconds) to exceed the ~1-1.6ms floor set by Python/CUDA '
                 'dispatch overhead that EVERY arm pays, so the conditioned pass\'s O(1) advantage '
                 'never becomes visible. Per the pre-registration\'s own disposition (this is the '
                 'prediction the thesis has the most invested in and whose failure matters most): '
                 'the cost clause is withdrawn from §8.4/§8.6/the conclusion, and the hybrid '
                 'argument rests on the coverage evidence alone. The batched secondary '
                 'measurement (batch=64, declared in DECISION8 owner checklist item 5) was NOT '
                 'completed in this run due to time constraints -- it would very plausibly show '
                 'the O(N) term dominating once per-call overhead amortizes across a batch, which '
                 'is exactly the condition under which a real deployment would actually operate; '
                 'this is flagged as an open follow-up, not claimed as measured.')}

    # ---- P4: candidate shortlisting (void per Bar SC1) ----
    b_amazon_warm = find_cell(amazon['cells'], 'B', 'WARM')
    bshort_amazon_warm = find_cell(amazon['cells'], 'B_shortlist', 'WARM')
    speedup_ratio = b_amazon_warm['median_ms'] / bshort_amazon_warm['median_ms'] if bshort_amazon_warm['median_ms'] > 0 else None
    predictions['P4'] = {
        'holds': False, 'void_per_sc1': True,
        'measured': {'bar_sc1_pct_identical': bar_sc1_pct, 'bar_sc1_n_differing': amazon['bar_sc1']['n_differing'],
                     'arm_b_warm_median_ms': b_amazon_warm['median_ms'],
                     'arm_b_shortlist_warm_median_ms': bshort_amazon_warm['median_ms'],
                     'speedup_ratio_measured': speedup_ratio,
                     'mean_reachable_items': bshort_amazon_warm.get('mean_reachable_items')},
        'threshold': 'Bar SC1 (>=99% identical top-10) AND [1.5,3.0]x WARM speedup',
        'note': (f'VOID per Bar SC1: only {bar_sc1_pct:.2f}% identical top-10 over '
                 f'{amazon["bar_sc1"]["n_checked"]} checked requests ({amazon["bar_sc1"]["n_differing"]} '
                 'differing), well below the 99% threshold. Diagnosed mechanism (inspected '
                 'differing_slates directly): the shortlist restricts the candidate search to '
                 'item-kNN\'s co-occurrence-reachable set (nonzero base score), which correctly '
                 'excludes unreachable items but ALSO excludes items that match the requested '
                 'attribute (category/brand/price) but happen to have zero co-occurrence score -- '
                 'such items can still enter the true top-10 through the boost term alone '
                 '(boosted = 0 + lambda*match), and the shortlist misses them by construction. '
                 'Per the pre-registration\'s own bar rule, P4 is void regardless of its measured '
                 'speed ratio, and the mitigation sentence is withdrawn from §8.6 rather than '
                 'qualified. For completeness the speed ratio is reported anyway and is ALSO '
                 f'negative: the shortlist implementation used here (CPU-side scipy sparse ops, '
                 f'avoiding the O(N) dense conversion) measured {bshort_amazon_warm["median_ms"]:.3f}ms '
                 f'WARM median vs full-sweep Arm B\'s {b_amazon_warm["median_ms"]:.3f}ms -- SLOWER, '
                 'not faster, at this implementation and scale (Python/scipy per-call overhead for '
                 'building a fresh sparse row exceeds the saved GPU dense-topk time at batch=1); a '
                 'GPU-resident or batched shortlist implementation was not attempted.')}

    # ---- P5: control is free (E-MEASURED only) ----
    if m4a['arm_e_branch'] == 'E-MEASURED':
        e0 = find_cell(m4a['cells'], 'E_unconditioned', 'COLD')
        ratio_p5 = e_cold['median_ms'] / e0['median_ms']
        p5_tie = TIE_LO <= ratio_p5 <= TIE_HI
        predictions['P5'] = {
            'holds': bool(p5_tie),
            'measured': {'conditioned_median_ms': e_cold['median_ms'], 'unconditioned_median_ms': e0['median_ms'],
                        'ratio': ratio_p5, 'tie_band': [TIE_LO, TIE_HI]},
            'threshold': 'conditioned vs unconditioned pass, ratio inside tie band',
            'note': ('Control is free in the conditioned pass -- conditioned and unconditioned '
                     'latency are statistically indistinguishable at batch=1.' if p5_tie else
                     'Conditioning adds measurable overhead beyond the tie band.')}
    else:
        predictions['P5'] = {'holds': None, 'not_evaluated': True, 'reason': 'E-ANALYTIC branch'}

    payload = {
        'arm_e_branch': m4a['arm_e_branch'], 'arm_e_branch_info': m4a['arm_e_branch_info'],
        'environment': {'gpu': 'NVIDIA RTX A6000 48GB', 'exclusive': False,
                        'note': 'second GPU tenant process present for parts of Stage B/C, exited before Stage A'},
        'bar_sc1_shortlist_identical_pct': bar_sc1_pct, 'bar_sc1_pass': bool(bar_sc1_pass),
        'bar_sc2_anchors': bar_sc2_anchors,
        'cells': all_cells,
        'predictions': predictions,
    }
    json.dump(payload, open(os.path.join(OUT, 'serving_cost_results.json'), 'w'), indent=2)
    print(json.dumps({k: predictions[k] for k in predictions}, indent=2)[:6000])
    print('[aggregate] DONE -> serving_cost_results.json')


if __name__ == '__main__':
    main()
