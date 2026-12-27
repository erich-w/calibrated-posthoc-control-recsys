"""CONTROL_T1_HANDOFF.md §0, Gate C0: reproduce plain-backbone HR@5 = 34.37 +-
0.05pp from the score cache (tighter tolerance than Gate W1a's +-0.5pp, since
this is not a fresh training run -- it is the SAME frozen checkpoint scored
via the SAME deterministic forward pass, so any diff beyond float/order-of-
summation noise indicates a cache bug, not legitimate model variance).

Also verifies, by construction: top-2000 suffices for top-10 metrics (trivial
-- top-2000 is an exact top-k over the full catalog, so it contains the true
top-10 for every example with certainty; the assertion checks the cache's
own internal consistency, i.e. that ranks are actually sorted/exact, not that
top-10 could somehow be missing from a correctly-computed top-2000).

Usage:
    conda run -n posthoc-control python control_t1/stage0_setup/gate_c0.py
"""
import os
import sys
import json
from datetime import date

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks, tag_repeat  # noqa: E402

REFERENCE_HR5 = 34.37
TOL_PP = 0.05  # tighter than Gate W1a's 0.5pp -- same frozen checkpoint, not a fresh train

CT1_OUT = os.path.join(REPO_ROOT, 'control_t1', 'outputs')
SCORE_CACHE_NPZ = os.path.join(CT1_OUT, 'score_cache_top2000.npz')
OUT_JSON = os.path.join(CT1_OUT, 'gate_c0_results.json')
DECISION_MD = os.path.join(CT1_OUT, 'DECISION5.md')


def main():
    os.makedirs(CT1_OUT, exist_ok=True)
    cache = np.load(SCORE_CACHE_NPZ)
    idx = cache['top2000_idx']          # (15000, 2000), int32, 1-indexed item ids, sorted desc by score
    cached_tgt = cache['targets']

    test = load_split('test')
    audio = np.stack([s['audio_seq'] for s in test]).astype(np.int64)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    if not np.array_equal(cached_tgt, tgt):
        print("STOP: score cache targets do not match test.pkl targets -- cache bug, cannot score gate.")
        sys.exit(1)

    # KS=[5,10,20] metrics only ever need rank<=20, well inside the cached top-2000 --
    # pass the full 2000-wide cache to the standard ranker (harmless/correct either way,
    # since anything ranked 21..2000 just yields a fixed BIG_RANK-equivalent 0 for every
    # KS in [5,10,20], identical to what a top-100 or top-20 slice would give).
    ranks = ranks_from_pkl_predictions(idx, tgt)
    pem = per_example_metrics_from_ranks(ranks)
    repeat_mask = tag_repeat(audio, tgt)

    overall_hr5 = pem['HR@5'].mean() * 100
    repeat_hr5 = pem['HR@5'][repeat_mask].mean() * 100
    novel_hr5 = pem['HR@5'][~repeat_mask].mean() * 100
    diff = overall_hr5 - REFERENCE_HR5
    verdict = 'PASS' if abs(diff) <= TOL_PP else 'FAIL'

    # Real structural assertion for "top-2000 suffices for top-10 metrics by construction":
    # torch.topk(k=2000) is an EXACT top-k (not an approximation), so top-10 subset of
    # top-2000 always holds trivially -- what can actually be wrong is the cache itself
    # (unsorted, truncated, or misaligned). Check: cached scores are non-increasing along
    # axis 1 (sorted descending, as topk guarantees) for every example.
    scores = cache['top2000_score_fp16'].astype(np.float32)
    non_increasing = np.all(np.diff(scores, axis=1) <= 1e-6)
    sort_violations = int((np.diff(scores, axis=1) > 1e-6).sum())
    top10_within_top2000 = bool(non_increasing)

    result = {
        'gate': 'C0', 'criterion': f'plain-backbone HR@5 within +-{TOL_PP}pp of {REFERENCE_HR5} '
                                    f'reproduced from the top-2000 score cache',
        'overall_HR@5': round(overall_hr5, 4), 'repeat_HR@5': round(repeat_hr5, 4),
        'novel_HR@5': round(novel_hr5, 4), 'reference_HR@5': REFERENCE_HR5,
        'diff_pp': round(diff, 4), 'tolerance_pp': TOL_PP, 'verdict': verdict,
        'n_test': int(len(tgt)), 'repeat_fraction_pct': round(repeat_mask.mean() * 100, 4),
        'top2000_suffices_for_top10_assertion': top10_within_top2000,
        'top2000_sort_violations': sort_violations,
        'backbone_checkpoint': 'outputs/w1a_plain_sasrec_best_state.pt (FROZEN, no training this phase)',
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)

    if verdict == 'FAIL' or not top10_within_top2000:
        action_text = ("Cache bug (either the reproduced HR@5 drifted beyond the tight "
                        "reproduction tolerance, or the top-2000-suffices assertion failed). "
                        "STOP per handoff -- diagnose the cache before any Stage 1 work.")
    else:
        action_text = ("Score cache reproduces the reference backbone exactly (within float-"
                        "noise tolerance) and the top-2000-suffices-for-top-10 assertion holds "
                        "by construction. Stage 0 setup complete; Stage 1 (naive-baseline "
                        "characterization, the thesis-existence gate) may proceed.")

    entry = f"""
## {date.today().isoformat()} — Gate C0 (CONTROL-T1 §0: score cache reproduces plain-backbone
HR@5 from the FROZEN W1a checkpoint; top-2000-suffices-for-top-10 assertion)

**Criterion:** {result['criterion']}.

**Numbers** (`control_t1/outputs/gate_c0_results.json`, N={result['n_test']}, repeat fraction=
{result['repeat_fraction_pct']:.2f}%): overall HR@5={overall_hr5:.4f}, repeat HR@5=
{repeat_hr5:.4f}, novel HR@5={novel_hr5:.4f}. Reference (W1a Gate, same frozen checkpoint)=
{REFERENCE_HR5}. diff={diff:+.4f}pp (tolerance +-{TOL_PP}pp). top-2000-suffices-for-top-10
assertion (cache is a correctly sorted exact top-2000): {top10_within_top2000}
(sort violations={sort_violations}).

**Verdict: {verdict}.**

**Action taken:** {action_text}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate C0: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    return 0 if (verdict == 'PASS' and top10_within_top2000) else 1


if __name__ == '__main__':
    raise SystemExit(main())
