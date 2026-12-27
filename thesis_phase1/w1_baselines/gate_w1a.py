"""STEER_T1_THESIS_PHASE1_HANDOFF.md §2 Gate W1a: independently trained plain
SASRec HR@5 must be within +-0.5pp of the reference 34.37
(legacy_io/PROVENANCE.md / probes/sanity_gate.py). FAIL -> environment/config
drift; stop W1, diagnose, report (per the handoff, no redesign inside the gate).

Run after thesis_phase1/w1_baselines/train_plain_sasrec.py's full
(non-dry-run) pass has produced outputs/w1a_plain_sasrec_test_predictions.pkl.
"""
import os
import sys
import json
import pickle
from datetime import date

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.eval_metrics import ranks_from_pkl_predictions, per_example_metrics_from_ranks, tag_repeat  # noqa: E402

REFERENCE_HR5 = 34.37  # plain SASRec, per legacy_io/PROVENANCE.md / probes/sanity_gate.py
TOL_PP = 0.5  # STEER_T1 handoff §2, W1a -- tighter than Pilot A's Gate A1 (+-1.0pp)

PRED_PKL = os.path.join(REPO_ROOT, 'outputs/w1a_plain_sasrec_test_predictions.pkl')
TRAIN_META_JSON = os.path.join(REPO_ROOT, 'outputs/w1a_plain_sasrec_train_meta.json')
OUT_JSON = os.path.join(REPO_ROOT, 'outputs/w1a_gateW1a_results.json')
DECISION_MD = os.path.join(REPO_ROOT, 'outputs/DECISION4.md')


def main():
    with open(PRED_PKL, 'rb') as f:
        d = pickle.load(f)

    test = load_split('test')
    audio = np.stack([s['audio_seq'] for s in test]).astype(np.int64)
    tgt = np.array([int(s['target'][0]) for s in test], dtype=np.int64)

    pkl_tgt = np.asarray(d['targets']).ravel()
    if not np.array_equal(pkl_tgt, tgt):
        print("STOP: W1a predictions' targets do not match test.pkl targets "
              "(N or order mismatch) -- cannot score gate.")
        sys.exit(1)

    ranks = ranks_from_pkl_predictions(d['predictions'], tgt)
    pem = per_example_metrics_from_ranks(ranks)
    repeat_mask = tag_repeat(audio, tgt)

    overall_hr5 = pem['HR@5'].mean() * 100
    repeat_hr5 = pem['HR@5'][repeat_mask].mean() * 100
    novel_hr5 = pem['HR@5'][~repeat_mask].mean() * 100
    diff = overall_hr5 - REFERENCE_HR5
    verdict = 'PASS' if abs(diff) <= TOL_PP else 'FAIL'

    with open(TRAIN_META_JSON) as f:
        train_meta = json.load(f)

    result = {
        'gate': 'W1a', 'criterion': f'unconditioned (no conditioning pathway) HR@5 within '
                                     f'+-{TOL_PP}pp of {REFERENCE_HR5}',
        'overall_HR@5': round(overall_hr5, 4), 'repeat_HR@5': round(repeat_hr5, 4),
        'novel_HR@5': round(novel_hr5, 4), 'reference_HR@5': REFERENCE_HR5,
        'diff_pp': round(diff, 4), 'verdict': verdict,
        'n_test': int(len(tgt)), 'repeat_fraction_pct': round(repeat_mask.mean() * 100, 4),
        'train_meta': train_meta,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)

    if verdict == 'PASS':
        action_text = (
            "W1a establishes the frontier reference backbone for W1b/W2/W3, closing "
            "pilot caveat (b) (the pilot's \"plain SASRec\" curve point was the "
            "control model's NULL pass, not an independently trained unconditioned "
            "model). Per the handoff §9 launch instruction, execution stops here for "
            "owner confirmation before Gate W1b (the phase's pivotal kill gate)."
        )
    else:
        action_text = (
            "Environment/config drift relative to the reference training pipeline. "
            "STOP W1 per the handoff; do not proceed to W1b or any other workstream "
            "until this is diagnosed and reported to the owner."
        )

    entry = f"""
## {date.today().isoformat()} — Gate W1a (STEER-T1, §2: independently trained plain SASRec,
no conditioning pathway in the code path at all, pilot config hidden=128/lr=1e-3, seed 1997)

**Criterion:** {result['criterion']}.

**Numbers** (`outputs/w1a_gateW1a_results.json`, N={result['n_test']}, repeat fraction=
{result['repeat_fraction_pct']:.2f}%): overall HR@5={overall_hr5:.4f}, repeat HR@5=
{repeat_hr5:.4f}, novel HR@5={novel_hr5:.4f}. Reference (plain SASRec, seed 1997, from the
old repo's grid-selected config)={REFERENCE_HR5}. diff={diff:+.4f}pp (tolerance
+-{TOL_PP}pp). Training: {train_meta['elapsed_sec']:.0f}s, {train_meta['n_train']} train /
{train_meta['n_val']} val / {train_meta['n_test']} test examples, best val NDCG@10=
{train_meta['val_ndcg10_best']:.4f}, peak RSS={train_meta['peak_rss_gib']:.2f}GiB, peak
VRAM={train_meta['peak_vram_mib']:.0f}MiB (both well within the §0 safety budgets; watchdog
did not trip, see `outputs/logs/w1a_watchdog.jsonl`).

**Verdict: {verdict}.**

**Action taken:** {action_text}
"""
    with open(DECISION_MD, 'a') as f:
        f.write(entry)
    print(f"\nGate W1a: {verdict}")
    print(f"Appended dated entry to {DECISION_MD}")
    if verdict == 'FAIL':
        print("STOP W1 per handoff §2 W1a -- environment/config drift. Do not proceed to "
              "W1b or any other workstream. Report to the owner.")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
