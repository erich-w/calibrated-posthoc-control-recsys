"""STEER_P1_PRIME_HANDOFF.md §2 Stage A'1: checkpoint reload sanity gate.

ZERO training in this pilot. Reloads the existing Stage-A1 checkpoint
(`outputs/pilotA_control_sasrec_state.pt`, hidden=128, seed=1997,
cond_dropout_p=0.5, 40 epochs) and reproduces, exactly, the two numbers
already on record in DECISION3.md's Gate A1/A2 entries:
  - unconditioned (NULL-token) HR@5 = 34.16
  - oracle-conditioned (true target's genre token) HR@5 = 55.30
Tolerance +-0.05pp (same data, same weights -- must match to numerical
noise; this is a reload-fidelity check, not a fresh accuracy claim).

GATE A'1: both reproduce -> proceed to Stage A'2. Either fails -> STOP
(checkpoint/eval drift; report, do not retrain -- per handoff's budget rule).

Usage:
    conda run -n posthoc-control python probes/pilotA_prime/reload_sanity.py
"""
import os
import sys
import json

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, 'probes', 'pilotA_steering'))

from legacy_io.loaders import load_split  # noqa: E402
from legacy_io.eval_metrics import per_example_metrics  # noqa: E402
from probes.common_safety import check_gpu_idle  # noqa: E402
from train_control_sasrec import (  # noqa: E402
    ControlSASRec, load_genre_lookup, to_tensors, NULL_INDEX, HIDDEN,
    EVAL_BATCH, CKPT_PATH,
)

REF_UNCOND_HR5 = 34.16
REF_ORACLE_HR5 = 55.30
TOL_PP = 0.05

OUT_JSON = os.path.join(REPO_ROOT, 'outputs/pilotAprime_gateA1prime_results.json')


@torch.no_grad()
def batched_top100(model, seq_all, cond_all, device, kmax=100):
    n = seq_all.shape[0]
    out = []
    for i in range(0, n, EVAL_BATCH):
        seq = seq_all[i:i + EVAL_BATCH].to(device)
        cond = cond_all[i:i + EVAL_BATCH].to(device)
        logits = model(seq, cond)
        logits[:, 0] = -1e30
        _, topk = torch.topk(logits, kmax, dim=-1)
        out.append(topk.cpu())
        del logits
    return torch.cat(out, 0).numpy()


def main():
    check_gpu_idle('pilotA_prime reload_sanity pre-launch')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not os.path.exists(CKPT_PATH):
        print(f"STOP: checkpoint missing at {CKPT_PATH}. Per budget rule (ZERO training), "
              "do not retrain -- report and halt.")
        sys.exit(1)

    with open(os.path.join(REPO_ROOT, 'outputs/pilotA_train_meta.json')) as f:
        train_meta = json.load(f)
    n_items = train_meta['n_items']
    n_genre_tokens = train_meta['n_genre_tokens']

    genre_lut, vocab = load_genre_lookup(n_items)

    model = ControlSASRec(n_items, n_genre_tokens, hidden=HIDDEN).to(device)
    try:
        model.load_state_dict(torch.load(CKPT_PATH, map_location=device))
    except Exception as e:
        print(f"STOP: checkpoint failed to load ({e}). Do not retrain -- report and halt.")
        sys.exit(1)
    model.eval()

    test = load_split('test')
    te_seq, te_tgt = to_tensors(test)
    te_cond_null = torch.full_like(te_tgt, NULL_INDEX)
    te_cond_oracle = genre_lut[te_tgt]

    uncond_preds = batched_top100(model, te_seq, te_cond_null, device)
    oracle_preds = batched_top100(model, te_seq, te_cond_oracle, device)

    tgt_np = te_tgt.numpy()
    uncond_hr5 = per_example_metrics(uncond_preds, tgt_np)['HR@5'].mean() * 100
    oracle_hr5 = per_example_metrics(oracle_preds, tgt_np)['HR@5'].mean() * 100

    uncond_diff = uncond_hr5 - REF_UNCOND_HR5
    oracle_diff = oracle_hr5 - REF_ORACLE_HR5
    uncond_pass = abs(uncond_diff) <= TOL_PP
    oracle_pass = abs(oracle_diff) <= TOL_PP
    verdict = 'PASS' if (uncond_pass and oracle_pass) else 'FAIL'

    result = {
        'gate': "A'1",
        'criterion': f'unconditioned HR@5 and oracle HR@5 reproduce prior record within +-{TOL_PP}pp',
        'reload_unconditioned_HR@5': round(uncond_hr5, 4),
        'reference_unconditioned_HR@5': REF_UNCOND_HR5,
        'unconditioned_diff_pp': round(uncond_diff, 4),
        'unconditioned_pass': bool(uncond_pass),
        'reload_oracle_HR@5': round(oracle_hr5, 4),
        'reference_oracle_HR@5': REF_ORACLE_HR5,
        'oracle_diff_pp': round(oracle_diff, 4),
        'oracle_pass': bool(oracle_pass),
        'verdict': verdict,
    }
    print(json.dumps(result, indent=2))
    with open(OUT_JSON, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nGate A'1: {verdict}")
    if verdict == 'FAIL':
        print("STOP per STEER_P1_PRIME_HANDOFF.md §2 -- checkpoint/eval drift detected. "
              "Do not retrain; report the discrepancy.")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
