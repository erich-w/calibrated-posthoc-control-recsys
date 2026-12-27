"""STEER_SCALE_DUAL_PILOT_HANDOFF.md §4 Stage B1: mandatory toy-config check
of gbce_loss.py against the public gSASRec repo's behavior BEFORE the real
Amazon Beauty run. Run: conda run -n posthoc-control python probes/pilotB_scale/verify_gbce_toy.py
"""
import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gbce_loss import gbce_loss, gbce_beta  # noqa: E402


def check(name, cond):
    status = 'PASS' if cond else 'FAIL'
    print(f"[{status}] {name}")
    return cond


def main():
    torch.manual_seed(1997)
    ok = True

    # 1. alpha=1 reduction: when negs_per_pos == n_items-1 (i.e. every non-target
    #    item is used as a "negative", equivalent to full catalog), alpha=1 and
    #    beta = 1*((1-1)*t + 1) = 1 for ANY t -- gBCE must degenerate to
    #    calibration-free BCE (beta=1) regardless of t. This is a hard algebraic
    #    identity of the repo's own formula, not a property we get to choose.
    n_items = 1000
    for t in [0.0, 0.5, 0.75, 1.0]:
        beta = gbce_beta(negs_per_pos=n_items - 1, n_items=n_items, t=t)
        ok &= check(f"alpha=1 (negs=n_items-1) -> beta=1 for t={t} (got {beta:.6f})",
                    abs(beta - 1.0) < 1e-9)

    # 2. beta monotonic in t for fixed alpha<1 (small negative sampling rate):
    #    per the paper, increasing t should move beta monotonically (paper: small
    #    t underweights the positive's gradient contribution less..."); check the
    #    formula's own monotonicity is at least self-consistent (derivative sign
    #    is constant across t for fixed alpha != 1).
    betas = [gbce_beta(negs_per_pos=4, n_items=n_items, t=t) for t in [0.0, 0.25, 0.5, 0.75, 1.0]]
    diffs = [b2 - b1 for b1, b2 in zip(betas, betas[1:])]
    ok &= check(f"beta(t) monotonic for alpha=4/999 (betas={[round(b,4) for b in betas]})",
                all(d > 0 for d in diffs) or all(d < 0 for d in diffs))

    # 3. beta at t=0: algebraically beta = alpha*((1-1/alpha)*0 + 1/alpha) = alpha*(1/alpha) = 1,
    #    for ANY alpha. This matches the paper's qualitative claim that t~=0 gives an
    #    UNCALIBRATED loss (beta=1, i.e. no adjustment for the reduced negative
    #    sampling rate) which is exactly the "positive gradient dominates ->
    #    overconfidence" regime the paper says small t produces.
    alpha = 4 / (n_items - 1)
    beta_t0 = gbce_beta(negs_per_pos=4, n_items=n_items, t=0.0)
    ok &= check(f"t=0 -> beta=1 (uncalibrated), got {beta_t0:.6f}", abs(beta_t0 - 1.0) < 1e-9)

    # 4. beta at t=1: algebraically beta = alpha*((1-1/alpha)*1 + 1/alpha) = alpha*(1-1/alpha+1/alpha)
    #    = alpha*1 = alpha. This matches the paper's claim that t=1 gives FULLY
    #    CALIBRATED probabilities (beta=alpha, the exact correction factor for the
    #    negative sampling rate).
    beta_t1 = gbce_beta(negs_per_pos=4, n_items=n_items, t=1.0)
    ok &= check(f"t=1 -> beta=alpha ({beta_t1:.6f} vs alpha={alpha:.6f})",
                abs(beta_t1 - alpha) < 1e-9)

    # 5. numerical loss sanity: with beta=1 (alpha=1 case), gbce_loss's transformed
    #    positive logit must equal the RAW positive logit (log(1/(sigmoid(x)^-1 - 1))
    #    = log(sigmoid(x)/(1-sigmoid(x))) = logit(sigmoid(x)) = x, the standard
    #    sigmoid/logit inverse identity) -- i.e. at beta=1 the transform is a no-op
    #    and gbce_loss must equal plain binary_cross_entropy_with_logits.
    B, K = 8, 16
    pos_logits = torch.randn(B) * 3
    neg_logits = torch.randn(B, K) * 3
    loss_gbce, beta = gbce_loss(pos_logits, neg_logits, negs_per_pos=K, n_items=K + 1, t=0.75)
    # negs_per_pos = n_items - 1 = K here -> alpha=1 -> beta=1 for ANY t, so t=0.75
    # must give the identical numeric loss as plain BCE.
    import torch.nn.functional as F
    logits_plain = torch.cat([pos_logits.reshape(-1, 1), neg_logits], dim=-1)
    gt = torch.zeros_like(logits_plain); gt[:, 0] = 1.0
    loss_plain = F.binary_cross_entropy_with_logits(logits_plain, gt, reduction='none').mean(-1).mean()
    ok &= check(f"beta=1 case: gbce_loss({loss_gbce.item():.8f}) == plain BCE({loss_plain.item():.8f})",
                abs(loss_gbce.item() - loss_plain.item()) < 1e-5)

    # 6. Real-run config sanity print (Amazon Beauty: n_items=207,649, negs_per_pos=256,
    #    t=0.75 -- paper's recommended default, also matches the repo's own shipped
    #    "best" ml1m checkpoint naming t:0.75-negs:256).
    real_beta = gbce_beta(negs_per_pos=256, n_items=207649, t=0.75)
    real_alpha = 256 / (207649 - 1)
    print(f"\n[info] Real-run config: n_items=207649 negs_per_pos=256 t=0.75 "
          f"-> alpha={real_alpha:.6f} beta={real_beta:.6f}")
    print(f"[info] Paper's stated typical range at t=0.75, 128-256 negs on large catalogs: "
          f"beta should be small (close to alpha, since alpha<<1 dominates) -- "
          f"got beta={real_beta:.6f} vs alpha={real_alpha:.6f} (ratio {real_beta/real_alpha:.3f}x)")

    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED -- DO NOT PROCEED TO REAL RUN'}")
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
