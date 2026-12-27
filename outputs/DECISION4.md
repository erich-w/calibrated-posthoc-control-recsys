# DECISION4 — STEER-T1 Thesis Phase 1

Dated gate entries, applying `STEER_T1_THESIS_PHASE1_HANDOFF.md`'s pre-registered criteria
verbatim against computed numbers. Per its §0/§6: gates are evaluated exactly as written, a
near-miss is a miss, no post-hoc bar edits, anomalies get verified and reported (not
silently fixed and rerun).

## 2026-07-16 — Gate W1a (STEER-T1, §2: independently trained plain SASRec,
no conditioning pathway in the code path at all, pilot config hidden=128/lr=1e-3, seed 1997)

**Criterion:** unconditioned (no conditioning pathway) HR@5 within +-0.5pp of 34.37.

**Numbers** (`outputs/w1a_gateW1a_results.json`, N=15000, repeat fraction=
37.05%): overall HR@5=34.3733, repeat HR@5=
56.5593, novel HR@5=21.3174. Reference (plain SASRec, seed 1997, from the
old repo's grid-selected config)=34.37. diff=+0.0033pp (tolerance
+-0.5pp). Training: 4124s, 2955000 train /
15000 val / 15000 test examples, best val NDCG@10=
31.4166, peak RSS=9.05GiB, peak
VRAM=1061MiB (both well within the §0 safety budgets; watchdog
did not trip, see `outputs/logs/w1a_watchdog.jsonl`).

**Verdict: PASS.**

**Action taken:** W1a establishes the frontier reference backbone for W1b/W2/W3, closing pilot caveat (b) (the pilot's "plain SASRec" curve point was the control model's NULL pass, not an independently trained unconditioned model). Per the handoff §9 launch instruction, execution stops here for owner confirmation before Gate W1b (the phase's pivotal kill gate).

## 2026-07-16 — Gate W1b (STEER-T1 §2 -- THE PIVOTAL GATE OF THE PHASE:
full-catalog, uncapped lambda re-ranker on W1a's independent plain-SASRec backbone vs. the
recomputed alpha-frontier)

**Criterion:** PASS-A: strict dominance on a contiguous satisfaction region. PASS-B: dominance lost but conditioned model matches re-ranker within CI at mid-satisfaction AND beats it on >=1 of {reachability-adjusted accuracy at high constraint, coverage under steering, oracle-conditioned accuracy vs filter-then-rank}. FAIL: re-ranker dominates everywhere, no compensating dimension.

**lambda_full** = 27.494 (full-catalog worst-case best-nonmatch-minus-worst-real-
top-10-match spread, + 5.0 margin) -- verified equivalent to filter-then-
rank via the zero-off-genre-hit invariant (holds: True).
Mean recall ceiling at lambda_full across the panel = 1.000 (uncapped;
contrast with the pilot's top-1000-capped ceiling of 0.779).

**Overlapping satisfaction range:** [0.02845066666666667, 0.8887273333333333].
**Dominance region (alpha strictly beats lambda):** None.
**PASS-A (strict dominance):** False.

**High-constraint comparison** (alpha=1.0 vs lambda_full): alpha model
satisfaction=0.889 HR10=0.170; re-ranker
satisfaction=1.000 HR10=0.015.

**PASS-B compensating dimensions** (checked because PASS-A failed):
matches within 2pp at mid-satisfaction (0.45858899999999997): False.
(1) reachability-adjusted accuracy: alpha off-genre HR10=0.1596 vs re-ranker
off-genre HR10=0.0000 (provably 0 at lambda_full) -> alpha beats
lambda: True. (2) coverage under steering: alpha=19.06% vs
re-ranker=2.50% -> alpha beats lambda: True. (3) oracle
(control-SASRec, 55.3 HR5) vs filter-then-rank (1.49% HR10)
-> oracle beats filter: True. Any compensating dimension:
True.

**Verdict: FAIL.**

**Action taken:** The full-catalog re-ranker dominates everywhere with no compensating dimension. STOP THE PHASE. This kills the architectural thesis claim; the pre-committed conversation (protocol-only thesis vs Pilot-B alternative) happens with the owner and committee before any further GPU spend. No further workstreams proceed.

**Methodology note (see script docstring for full reasoning):** the re-ranker's
`score_plainSASRec` term is genuinely W1a's independent backbone (closing pilot caveat b);
the alpha-frontier's mechanism is unchanged (necessarily uses the control-SASRec checkpoint,
the only conditioned model) but freshly recomputed in this same run for a consistent,
apples-to-apples comparison against the now-uncapped re-ranker.

## 2026-07-16 — Gate W1b adjudication (owner-directed, inference-only,
NO GATE RE-SCORING -- the 2026-07-16 Gate W1b FAIL verdict stands; the phase remains halted
pending owner review. This entry supplies additional numeric context requested for that
review.)

**Task 1 — filter-to-TRUE-target-genre-then-rank on W1a, vs. oracle-conditioned (55.30 HR@5,
Gate A2), paired bootstrap CI (b=10,000, N=15000):** filter-then-rank HR@5=
56.7333, HR@10=65.1533; oracle
HR@5=55.3000 (reproduces Gate A2's 55.30), HR@10=
63.8267. diff (filter-oracle): HR@5=+1.4333pp
(95% CI [0.9133, 1.9333]), HR@10=+1.3267pp
(95% CI [0.8267, 1.8267]).

**Task 2 — interpolated compensating dimensions at matched satisfaction (40/60/85%,** pure
post-processing of `outputs/w1b_frontier_results.json`, no new GPU pass):
at 40pct: coverage alpha=52.49% vs lambda=52.46% (alpha beats lambda: True); off-genre HR10 alpha=0.3351 vs lambda=0.3595 (alpha beats lambda: False); lambda bracket points (0.23658466666666667, 0.521604)
at 60pct: coverage alpha=42.39% vs lambda=41.68% (alpha beats lambda: True); off-genre HR10 alpha=0.2855 vs lambda=0.3100 (alpha beats lambda: False); lambda bracket points (0.521604, 0.9526406666666668)
at 85pct: coverage alpha=22.88% vs lambda=20.97% (alpha beats lambda: True); off-genre HR10 alpha=0.1820 vs lambda=0.2073 (alpha beats lambda: False); lambda bracket points (0.521604, 0.9526406666666668)

**Task 3 — matched mid-satisfaction (target 0.4586) accuracy
gap with paired bootstrap CI** (nearest native grid points: alpha=0.5
[native sat 0.4524], lambda=5.0
[native sat 0.5216]; N=
150000 pooled genre x example pairs, see caveat below):
alpha HR@10=32.9567%, lambda HR@10=
34.7393%, diff (lambda-alpha)=
+1.7827pp, 95% CI [1.6393, 1.926].
Caveat: pooled across 10 panel genres x 15,000 examples (150,000 rows); the 10 genre-versions of a given example are not independent draws -- the paired bootstrap does not model this correlation. Flagged, not corrected for, per this task's adjudication (not pre-registered-gate) status.

**No gate re-scoring performed.** Gate W1b's FAIL verdict (above) stands; these numbers are
additional context for the owner/committee pivot conversation, not a revised gate outcome.
