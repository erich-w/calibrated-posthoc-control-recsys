# DECISION5 — CONTROL-T1: Post-Hoc Control System Thesis, Phase 1

Dated gate entries, applying `CONTROL_T1_HANDOFF.md`'s pre-registered criteria verbatim
against computed numbers, in the DECISION4 format. Standing honesty rules unchanged
(carried over from STEER_T1 §0/§6): gates evaluated exactly as written, a near-miss is a
miss, no post-hoc bar edits, anomalies verified and reported (not silently fixed and
rerun). Thesis framing per the handoff: this phase begins from the STEER-T1 Gate W1b FAIL
(`outputs/DECISION4.md`, 2026-07-16) — the full-catalog re-ranker dominated the conditioned
model everywhere with no compensating dimension, killing the architectural (conditioned-
model) thesis claim. CONTROL-T1 tests a different claim: that a calibrated, composable,
diversity-preserving POST-HOC control layer over the same frozen backbone can beat naive
post-hoc baselines (B-lambda, B-filter) — Stage 1 below is the cheapest possible test of
whether that claim even has a beatable target.

## 2026-07-16 — Gate C0 (CONTROL-T1 §0: score cache reproduces plain-backbone
HR@5 from the FROZEN W1a checkpoint; top-2000-suffices-for-top-10 assertion)

**Criterion:** plain-backbone HR@5 within +-0.05pp of 34.37 reproduced from the top-2000 score cache.

**Numbers** (`control_t1/outputs/gate_c0_results.json`, N=15000, repeat fraction=
37.05%): overall HR@5=34.3733, repeat HR@5=
56.5593, novel HR@5=21.3174. Reference (W1a Gate, same frozen checkpoint)=
34.37. diff=+0.0033pp (tolerance +-0.05pp). top-2000-suffices-for-top-10
assertion (cache is a correctly sorted exact top-2000): True
(sort violations=0).

**Verdict: PASS.**

**Action taken:** Score cache reproduces the reference backbone exactly (within float-noise tolerance) and the top-2000-suffices-for-top-10 assertion holds by construction. Stage 0 setup complete; Stage 1 (naive-baseline characterization, the thesis-existence gate) may proceed.

## 2026-07-16 — Gate C1 (CONTROL-T1 §1 -- THE THESIS-EXISTENCE GATE:
naive-baseline characterization, B-lambda global table + B-filter cascade, on the FROZEN
W1a backbone, full 15,000-example test population)

**Criterion:** proceed only if >=1 of (i) B-lambda mean calibration error >=10pp at >=2
target levels OR per-panel-value dispersion >=15pp; (ii) on >=4/12 two-attribute composed
requests, worst-attribute satisfaction <50% of best-attribute satisfaction at matched
joint strength (s=1.0); (iii) coverage at matched 60% satisfaction >=15pp below unsteered
backbone coverage (62.00%). If none pass, STOP THE PHASE.

**lambda_full by type:** {"genre": 27.493513107299805, "novelty_tier": 26.281391143798828, "va": 25.578298568725586}.

**(i) Calibration:** [{"type": "genre", "n_targets_with_error_ge_10pp": 1, "max_dispersion_pp": 6.819306893747419}, {"type": "novelty_tier", "n_targets_with_error_ge_10pp": 4, "max_dispersion_pp": 13.888226028626633}, {"type": "va", "n_targets_with_error_ge_10pp": 1, "max_dispersion_pp": 3.8737462663166937}]. Fires: True.

**(ii) Composition:** 0/12 two-attribute composed
requests show worst-attribute satisfaction < 50% of best-attribute satisfaction at s=1.0.
Fires: False.

**(iii) Coverage:** unsteered=62.00%, mean steered coverage at
matched 60% satisfaction=45.487526315789474, gap=16.514420759172914pp. Fires: True.

**Verdict: PROCEED.**

**Action taken:** At least one pre-registered weakness in the naive post-hoc baselines was found. Stage 2 builds ONLY the licensed component(s): C1_calibrator, C3_diversity_module. Gate C1 verdict goes to the owner before Stage 2 begins, per handoff §5.

## 2026-07-16 — Owner-directed scope decision (CONTROL-T1 Stage 2 launch)

Gate C1's criterion (ii) [composition, two-attribute panel] formally did NOT fire (0/12
broken) -- by the letter of the pre-registered rule, the composer (C2) is not licensed
(only C1_calibrator and C3_diversity_module are). The owner was shown this explicitly,
together with the out-of-criterion three-attribute crowding-out finding (§13 of
`outputs/PAPER_NOTES.md`: 4/6 three-attribute composed requests break, always on V/A),
and directed that Stage 2 build all three components (C1, C2, C3) despite criterion (ii)
not firing. This is logged here as an explicit, dated OWNER OVERRIDE of the gate's
literal licensing -- not a silent scope change, and not a post-hoc edit of Gate C1's own
verdict or criteria (which stand as recorded above). C2's own gate (C2b) is evaluated
exactly as pre-registered in the handoff; if it fails, that failure is reported as a
failure and the component is dropped per the handoff's standing rule, same as any other
component.

## 2026-07-16 — Gate C2a (CONTROL-T1 §2, C1 component: per-attribute-value
isotonic calibrator, fit on VALIDATION only, evaluated on TEST)

**Criterion:** calibrator beats B-lambda overall mean calibration error by >=50% relative AND achieves <=5.0pp absolute (both required).

**Numbers:** calibrator overall mean error=2.038pp (19 values x
4 targets, value-weighted); B-lambda overall mean error=9.469pp
(same weighting, recomputed from `outputs/stage1_results.json`'s per-value table).
Relative improvement=78.5% (needs >=50%). Per-type calibrator mean error:
{"genre": 1.381, "novelty_tier": 5.649, "va": 1.328}.

**Verdict: PASS.**

**Action taken:** Calibrator beats the global-lambda table decisively and clears the 5pp absolute bar; C1 SURVIVES its gate. Its fitted per-value curves are reused by the composer (C2).

## 2026-07-16 — Gate C2b (CONTROL-T1 §2, C2 component: composer,
owner-directed per the 2026-07-16 scope decision above -- weighted sum of C1's
per-value calibrated lambdas, matched joint strength s=1.0, full 18-request
composed panel)

**Criterion:** (a) mean worst-attribute satisfaction improvement over B-lambda at matched joint strength (s=1.0) across the 18-request composed panel >= 15.0pp; (b) HR@10 retention within CI of B-lambda at matched joint satisfaction (mean CI lower bound >= -2.0pp). Both required.

**(a) Satisfaction improvement:** mean worst-attribute-satisfaction improvement over
B-lambda = +2.38pp (needs >=15.0pp); 0/
18 requests individually clear +15pp. Pass: False.

**(b) HR@10 retention:** mean 95%-CI lower bound of (composer-B-lambda) HR@10 diff at
matched joint satisfaction = +2.87pp (needs >=-2.0pp);
18/18 requests individually clear that floor. Pass: True.

**Verdict: FAIL.**

**Action taken:** Composer failed its gate -- reported as failed and dropped, per the handoff's standing rule (owner-directed components are held to the SAME gate as licensed ones; an override of Gate C1's licensing is not an override of Gate C2b).

## 2026-07-16 — Gate C2c (CONTROL-T1 §2, C3 component: MMR-style
diversity module inside the steered candidate set, lambda_60 from C1's calibrator,
19-request single-attribute panel, matched 60% satisfaction)

**Criterion:** (a) mean coverage gap at matched 60% satisfaction within +-5.0pp of unsteered backbone coverage (62.00%); (b) HR@10 retention within CI of B-lambda at the same matched satisfaction (mean CI lower bound >= -2.0pp). Both required.

**(a) Coverage:** mean gap = +16.27pp (needs |gap|<=5.0pp);
1/19 requests individually clear it. Pass: False.

**(b) HR@10 retention:** mean 95%-CI lower bound of (MMR-B-lambda) HR@10 diff at matched
satisfaction = -0.95pp (needs >=-2.0pp);
13/19 requests individually clear that floor. Pass: True.

**Verdict: FAIL.**

**Action taken:** Diversity module failed its gate -- reported as failed and dropped, per the handoff's standing rule.

## 2026-07-17 — Stage 2b pre-registration (owner-authorized bounded redesign iteration,
~1 week inference-only, hard cap; written BEFORE any Stage 2b result is computed, per
standing honesty rules -- no result below this line existed when this entry was written)

Stage 2 verdicts stand as recorded above (Gate C2b FAIL, Gate C2c FAIL) -- NOT relitigated.
Stage 2b is a fresh attempt at the SAME two failed mechanisms plus one optional extension,
gated by the SAME bars as Stage 2 (identical thresholds; only the component mechanisms
change), per the owner's explicit instruction. Components are independent; stop-on-fail
is per-component, not phase-wide. All fitting happens on VALIDATION only, exactly as C1's
original calibrator did; TEST is touched only for final gate evaluation with parameters
already fixed on VAL (split hygiene unchanged).

**C2' -- Closed-loop composer.** Replaces C2's solo-calibrated additive lambdas with
per-request iterative joint rebalancing. For each of the 18 composed requests: initialize
lambda_a = C1's calibrated lambda at target=0.90 for each attribute a in the request (a
warm start, not a cold one); on VALIDATION, repeat up to max_iter=20: (1) compute achieved
mean satisfaction per attribute at the current lambda vector (one batched forward pass);
(2) if |achieved_a - 0.90| <= tol=0.02 for ALL attributes, converged -- stop; (3) else
proportional-control update lambda_a <- lambda_a + K_a*(0.90 - achieved_a), K_a =
0.5*lambda_full_type[a] (so a full [0,1] error moves lambda by half that attribute type's
own lambda_full -- bounded, symmetric step size, no per-request tuning). TARGET = 0.90 for
every attribute in every request (pre-declared, uniform -- not 1.0, since exact saturation
is frequently mechanically unreachable by construction/ties; not the original s=1.0
convention, which stays as B-lambda's OWN unchanged reference point for comparison).
**Infeasibility rule:** if max_iter is reached without all attributes within tolerance,
the request is INFEASIBLE -- its final (non-converged) lambda vector and achieved
per-attribute satisfaction (the achieved Pareto point) are still recorded and still scored
on TEST, but the request is EXCLUDED from Gate C2b's primary denominator and reported
separately as feasibility-frontier material (tension-hypothesis requests are the
predicted, not just possible, source of infeasibility -- this is itself the empirical
compatible-vs-tension check, sharper than Stage 1's hypothesis labels). Converged (or
final, if infeasible) lambdas are then applied FRESH on TEST for the actual gate numbers.

**Gate C2b' (identical bars to C2b, PLUS one addition):** on the FEASIBLE subset of the
18-request panel: (a) mean worst-attribute-satisfaction improvement over B-lambda at
matched joint strength (B-lambda's own s=1.0 reference, unchanged) >=15pp; (b) HR@10
retention within CI of B-lambda at matched joint satisfaction, mean CI lower bound
>=-2pp (paired bootstrap b=10,000, Holm across the feasible-request family). ADDED:
(c) non-inferiority on the 12-request two-attribute subset specifically (feasible ones):
mean (composer-B-lambda) worst-attribute-satisfaction 95% CI lower bound >=-5pp (a
non-inferiority margin, since two-attribute composition was already fine under B-lambda
per Gate C1's own criterion (ii) -- the redesigned composer must not make that subset
worse). All three required for PASS.

**C3' -- Quota-constrained diversity selection.** Replaces C3's lambda-tradeoff MMR
(which failed because satisfaction fell off a cliff before diversity had room to act) with
STRUCTURAL satisfaction: pool_k=200 candidates (4x C3's pool) at C1's calibrated
lambda_60 (unchanged from Stage 2), split into match_pool (match_a>0) and nonmatch_pool
(match_a=0) by construction. quota = round(0.60*10) = 6 -- exactly 6 slots filled greedily
from match_pool, 4 from nonmatch_pool, each slot maximizing 0.5*normalized_backbone_score
+ 0.5*(1-max_similarity_to_already_selected) (same similarity function as C3: 0.5*same
genre + 0.5*(1-normalized V/A distance)), diversity state carried across both sub-pool
selections. Satisfaction is EXACTLY 60% by construction (6/10) -- the cliff mechanism
that broke C3 cannot recur because satisfaction is never traded against diversity, only
WHICH matching/non-matching items fill the fixed quota is.

**Gate C2c' (identical bars to C2c):** (a) coverage at the (structurally exact) 60%
satisfaction operating point within +-5pp of unsteered backbone coverage (62.00%);
(b) HR@10 retention within CI of B-lambda's own top-10-within-pool HR@10 at the same
lambda_60 (mean CI lower bound >=-2pp, paired bootstrap b=10,000). Both required.

**C1b -- Bidirectional calibrator (optional, small).** Extends C1's per-value isotonic
fit to a symmetric lambda range [-lambda_full_type, +1.3*lambda_full_type] (vs. C1's
[0, 1.3*lambda_full_type]), refit on VAL, enabling "less of X" / sub-base-rate targets.
**Pre-declared avoidance panel:** all 19 single-attribute values, target satisfaction
levels {5%, 10%, 20%} (mirrors the original {20,40,60,80} panel, shifted low) --
deliberately includes novelty_tier:TAIL and :TORSO, whose natural (lambda=0) satisfaction
(49.5%, 35.2%) is ABOVE these targets, the exact case C1's original calibrator could not
reach (documented residual in `outputs/PAPER_NOTES.md` §13/§14). **Gate:** overall
(19 values x 3 targets, value-weighted) mean calibration error on this avoidance panel
<=5pp -- same absolute bar as Gate C2a, no relative-improvement clause (there is no
"B-lambda avoidance baseline" to beat, since plain B-lambda has no negative-lambda
concept at all; this is a new capability, not an improvement over an existing one).

**Resource/discipline notes (unchanged from CONTROL_T1_HANDOFF.md §0):** all three
components run on the FROZEN W1a backbone, chunked per-batch forward passes only, no
persisted full user x item matrix, incremental/idempotent outputs. Stop-on-fail is
per-component: a C2' or C3' FAIL does not block the other or C1b. If BOTH C2' and C3'
fail, Stage 2b ends there; Stage 3 proceeds scoped to the calibrator (+C1b if it passed)
plus clean characterizations of the composition/diversity failures (now with TWO
independent redesign attempts each, a stronger negative result than Stage 2 alone), and
the committee memo is the next artifact per the owner's standing instruction.

## 2026-07-17 — Gate C1b (CONTROL-T1 Stage 2b, optional: bidirectional
calibrator, negative-lambda-extended isotonic fit on VALIDATION, evaluated on the
pre-declared avoidance panel on TEST)

**Criterion:** overall mean calibration error on the pre-declared avoidance panel (19 values x 3 targets [0.05, 0.1, 0.2], value-weighted) <= 5.0pp.

**Numbers:** overall mean error=0.973pp. Per-type:
{"genre": 1.086, "novelty_tier": 1.549, "va": 0.496}.

**Verdict: PASS.**

**Action taken:** Bidirectional calibrator clears the avoidance-panel bar; C1b SURVIVES its gate -- sub-base-rate 'avoid X' targets (notably novelty_tier:TAIL/TORSO, unreachable by C1's original lambda>=0 calibrator) are now well-calibrated too.

## 2026-07-17 — Gate C2b' (CONTROL-T1 Stage 2b, C2' component: closed-loop
composer, coordinate proportional-control iteration, target=0.9, tol=0.02,
max_iter=20, warm-started from C1's Gate-C2a calibrator)

**Criterion:** on the FEASIBLE subset of the 18-request panel: (a) mean worst-attribute-satisfaction improvement over B-lambda >= 15.0pp; (b) HR@10 retention CI lower bound >= -2.0pp; (c) non-inferiority on the feasible 2-attribute subset, mean improvement >= -5.0pp. All three required.

**Feasibility:** 13/18 requests converged within 20
iterations; infeasible (Pareto-point reported, excluded from the gate denominator):
['c2:EXT_HIGH_A+HEAD', 'c3:pop+HVHA+HEAD', 'c3:soul+HVLA+TORSO', 'c3:electronic+LVLA+HEAD', 'c3:singer-songwriter+EXT_HIGH_A+HEAD'].

**(a) Satisfaction improvement (feasible only):** mean = -5.428719960726225pp (needs
>=15.0pp). Pass: False.

**(b) HR@10 retention (feasible only):** mean CI lower bound = 9.7205pp
(needs >=-2.0pp). Pass: True.

**(c) 2-attribute non-inferiority (feasible only, pooled bootstrap, caveat: per-request
repeats of the same TEST population are not independent draws):** mean =
-6.662968635559082pp, 95%-CI lower bound = -6.722181144258742pp (needs
>=-5.0pp). Pass: False.

**Verdict: FAIL.**

**Action taken:** Closed-loop composer failed its gate -- reported as failed and dropped, per the handoff's standing rule. C2 (Stage 2, additive) also failed; both composer designs attempted so far have failed, a stronger negative result than either alone.

## 2026-07-17 — Gate C2c' (CONTROL-T1 Stage 2b, C3' component:
quota-constrained diversity selection, pool_k=200, quota=6/10, lambda_60 from
C1's calibrator, 19-request single-attribute panel, structural 60% satisfaction)

**Criterion:** (a) mean coverage gap at the structural 60% satisfaction operating point within +-5.0pp of unsteered backbone coverage (62.00%); (b) HR@10 retention within CI of B-lambda at the same point (mean CI lower bound >= -2.0pp). Both required.

**(a) Coverage:** mean gap = +23.04pp (needs |gap|<=5.0pp);
0/19 requests individually clear it. Pass: False.

**(b) HR@10 retention:** mean 95%-CI lower bound of (quota-B-lambda) HR@10 diff =
-7.96pp (needs >=-2.0pp); 0/
19 requests individually clear that floor. Pass: False.

**Verdict: FAIL.**

**Action taken:** Quota-constrained diversity selection failed its gate -- reported as failed and dropped. Both diversity designs (C3, C3') have now failed.

## 2026-07-17 — T1: provenance record, dual Stage 2b execution

**What this repository can independently attest (verified this session):** as executed and
recorded in this repo, Stage 2b's C1b/C2b'/C2c' gates each appear exactly ONCE in this
file, each with a single-timestamped output JSON (`gate_c1b_results.json` 15:04:08,
`gate_c2bprime_results.json` 15:39:07, `gate_c2cprime_results.json` 15:48:44, all
2026-07-17). Prior to this session's T1b (immediately above this entry), the repository
had no commits (`git log` returned none; the T1b initial commit is the first). No
artifact of a second Stage 2b execution -- differently-parameterized code, a second set
of dated entries, a second set of output files, or any git history predating T1b --
exists anywhere in this repository as of this writing. This is independently verifiable
by anyone with access to the repo; it is not a claim resting on the assistant's memory of
the session alone.

**Owner's account (2026-07-17, relayed directly, NOT independently verifiable from
repository artifacts):** Stage 2b was in fact executed twice. The first execution's
results were lost when the session that produced them was rewound; at that point in the
session's history the repository had no version control, so nothing from that execution
survives to check against. The owner-provided v1 numbers, recorded here as reported and
exactly as received, with no independent recomputation or verification performed:

| Component | v1 (owner-reported, unverifiable) | Canonical (this repo, Gate {C1b,C2b',C2c'} above) | Verdicts agree? |
|---|---|---|---|
| C1b avoidance-panel error | 1.21pp | 0.97pp | Yes -- both PASS (<=5pp bar) |
| C2' worst-attr improvement / infeasible count | -18.51pp, 7/18 infeasible | -5.43pp, 5/18 infeasible | Yes -- both FAIL |
| C3' coverage gap | 21.90pp | 23.04pp | Yes -- both FAIL |

**No outcome-based variant selection occurred.** Both variants' verdicts agree on every
component (C1b PASS/PASS, C2' FAIL/FAIL, C3' FAIL/FAIL) -- there was no scenario in which
"canonical" was chosen because it gave a more favorable answer; the choice of the
repository-verified run as canonical follows from it being the only one with surviving,
checkable artifacts, independent of which way either run's numbers came out. The v1
figures are recorded for methods-section completeness (documenting that a rewind
occurred and that it does not appear to have changed any conclusion) and carry
correspondingly weaker provenance than every other number in this file -- they should not
be cited as independently-reproduced results, and any future reader relying on them
should know they rest on the owner's account of a session this repository cannot
reconstruct. **Designated canonical: the Gate C1b / C2b' / C2c' entries recorded earlier
in this file, dated 2026-07-17, with on-disk artifacts as described above.**

## 2026-07-17 — T2 pre-registration (final composer analysis; written BEFORE any T2
computation -- no result below this line existed when this entry was written)

"No reruns" (Stage 2b pre-registration's framing) is clarified by the owner: no changes
to the C2' or B-lambda MECHANISMS, no re-tuning, no redesign. New measurement forward
passes of the frozen mechanisms are authorized -- this section pre-registers exactly what
those passes will be before they are run.

**Operating-point grids (declared now, fixed):**
- B-lambda: the EXISTING s-grid, unchanged -- `C1.S_GRID` = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5,
  0.6, 0.7, 0.8, 0.9, 1.0] (11 points), scored via the SAME `composed_score_curve` function
  used unchanged since Stage 2 (`control_t1/stage2_components/common2.py`) -- no code
  changes.
- C2' (closed-loop composer): a NEW fixed target grid (declared here, not tuned to the
  outcome) -- TARGET_GRID = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.80, 0.90] (8 points,
  chosen to include the three matched points 50/65/80% EXACTLY as closed-loop targets,
  not interpolated). For each request x each target, the SAME closed-loop control loop as
  Stage 2b (proportional-control coordinate update, tol=0.02, max_iter=20, K=0.5*
  lambda_full_type[a]) runs unchanged, warm-started from C1's calibrator evaluated AT that
  target (generalizing Stage 2b's single warm-start-at-0.90 to warm-start-at-the-target-
  being-solved, a strictly better starting point, not a mechanism change -- the warm-start
  formula itself, "start from C1's per-value calibrated lambda at the target," is
  unchanged). Convergence status (feasible/infeasible) is recorded per (request, target)
  and reported, but per-point results are NOT excluded from the frontier/pooled bootstrap
  on infeasibility (unlike Gate C2b's denominator exclusion) -- this is a descriptive
  frontier construction, not a repeat of that gate; infeasible points are flagged, not
  dropped.

**Matched satisfaction points:** {50%, 65%, 80%}, unchanged from the owner's instruction.
For B-lambda (coarser 11-point grid), the operating point used at each matched level is
the NEAREST grid point by achieved mean satisfaction (per request) -- the same
matched-operating-point convention used throughout this project (Stage 1 criterion iii,
Gate W1b's own precedent). For C2' the matched level is an EXACT closed-loop target (by
construction, achieved within tol=0.02) -- this asymmetry (B-lambda: nearest available
grid point vs. C2': exact target) is a real methodological difference between the two
curves and will be reported plainly, not smoothed over.

**Pooling for CIs:** per-example (C2'-B-lambda) HR@10 diffs at each matched satisfaction
level are pooled across all 18 composed requests into ONE paired bootstrap (b=10,000),
same convention as Stage 2b's Gate C2b' clause (c) non-inferiority check, with the SAME
non-independence caveat (per-request repeats of the same 15,000-example TEST population
are not independent draws; flagged, not corrected for).

**Survival criterion (UNCHANGED from the owner's instruction, restated verbatim):** C2' is
a surviving component ("retention-preserving composition") IFF its curve strictly
dominates B-lambda's on a CONTIGUOUS region covering >=2 of the 3 matched points {50,65,80%}
with CIs excluding zero (pooled CI lower bound > 0 at each dominating point). "Contiguous"
= an adjacent pair in satisfaction order (50&65, or 65&80) or all three, not a
non-adjacent pair (50&80 without 65) skipping the middle point. Otherwise: FAIL, final,
characterized negative -- no further composer work occurs regardless of near-misses.

**Separate, descriptive, no-gate table:** infeasibility detections from the ALREADY-
COMPUTED canonical Stage 2b C2' run (target=0.90, the 5 infeasible requests recorded in
that gate's own results) tabulated against Stage 1's crowd-out flags (`criterion_2_
composition_table`'s `worst_lt_half_best` field, `outputs/stage1_results.json`) -- this
uses EXISTING outputs only, no new computation.

## 2026-07-17 — T3 cross-reference (SCALE-KT2 budget audit)

T3 (the Amazon Beauty popularity-gap budget audit) is a SEPARATE investigation from
CONTROL-T1 per `CONTROL_T1_HANDOFF.md` §6 ("activates only after CONTROL-T1's Gate C1
verdict and only by a separate handoff") and is pre-registered and logged in its own
file, `scale_kt2/outputs/DECISION_SCALEKT2.md`, not duplicated here. Noted here only so
this file's own T1-T3 sequence is traceable end to end.

## 2026-07-17 — T2 result: composer frontier + final disposition

**Criterion (verbatim from the T2 pre-registration above):** C2' survives ('retention-preserving composition') iff its curve strictly dominates B-lambda's on a contiguous region covering >=2 of the 3 matched points {50,65,80}% with pooled CIs excluding zero (lower bound > 0). Otherwise FAIL, final.

**Matched points (pooled bootstrap, b=10,000, N per point = 18 requests x 15,000 =
270,000, same non-independence caveat as before):**
{
  "50": {
    "mean_diff_pp": 11.231851851851852,
    "ci95_pp": [
      11.082222222222223,
      11.37925925925926
    ],
    "p_value": 0.0,
    "n_pooled": 270000,
    "dominates": true
  },
  "65": {
    "mean_diff_pp": 6.52925925925926,
    "ci95_pp": [
      6.397407407407407,
      6.663703703703703
    ],
    "p_value": 0.0,
    "n_pooled": 270000,
    "dominates": true
  },
  "80": {
    "mean_diff_pp": 3.0577777777777775,
    "ci95_pp": [
      2.947037037037037,
      3.1655555555555557
    ],
    "p_value": 0.0,
    "n_pooled": 270000,
    "dominates": true
  }
}

**Dominant at 3/3 matched points; contiguous requirement met: True.**

**Verdict: PASS.**

**Action taken:** C2' dominates B-lambda on a contiguous majority of the matched satisfaction points with CIs excluding zero -- C2' is retained as a surviving component ('retention-preserving composition'), a narrower claim than full composition success.

**Descriptive: infeasibility detection vs. Stage 1 crowd-out flags (existing outputs
only, no gate).** Stage 1 flagged 4/18 composed requests as crowd-out
broken (worst-attribute satisfaction <50% of best, at s=1.0, criterion (ii)'s underlying
per-request check). Stage 2b's C2' (at target=90%, the canonical run) declared
5/18 infeasible. Overlap: 4 detected by both,
1 detected by C2' only (not flagged by Stage 1's binary threshold),
0 flagged by Stage 1 only (not infeasible for C2'). Full table in
`t2_composer_frontier_results.json`.
