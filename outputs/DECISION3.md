# DECISION3 — STEER-P1 / SCALE-KT

Dated gate entries, applying `STEER_SCALE_DUAL_PILOT_HANDOFF.md`'s pre-registered criteria
verbatim against computed numbers. Per §7: gates are evaluated exactly as written, a
near-miss is a miss, no post-hoc bar edits.

## 2026-07-15 — Gate A1 (Stage A1: conditioned training + accuracy anchor)

**Criterion:** unconditioned (NULL-token) HR@5 within +-1.0pp of plain SASRec's reference
34.37 (`legacy_io/PROVENANCE.md`).

**Numbers** (`outputs/pilotA_gateA1_results.json`): overall unconditioned HR@5 = 34.16,
repeat HR@5 = 56.88, novel HR@5 = 20.79. Diff vs reference = -0.21pp.

**Verdict: PASS.** Conditioning integration (additive genre-token embedding + p=0.5 CFG
dropout on top of the M4A-tuned SASRec backbone) does not measurably damage the
unconditioned backbone. Training config: hidden=128, lr=1e-3, seed=1997, blocks=2, heads=2,
dropout=0.2, max_len=50, cond_dropout_p=0.5, 40 epochs (no early stop -- val NDCG@10 still
rising at epoch 39, see `outputs/pilotA_train_meta.json`).

**Action taken:** proceed to Stage A2.

## 2026-07-15 — Gate A2 (Stage A2: oracle-conditioned accuracy)

**Criterion:** oracle-conditioned (true target's genre token) HR@5 >= plain SASRec + 5.0pp,
paired bootstrap 95% CI on (oracle - reference) excluding +2.0pp (CI lower bound > 2.0pp).

**Numbers** (`outputs/pilotA_gateA2_results.json`): oracle HR@5 = 55.30, reference HR@5 =
34.37, mean diff = +20.93pp, 95% CI [20.25, 21.63]pp (paired bootstrap, b=10000, seed=1997,
per `legacy_io/significance.paired_bootstrap`).

**Verdict: PASS**, decisively -- the mean gain (+20.93pp) is ~4x the pre-registered 5.0pp
floor, and the entire 95% CI sits more than 18pp above the 2.0pp exclusion floor. The model
is clearly and strongly exploiting the genre condition when it is told the true answer's
genre; this is exactly the behavior Gate A2 is checking for (a model that ignores the
condition would show near-zero gain here).

**Action taken:** proceed to Stage A3 (steering sweep).

## 2026-07-15 — Gate A3 (Stage A3: steering sweep, "the dial") — FAIL, Pilot A STOPPED

**Criterion (both required):** (i) monotonicity -- control satisfaction non-decreasing in
w for >=8/10 panel genres (Spearman >= 0.9); (ii) dynamic range -- mean control
satisfaction at best w >= 3x its w=0 value. Panel: 8 most frequent M4A test-target genres
(pop, indie rock, electronic, alternative rock, singer-songwriter, hard rock, soul, indie
pop) + 2 mid-frequency (punk, synthpop), selected by test-set target-genre frequency before
running the sweep (`probes/pilotA_steering/eval_steering_sweep.py` docstring).

**Evaluation-design correction made during this stage** (reported per §7's instruction to
verify anomalies rather than silently fix-and-rerun): the first sweep attempt restricted
each panel genre's evaluation to test examples whose TRUE target already belonged to that
genre (carrying over Gate A2's oracle-subset design). That produced control satisfaction
~95% already at w=0 by construction (w=0 there is just the plain oracle-conditioned pass on
a population already known to want that genre) -- a ceiling effect from the eval design,
not a finding about the dial. Corrected to evaluate every panel genre against the FULL
15,000-example test population (not filtered by true target genre) -- the design that
actually tests whether the CFG dial pulls a general population toward a requested genre.

**Numbers after correction** (`outputs/pilotA_steering_sweep_results.json`,
`outputs/pilotA_gateA3_results.json`): monotonicity clears easily (Spearman ~1.0 for
10/10 panel genres -- satisfaction rises smoothly and monotonically with w in every case).
Dynamic range **fails**: mean w=0 satisfaction = 88.9%, mean best-w (w=4) satisfaction =
100.0%, ratio = 1.13x (required >= 3.0x).

**Root-cause diagnosis** (per §7, verified before reporting): the failure is not a wiring
bug. A direct diagnostic -- top-10 genre-match rate under a PURE NULL pass (no conditioning
applied at all, i.e. not even w=0's plain-conditioned pass) -- gives sensible baseline rates
matching natural genre frequency (pop 6.95%, indie rock 4.20%, punk 0.97%, synthpop 1.24%).
But the moment conditioning is applied at all (w=0: `last + genre_emb(g)`, no CFG boost),
satisfaction jumps to 83-92% across the panel -- i.e. nearly all of the model's steering
power is contained in "conditioned vs. not," not in the continuous w-extrapolation dial.
Embedding-norm check (genre_emb mean norm 7.84 vs item_emb mean norm 10.50, NULL-token
genre_emb norm 0.99) shows no gross scale pathology (e.g. a runaway/exploded genre
embedding) -- the additive conditioning mechanism itself is simply a very strong, close-to-
saturating "genre prior" once active at all, leaving the w-sweep almost no marginal dynamic
range to add on top of it. This is consistent with Gate A2's own numbers (oracle
conditioning: +20.9pp HR@5 gain) -- the conditioning signal is strong exactly as A2 wanted,
but that same strength is what saturates Gate A3's specific dial-travel criterion.

**Verdict: FAIL.** Per the handoff's pre-registered action: "the dial doesn't function;
STOP." Both A3 sub-criteria are required and dynamic range fails decisively (1.13x vs a
3.0x floor) even after correcting the evaluation design and verifying the result isn't a
pipeline bug.

**Action taken: Pilot A STOPPED at Stage A3, per binding instruction.** Stage A4 (frontier
vs. re-ranker) is NOT run -- the handoff's own rule is that a failed gate stops the
affected pilot immediately, and does not permit running later stages "just to see."

**Diagnosis for the record (not a redesign, per §7 -- "diagnose only enough to describe
the failure"):** the architectural choice made for this pilot -- additive conditioning
(`last + genre_emb(cond)` before the tied-embedding dot product) with p=0.5 CFG dropout --
produces a control signal that is strong enough to pass Gate A2 (oracle accuracy) but too
close to saturating/binary in its effect to produce a smooth, wide-dynamic-range dial as
Gate A3 requires. A softer conditioning mechanism (e.g. a learned, smaller-magnitude scale
on the genre embedding, or concatenation-based fusion instead of direct addition into the
scoring vector) might behave differently, but implementing and testing that is a new
architecture choice, out of scope for this stopped pilot per the compressed-scope rules in
§1 ("no extra attributes/architectures/losses inside the pilot"). Per §7: "A stopped pilot
is a successful pilot -- the deliverable is the decision, not a positive number."

## 2026-07-16 — Gate B1 (Stage B1: gBCE-SASRec under identical fixed budget)

**Criterion:** does gBCE-SASRec beat popularity on HR@10 by >= 2x? PASS (gap closed) ->
direction DEAD, STOP Pilot B. FAIL (gap persists) -> proceed to B2.

**Setup:** identical architecture/budget to the P2-AMZ reference SASRec (hidden=128, 2
blocks, 2 heads, dropout 0.2, max_len=50, lr=1e-3, seed=1997, batch=512, up to 40 epochs,
same train/val/test splits) -- ONLY the loss changed: full-softmax CE -> gBCE
(negs_per_pos=256, t=0.75, transcribed and verified against the public gSASRec repo, see
`probes/pilotB_scale/verify_gbce_toy.py`, ALL CHECKS PASSED, real-run beta=0.2509).

**Numbers** (`outputs/pilotB_gateB1_results.json`): gBCE-SASRec HR@10 = 0.1527%, HR@5 =
0.1438%. Popularity HR@10 = 0.8839% (2x threshold = 1.7678%). Reference (full-softmax CE)
SASRec HR@10 = 0.1571% -- i.e. gBCE landed essentially AT the reference's level (very
slightly below it), not meaningfully different.

**Verdict: FAIL (gap persists).** gBCE-SASRec does not come close to the 2x-popularity bar
(0.1527% vs 1.7678% needed), and does not improve on the reference at all.

**Diagnosis (per §7, checking an unexpected result before proceeding):** the near-identical
outcome to the reference is not surprising on reflection, and not evidence of an
implementation bug -- gBCE is specifically designed to correct OVERCONFIDENCE caused by
training with a small number of SAMPLED negatives against a full catalog (the calibration
mismatch between train-time negative-sampling rate and eval-time full-catalog ranking).
The reference model was trained with full-softmax cross-entropy, which has no
sampled-negative overconfidence to correct in the first place -- so gBCE "fixing" a
pathology the reference never had explains why both land in the same low-performing
neighborhood. Val NDCG@10 rose gradually and plausibly over all 40 epochs (0.0556 ->
0.0585, no early stop, no divergence/NaN, no plateau-at-init) -- consistent with normal
training on a genuinely hard, sparse, near-zero-repeat catalog (207,649 items, ~21
interactions/item on average, ~0% repeat structure per P2-AMZ), not with a broken loss.
This is consistent with -- and reinforces -- P2-AMZ's own finding that the reference
SASRec's weakness on this catalog is a data/budget/sparsity property, not merely an
artifact of the (previously suspected) full-softmax-vs-BCE loss choice.

**Action taken:** proceed to Stage B2 (sampled softmax + logQ correction).

## 2026-07-16 — Gate B2 (Stage B2: sampled softmax + logQ correction) — FINAL Pilot B gate

**Criterion:** does sampled-softmax+logQ SASRec beat popularity on HR@10 by >= 2x? If
popularity still wins after BOTH known corrections (gBCE in B1, logQ here) -> genuine open
problem confirmed. There is no further stage after B2 per the handoff -- this is Pilot B's
terminal gate regardless of outcome.

**Setup:** identical fixed budget/architecture to the reference and B1 (hidden=128, 2
blocks, 2 heads, dropout 0.2, max_len=50, lr=1e-3, seed=1997, batch=512, up to 40 epochs, no
early stop triggered). Loss: standard softmax cross-entropy over
[positive, 256 sampled negatives], both corrected by `logit - log(Q(item))` where Q is the
training-target popularity distribution (Laplace-smoothed, alpha=1.0) that negatives are
actually drawn from -- formula verified via websearch against Yi et al. 2019 ("Sampling-
Bias-Corrected Neural Modeling for Large Corpus Item Recommendations", RecSys 2019) before
writing the training script (`probes/pilotB_scale/train_logq_sasrec.py`). This is a
different correction from B1's gBCE: gBCE calibrates for a fixed uniform sampling RATE;
logQ corrects for a non-uniform (popularity-proportional) sampling DISTRIBUTION.

**Numbers** (`outputs/pilotB_gateB2_results.json`): logQ-SASRec HR@10 = 0.1545%, HR@5 =
0.1439%. Popularity HR@10 = 0.8839% (2x threshold = 1.7678%).

**All three variants land within a tight band, all far below popularity:**

| variant | HR@10 | vs. popularity (0.8839%) |
|---|---|---|
| reference (full-softmax CE) | 0.1571% | 0.178x |
| B1: gBCE (negs=256, t=0.75) | 0.1527% | 0.173x |
| B2: sampled softmax + logQ (negs=256) | 0.1545% | 0.175x |

**Verdict: FAIL (gap persists). FINAL: GENUINE_OPEN_PROBLEM_CONFIRMED.** Popularity beats
SASRec under this fixed budget on this catalog regardless of which of three
well-established loss corrections is used (plain full-softmax CE, gBCE, sampled-softmax+
logQ) -- all three cluster within 0.044pp of each other (0.1527-0.1571%), a tighter spread
than the gap to popularity itself. This is strong convergent evidence that the loss
function is not the bottleneck at all on Amazon Beauty's 207,649-item, ~0%-repeat,
~21-interactions/item catalog within this fixed epoch/architecture budget -- both
candidate "known fixes" were tried and both failed to move the needle, exactly the
condition under which the handoff calls this a genuine, pre-registered open problem rather
than a solved pathology.

**Action taken: Pilot B CONCLUDES here** (no B3 -- the handoff specifies only two
corrections). Direction "survives its own funeral audition": SASRec's inability to beat
popularity on this large, sparse, zero-repeat catalog is not explained away by either
known loss-calibration fix, and is a legitimate candidate for further thesis-level
investigation (root cause is more likely architecture capacity, training budget, or a
more fundamental data/task mismatch than a negative-sampling calibration issue).

## 2026-07-16 — Gate A'1 (STEER-P1-PRIME, Stage A'1: checkpoint reload sanity)

Per `STEER_P1_PRIME_HANDOFF.md`, a FRESH pre-registration of a materially different dial
mechanism (interpolation between pure-NULL and full conditioning) -- does NOT relitigate
Gate A3's FAIL above, which stands as recorded. ZERO training; inference-only reload of
the existing Stage-A1 checkpoint (`outputs/pilotA_control_sasrec_state.pt`).

**Criterion:** reload the checkpoint and reproduce, exactly (tolerance +-0.05pp): the
already-recorded unconditioned HR@5 = 34.16 and oracle-conditioned HR@5 = 55.30.

**Numbers** (`outputs/pilotAprime_gateA1prime_results.json`): reload unconditioned HR@5 =
34.16 (diff 0.0000pp), reload oracle HR@5 = 55.30 (diff 0.0000pp).

**Verdict: PASS**, exact reproduction to numerical noise (both diffs 0.0pp). Checkpoint and
eval harness are unchanged and faithful; proceed to Stage A'2.

## 2026-07-16 — Gate A'2 (STEER-P1-PRIME, Stage A'2: the interpolation sweep)

**Mechanism (pre-registered, the only one tested):** blended scoring
`score(alpha) = (1-alpha)*logits_NULL + alpha*logits_cond(g)`, alpha in {0, 0.05, 0.1, 0.15,
0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0}, where `logits_NULL` is the pure NULL-token pass
(`model(seq, cond=NULL)`, the same tensor used as the CFG-extrapolation baseline in
`probes/pilotA_steering/eval_steering_sweep.py`) and `logits_cond(g)` the genre-g-conditioned
pass (Gate A3's old w=0). Note alpha=0 is the true unconditioned baseline (Gate A3's "pure
NULL" diagnostic, 1-7% natural base rates) and alpha=1 is Gate A3's old w=0 (83-92%
satisfaction) -- this pilot deliberately probes the segment Gate A3 skipped.

Memory-safe union-of-top-1000 blending implemented per `STEER_P1_PRIME_HANDOFF.md`'s
implementation note (`probes/pilotA_prime/eval_interp_sweep.py`): per batch/genre, top-1000
candidates cached under each pass, concatenated (<=2000), true duplicates (an item ranked in
both top-1000s) detected via sort+adjacent-diff and masked to -1e30 in both cached value
arrays before blending -- never a full (batch, n_items) score matrix formed for the blend
itself. Panel: same 10 Gate-A3 panel genres, full 15,000-example test population for every
panel genre (the corrected Gate-A3 design, unchanged).

**Audit** (1% of test examples, all genres x alphas, 16,500 checks total): 0 violations: the
theoretical bound on any excluded item's blended score never exceeded the reported top-10's
own minimum blended value (max slack = -1.76, i.e. comfortably negative/safe throughout).
Union-of-top-K approximation confirmed sound.

**Honesty check** (per handoff §6): alpha=0 satisfaction per genre reproduces Gate A3's
pure-NULL diagnostic base rates exactly -- pop 6.95%, indie rock 4.20%, punk 0.97%, synthpop
1.24% (all 10 genres in the 0-10% band). No pipeline discrepancy.

**Numbers** (`outputs/pilotAprime_results.json`, `outputs/pilotAprime_gateA2_results.json`),
mean curve across the 10 panel genres:

| alpha | 0 | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 | 0.4 | 0.5 | 0.65 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean control satisfaction | 2.8% | 3.9% | 5.5% | 7.8% | 10.9% | 19.8% | 31.8% | 45.2% | 64.0% | 78.0% | 88.9% |
| mean HR@10 (accuracy retention) | 39.5% | 39.5% | 39.4% | 39.2% | 38.7% | 37.5% | 35.6% | 33.0% | 28.2% | 23.1% | 17.0% |

**GATE A'2 -- "dial, not switch" (all three required):**
1. **Monotonicity: PASS.** Mean curve strictly non-decreasing; Spearman >= 0.9 for 10/10
   panel genres (rho = 1.0 for every genre).
2. **Resolution: PASS.** All 11 alpha grid points fall within [base rate 2.8%, 95% of
   alpha=1's 88.9% = 84.4%] except alpha=1.0 itself (which sits just above the 95% span by
   construction) -- 10 points in-span (>= 5 required). Max adjacent-point jump = 18.8pp (<=
   25pp required), between alpha=0.5 and alpha=0.65.
3. **Graceful retention: PASS.** Mid-travel operating point (target = base_rate + 50% of
   total travel = 45.9% satisfaction) falls at alpha=0.5. HR@10 there = 33.0% vs. HR@10 at
   alpha=0 = 39.5% -- retention ratio = 83.4% (>= 50% required, cleared with a wide margin).

**Verdict: PASS, decisively on all three sub-criteria.** Unlike Gate A3's w-extrapolation
segment (which starts already-saturated at w=0's 83-92% satisfaction), the interpolation
segment between pure-NULL and full conditioning produces a smooth, high-resolution,
graceful-retention dial: satisfaction climbs from a ~3% natural base rate to 89% over eleven
well-spaced operating points, with no single alpha step costing more than 18.8pp of the
89pp of total travel, and the model retains 83% of its unconditioned accuracy at the
midpoint of that climb. This directly reverses Gate A3's "the dial doesn't function"
finding for THIS segment of the scoring space -- the earlier finding stands for w >= 0
extrapolation specifically (no headroom there, since w=0/alpha=1 is already
near-saturating), but the interpolation segment Gate A3 skipped is exactly where the
control authority lives.

**Action taken:** proceed to Stage A'3 (re-armed frontier vs. re-ranking).

## 2026-07-16 — Gate A'3 (STEER-P1-PRIME, Stage A'3: re-armed frontier vs. post-hoc
re-ranking, = original Gate A4, unchanged criterion)

Runs only because Gate A'2 PASSED, per the handoff's binding sequencing rule.

**Baseline substitution (logged, not hidden):** "plain SASRec" for the top-1000 re-ranker
baseline is the control-SASRec's own NULL-token pass (`logits_NULL`, cond=NULL_INDEX) --
Gate A1 already established this reproduces plain SASRec's unconditioned HR@5 to within
0.21pp (34.16 vs. 34.37), and it is the only backbone available under this pilot's
ZERO-training, inference-only budget with cached top-1000 logits (the old repo's
`legacy_io.load_predictions('sasrec')` stores only top-100, insufficient for a top-1000
re-ranker). This is the same `logits_NULL` tensor used as Stage A'2's alpha=0 anchor.

**Lambda grid** (`probes/pilotA_prime/eval_frontier.py`): {0, 0.1, 0.3, 1, 3, 10, 24.53,
30}, 8 values spanning "no effect" (lambda=0) to "full constraint" (lambda_full = 24.53,
computed per-run as the worst-case intra-top-1000 score spread (19.53) plus a 5.0 safety
margin -- guaranteed, by construction, that every genre-matching top-1000 candidate outranks
every non-matching one at lambda_full, for every example).

**Recall ceiling** (control satisfaction achievable given only top-1000 candidates,
reported explicitly per the handoff): mean 77.9% at lambda_full across the 10 panel genres
(range 57.2% (punk) to 90.8% (pop, alternative rock)) -- the re-ranker's ceiling because it
can only ever promote items already inside plain SASRec's top-1000.

**GATE A'3 criterion:** conditioned (alpha) curve strictly dominates re-ranker (lambda)
curve on some contiguous control-satisfaction region, OR matches it while oracle HR@5
(55.30) exceeds what re-ranking achieves at full constraint.

**Numbers** (`outputs/pilotAprime_frontier_results.json`, `outputs/fig_frontier.{png,pdf}`):
overlapping satisfaction range for both curves = [2.8%, 77.9%]. Interpolating both mean
curves onto a shared grid: the alpha-curve strictly dominates (higher mean HR@10 at matched
control satisfaction) on the contiguous region [35.7%, 77.9%] of control satisfaction --
**dominance criterion PASSES** on its own. Additionally, and independently sufficient: at
lambda_full (full constraint), the re-ranker's HR@10 collapses to 13.7% -- far below the
oracle-conditioned HR@5 of 55.30 -- **the OR-clause also passes**.

**Verdict: PASS, on both sub-clauses independently.** The conditioned model's frontier is
not merely comparable to post-hoc re-ranking -- it strictly dominates across most of the
useful satisfaction range (35.7-77.9%) and, at the high-constraint end where the re-ranker
is recall-ceiling-limited to items already in plain SASRec's top-1000, the re-ranker's
accuracy collapses far more sharply than the conditioned model's does. "Re-ranking
suffices" is REJECTED as a finding for this architecture.

**Action taken: STEER-P1-PRIME PASSES all three gates (A'1, A'2, A'3).** Per
`STEER_P1_PRIME_HANDOFF.md` §5, `outputs/fig_dial_curve.{png,pdf}` and
`outputs/fig_frontier.{png,pdf}` are the Figure-1/frontier candidates for the proposal;
`PAPER_NOTES.md` updated to support the protocol-thesis branch (the continuous dial exists;
architectural-control-signal thesis is the supported framing over calibrated-magnitude
conditioning, which was the fallback branch had this pilot found a switch instead).

**Relationship to Gate A3's FAIL (not a contradiction, per the handoff's own framing):**
Gate A3 tested CFG extrapolation (w >= 0, equivalently alpha >= 1 in this pilot's
parameterization) and correctly found no headroom there -- w=0/alpha=1 was already
saturating (83-92%/88.9% satisfaction). STEER-P1-PRIME tested a materially different,
freshly pre-registered mechanism (interpolation, alpha in [0,1], the segment BELOW w=0/
alpha=1 that Gate A3's design never swept) and found the control authority lives there
instead. Both findings are correct and consistent: the model's steering power is
concentrated in the "how much of full conditioning to apply" question, not in
"extrapolating past full conditioning."
