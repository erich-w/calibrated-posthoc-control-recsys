# DECISION2 — MODEGATE-P0X

Applying the pre-committed decision tree from `MODEGATE_P0X_CLAUDE_CODE_HANDOFF.md` §5,
verbatim, against the computed verdicts.

## Verdicts

| Probe | Verdict | Key numbers |
|---|---|---|
| **D2** (M4A region-retrieval gate) | **FAIL** | Best channel genres_tfidf: median rank 4,353 (need ≤1,130), HR@500 19.43% (need ≥20%, near-miss). Clearly beats popularity at every K, but misses both pre-registered absolute bars. |
| **P2-AMZ** (Amazon content probe) | **FAIL** | Criterion (a) technically passes (primary HR@10 is 3.74× the reference SASRec's), but only because that reference SASRec is itself very weak on this catalog (207,649 items) — it's beaten by plain popularity. Criterion (b) fails outright: primary content channel's HR@5 is *significantly worse* than popularity (ratio 0.50×, p≈0, 95% CI entirely negative), the opposite of the required direction. |

## Decision tree lookup

| D2 | P2-AMZ | Decision |
|---|---|---|
| FAIL | PASS | AMAZON-PRIMARY GO |
| PASS | FAIL | ANOMALY |
| PASS | PASS | DUAL-TRACK GO |
| **FAIL** | **FAIL** | **→ CONTENT-FUSION DIRECTION DEAD across probes** |

## Result: FAIL / FAIL

Per the handoff's pre-committed table, this branch reads verbatim:

> CONTENT-FUSION DIRECTION DEAD across probes. DECISION2.md states this plainly, compiles the
> full evidence dossier (Probe 2, D1, D2, P2-AMZ), and recommends the pre-committed fallback
> conversation with the professors (controllability framing or an alternative architecture
> contribution). No further content experiments.

## Evidence dossier (compiled, per the handoff)

1. **Probe 2** (Music4All-Onion, novel slice): best channel genres_tfidf beats popularity by
   +0.37pp HR@5 (significant, p=0.0002) but is 13× below the pre-registered 5.0pp practical
   floor. **FAIL.**
2. **D1** (popularity-stratified breakdown): SASRec does *not* collapse on the tail in this
   dataset — its HR@5 actually *increases* monotonically HEAD→TORSO→TAIL (11.93%→19.62%→24.14%
   within the novel slice). Content stays uniformly weak (never clears ~1% HR@5) at every
   stratum. The SASRec/content ratio does narrow toward the tail (64.5×→27.1×), a faint echo of
   the literature's "content helps most where CF is data-starved" story, but it is swamped by
   CF getting *stronger* on the tail, not weaker — there is no cold-start gap here for content to
   fill. Descriptive, no pass bar, but the finding is unambiguous: this dataset's tail is not
   where the content-fusion thesis needs it to be.
3. **D2** (region-retrieval gate): content clearly beats popularity at every rank cutoff tested
   (e.g. HR@500 19.43% vs 10.54%) but misses both pre-registered absolute thresholds. **FAIL**
   (near-miss on HR@500 specifically — 19.43% vs a 20% bar).
4. **P2-AMZ** (Amazon Beauty_and_Personal_Care): on a dataset engineered to have *zero* repeat
   structure (0.00% repeat fraction, verified against Probe 0), where content-for-cold-start
   should have its best possible shot, content-kNN (MiniLM sentence embeddings) is *significantly
   worse than a plain popularity baseline* on HR@5 (0.32% vs 0.64%, about half as good, p≈0)
   and does not even localize the target region better than popularity (median rank 50,421 vs
   12,962). The one criterion it does clear (beating a coarse reference SASRec on HR@10) does so
   only because that reference SASRec itself badly underperforms popularity on this
   207,649-item catalog — a data point about the reference model's undertrained state on a
   large catalog within a fixed epoch budget, not about content's usefulness. **FAIL.**

## Deferred action (explicit)

The handoff's own decision tree, under the PASS/PASS or FAIL/PASS branches, calls for launching
FDSA-lite training pilots (on M4A, Amazon, or both). **That action is not applicable here** —
both branches were FAIL, so the tree itself calls for no further content experiments. This is
independent of, and separately reinforced by, direct user instruction this session that Probe 3
/ FDSA-lite must not be started under any circumstances regardless of what the D2 or P2-AMZ
verdicts turned out to be.

## Recommendation

Per the handoff's own pre-committed language: **proceed to the fallback conversation with the
professors** — either an explicit controllability framing for the mode-gate architecture (using
what these probes established: content signal exists and is measurable, is even statistically
significant in places, but is consistently too weak in absolute/practical terms across two very
different datasets to justify a content-fusion architecture on its own), or an alternative
architecture contribution not premised on content improving next-item accuracy. No further
content-channel experiments are recommended on either dataset without a materially different
approach (e.g. a different task formulation than next-item HR, a different content
representation not yet tried, or a different problem framing entirely) — and any such change
would itself need fresh pre-registration, not a rerun of these same probes with adjusted bars.
