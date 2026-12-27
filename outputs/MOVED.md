# MOVED — S1 directory-normalization mapping (old → new)

CONTROL-T2 §S1.2 asks that every phase's artifacts sit under a consistent `<phase>/{code,
outputs,logs}` pattern, with any physical relocation recorded here so DECISION-file path
references stay resolvable (**DECISION entries are append-only and their paths are NOT edited;
this file is the bridge**).

## Decision: no result artifacts were physically relocated in this sweep

After inventorying every artifact (see `outputs/RESULTS_INDEX.md`), the S1 sweep **did not move
any result file**. Rationale, recorded for the owner review:

1. **Producing scripts hard-code their output paths.** Every result JSON/figure is written to a
   literal path by its producing script (verified in the S1 basename scan). Physically moving a
   result without editing its script would *desynchronize* the two: the next rerun would recreate
   the old location, leaving a stale copy at the new one. Editing ~30 scripts' output paths is a
   shared-code refactor with real regression risk, out of proportion to a hygiene sweep and
   better done (if at all) as an owner-approved, gate-committed change per the S0 refactor rule.
2. **DECISION files reference the current paths.** DECISION2/3/4/5 cite `outputs/…` and
   `control_t1/outputs/…` paths throughout. The handoff forbids editing those citations; a
   large physical move would make every one of them depend on this bridge file, increasing
   fragility rather than reducing it.
3. **One-hop findability is already achieved without moving anything.** `outputs/RESULTS_INDEX.md`
   maps every artifact → phase → producing script → DECISION entry, and `README.md` gives a
   per-phase map. The documentation goal of §S1 ("every result findable in one hop") is met by
   the index, not by relocation.

## Current (canonical) layout — unchanged

| Phase | Code | Results | DECISION |
|---|---|---|---|
| P0, P0X | `probes/{p0_datasets,p1_content_inventory,p2_content_knn,p2_amazon,d1_popularity_strata,d2_region_retrieval}/` | `outputs/` (shared root) | `outputs/DECISION2.md` |
| STEER-P1(-PRIME), SCALE-KT | `probes/{pilotA_steering,pilotA_prime,pilotB_scale}/` | `outputs/` (shared root) | `outputs/DECISION3.md` |
| STEER-T1 | `thesis_phase1/w1_baselines/` | `outputs/` (shared root) | `outputs/DECISION4.md` |
| CONTROL-T1 | `control_t1/{stage0_setup,stage1_baselines,stage2_components,stage2b_redesign}/` | `control_t1/outputs/` | `control_t1/outputs/DECISION5.md` |
| SCALE-KT2 | `scale_kt2/budget_audit/` | `scale_kt2/outputs/` | `scale_kt2/outputs/DECISION_SCALEKT2.md` |
| CONTROL-T2 | per-stage branches (`s2-amazon`, …) | `outputs/` + per-stage | `outputs/DECISION6.md` |

The early phases (P0..STEER-T1) share the top-level `outputs/` (they predate the per-phase-subdir
convention); the later phases (CONTROL-T1, SCALE-KT2) have their own `<phase>/outputs/`.

## Recommended follow-up (owner-approved, if desired)

If a fully uniform `<phase>/outputs/` layout is wanted for the thesis-writing checkout, do it as
a dedicated, gate-committed refactor: (a) move the early-phase artifacts into
`probes/outputs/`, `thesis_phase1/outputs/`; (b) update each producing script's output path in
the *same* commit; (c) append the old→new pairs to this file. Until then, this file records that
**old paths == current paths** for every artifact (identity mapping), so all DECISION-file
citations remain directly resolvable.
