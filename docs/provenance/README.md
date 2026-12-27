# Provenance

The experiments were developed in a private working repository named `discovery-fusion`. It could not be published as it
stands, because its history contains checkpoints, dataset files, and per-item labels. This folder
records what that history was.

`commit_log.tsv` lists all 50 trunk commits, oldest first: full hash, author date, and subject
line. Message bodies and trailers are not reproduced.

| Milestone | Commit in the working repository | Tag |
|---|---|---|
| Phase 1 complete | `b7d495b637e3a2de892b027075545846e6840d10` | `phase1-complete` |
| First program frozen | `ddfc9865d11574d3658d40be04e8bdef2c2e05b5` | `phase2-freeze` |
| Second program (first addendum) closed | `836ec902481278dba5f052a5897a2ccd263052cf` | `addendum1-freeze` |
| Third program (second addendum) closed | `d1288cdee73b81c7910021e8d703fb6455c3cb4d` | none; closeout commit |

These hashes identify commits in the working repository. They do not resolve in this one.

Version control began on 17 July 2026, partway through the first program. Gates decided before that
date have dated entries in the decision logs but no commit of their own.

In the third program, the criteria and results of each stage were committed back to back. The log
entries say the criteria were written before any code ran, but the commit history cannot confirm it.

"Owner" in the logs is the author. Three decisions recorded there are easy to miss: the composer
was built although Gate C1 had not licensed it, the Amazon composer's gain and iteration cap were
changed under the same approval as the calibrator's grid, and the external diversity signal (S6) was
tested after an entry that ruled out a fourth design "under any framing".

## Changes made for this release

- The conda environment name in usage lines and `env/environment.yml` is now `posthoc-control`.
- Hard-coded server paths in 12 scripts now resolve from the repository root, or from the
  `EACA_ONION_ROOT` environment variable for the Music4All-Onion splits.
- `legacy_io/preprocess_m4a_onion.py` was copied in from the preliminary project so that the
  splits can be rebuilt from here.
- The planning files that set out each stage (`*_HANDOFF.md`, `ADDENDUM2_WORKORDER.md`,
  `ADDENDUM2_SERVING_COST_PREREG.md`) are left out. The decision logs and some code comments still
  name them. The logs give each gate's criterion with its verdict.
- Thesis drafts, internal notes (`RESEARCH_DOSSIER.md`, `PAPER_NOTES.md`), per-item labels, and
  memory-monitor logs were left out. `outputs/RESULTS_INDEX.md` and the decision logs still mention
  some of them.
- No result file or decision log was edited. The exceptions are in
  `control_t5_review`: `item6_reproducibility_tables.json` had two mislabeled BERT4Rec settings
  corrected (batch size 1024, mask probability 0.30, as in the training script) and a placeholder
  block removed.
