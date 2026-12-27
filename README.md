# A calibrated post-hoc control layer for sequential recommendation over frozen backbones

Code, decision logs, and result files for the master's thesis of the same title
(Erich Wang 王義茗, Department of Information Management, National Yunlin University of
Science and Technology). During development the project was called `discovery-fusion`, and the
decision logs and run logs keep that name.

The thesis asks where user control should sit in a sequential recommender: inside the model, or
in a layer over a backbone that is never retrained. It builds both, compares them at matched
operating points on Music4All-Onion, Amazon Beauty and Steam, and reports the failures along with
the passes.

## What the repository shows

| Question | Result |
|---|---|
| Control inside the model (guidance-style conditioning) | Gives a real dial, 2.8% to 88.9% satisfaction, but loses to an uncapped full-catalog re-ranker everywhere they overlap, on 3 of 3 seeds |
| Per-value calibrator, population-mean error | 2.04pp on Music4All-Onion, 4.00pp on Amazon, 6.62pp on Steam (fails the 5pp bar) |
| Global table it is compared with | 9.47pp on Music4All-Onion as pre-registered, 5.62pp with an equal 200-point grid; 11.58pp on Amazon; 21.33pp on Steam |
| Negative boosts for targets below the base rate (not pre-registered) | Overall error falls to 1.08pp on Steam, 3.45pp on Amazon, 1.41pp on Music4All-Onion |
| Same calibrator, per-user error | 21.4 to 23.0pp mean absolute error; exact quota allocation gives 0.00pp |
| Multi-attribute composer at equal achieved satisfaction | Ahead on Music4All-Onion when both arms are placed nearest the target, negligible on Amazon, behind on Steam. The cause of the difference is not identified |
| Loop non-convergence as an infeasibility detector | Withdrawn: 91.6% and 94.6% of flags are false alarms |
| Post-hoc diversity | Four designs on Music4All-Onion, four failures against the 5pp coverage bar |

## Layout

| Path | Contents |
|---|---|
| `probes/` | Preliminary probes, the steering pilot, and the Amazon loss corrections |
| `thesis_phase1/` | Independent SASRec backbone and the uncapped re-ranker comparison |
| `scale_kt2/` | 4x training-budget audit on Amazon |
| `control_t1/` | Calibrator, composer, first two diversity designs (Music4All-Onion) |
| `control_t2/` | Amazon replication, seed and BERT4Rec transfer, third diversity design |
| `control_t3/` | First addendum: Steam, ablations, replay check, fourth diversity design |
| `control_t4/` | Second addendum: serving cost, user-level intervals, hyperparameter sweeps |
| `control_t5_review/` | Post-review analyses. **Not pre-registered**; see its README |
| `legacy_io/` | Data loaders, metrics and significance tests shared by every stage |
| `outputs/` | Results and figures of the early stages, and `DECISION2` to `DECISION7` |
| `docs/` | Table-to-artifact map, data instructions, provenance |

Start with [`docs/THESIS_MAP.md`](docs/THESIS_MAP.md), which links every results table and figure
in the thesis to the file and script behind it.

## Reproducing

**Without data or a GPU.** The committed result files are enough to redraw the results figures
and recompute the user-level intervals:

```bash
pip install numpy scipy scikit-learn matplotlib
python control_t2/figures/make_thesis_figures.py
python control_t3/figures/make_steam_figures.py
python control_t4/figures/make_serving_cost_fig.py
python control_t4/stageB_userlevel/bootstrap_userlevel.py   # a few minutes
python control_t5_review/summarize_phase3.py                # thesis Table 14
python control_t5_review/two_sided_direction_rule.py        # thesis Section 4.3.6
```

**From raw data.** Follow [`docs/DATA.md`](docs/DATA.md) to obtain the datasets, then
[`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the run order.

Environments: `env/requirements-lock.txt` pins the main experiments (Python 3.10.20, PyTorch
2.7.1+cu118, RTX A6000); `env/requirements-review.txt` pins the post-review analyses (Python
3.12.10, PyTorch 2.11.0+cu128, RTX 5080).

## How the experiments were governed

Each gate's pass/fail criterion was written down before its numbers existed, near misses count as
misses, and decision logs are append-only. Version control began on 17 July 2026, after the second
composer and diversity attempts, so for earlier gates the order of criterion and result rests on
the dated logs alone. The same holds for the third program, as `docs/provenance/` explains. The logs
are kept here verbatim, so they still contain server paths and references to internal notes that are
not published.

This repository is a curated release, not the original working history. That history holds model
checkpoints and dataset files that cannot be hosted here. Its full commit list, with hashes, dates
and subjects, is in [`docs/provenance/`](docs/provenance/README.md).

## Not included

Datasets, per-item attribute labels derived from them, model checkpoints, prediction dumps, and
similarity caches. All can be regenerated with the scripts here once the data is in place.

The planning files (handoffs) named in the logs and in some code comments are working documents and
are not part of the release. The decision logs give each gate's criterion with its verdict.

## Citation

See [`CITATION.cff`](CITATION.cff).

## License

Code is under the MIT License. The datasets keep their own terms; see `docs/DATA.md`.
