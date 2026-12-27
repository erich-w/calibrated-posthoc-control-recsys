# Provenance — artifacts read from EACA_Onion

**Old-repo path:** `/home/arthur/erich/EACA_Onion` (found on this machine; owner has not yet
explicitly confirmed this is the correct path — flagged for confirmation).

**Not a git repository** — `EACA_Onion` has no `.git` directory, so there is no commit hash to
record. In its place, this file records a SHA-256 manifest of every file read/copied, taken
2026-07-13. If the old repo is later placed under git, prefer recording the commit hash instead.

## Reference numbers this project depends on (sanity-gate target, §2.7)

From `results/baseline_gauntlet.md` / `iceta_probe/probe_b_oracle.py` (`REFERENCE` dict):
SASRec (seed 1997, tuned): overall HR@5 = 34.37, repeat HR@5 = 56.56, novel HR@5 = 21.32.
Source prediction file: `log/m4a_onion_sasrec_predictions.pkl` (see hash below) — produced by
`src/train_neural_baselines.py --model sasrec` (grid search over hidden∈{64,128}×lr∈{1e-3,5e-4},
selected by val NDCG@10; NOT `seeded_baselines.py`'s seed-1997 rerun, which gives 34.12 due to
bf16/min-delta training-dynamics differences with the same nominal config).

## SHA-256 manifest

### Code (copied into `legacy_io/`, see per-file origin headers)

```
ce810e4e2d22b787d1db6a343cd4ebd1844914974ffffdbe9f9ec36cc5c0c919  src/bootstrap_significance.py
ce75ee6a1c509b6548ec0e6363763641296aae6ec8a6d38e3b07276a293a7e3e  src/baseline_gauntlet.py
f1debc52ebbf8b8e2fc1bf5f09c7e2986cdb0e055f11a8aa08ac2bda3ecfd070  src/gauntlet_seeded.py
8f8313d6868f550e448a73a1075d550df58427e728cf1ae7d43e5661b600b5e0  src/train_neural_baselines.py
3e1803c4f73230a0b320959c7193b86a73d0b219ca1a18966a605c52fcf8a11a  src/preprocess_m4a_onion.py
47bbb43dc9859877814b9d7abc6be81e3de8df9701d974fd18b765232651df10  src/statistical_test.py
72d7c2393f49a0ac4abd9ab557ce47ccb0e8b1bfd60de78fe86e3671135bc631  src/diffurec_report.py
d2ab2ba1c456c6351b57e93e3521bb403c6035cda9a2e43a09db66bbd2661ba6  src/data_loader.py
e8888cd61ef3084c6eb9ead9e5fd3470fa96eb87cd7a650881b517c7378a03ac  src/seeded_baselines.py
b917667cf39cbed1885e68d0df573059934bade32b5a8a3276ec026996fd91f1  src/model.py
19721eb455a31415153c350f395f864de6011229a22251f69b929d74d28bdd73  src/utils.py
6a11436f8709f7c52d0918767db979c318833a7bb0f9b29a92485ff87b1dc630  iceta_probe/probe_b_oracle.py
670007c7bafbf958f9817175c1196949c65118d8f31bbe4dd5d1fa06be2793b7  iceta_probe/features.py
```

### Data / artifacts read (NOT copied — read in place from the read-only old repo; small derived
caches produced from them may be written to `discovery-fusion/data/`)

```
a0b34aa6870b1fb81cd9e8839bbd09593f70abba1868effe4db92558d0dcf81c  datasets/data/M4AOnion/meta.pkl
2d513782b393424d82009d8f18075d834022b0c76fb7229bc388cbd8f3c6559c  datasets/data/M4AOnion/train.pkl
2a2e96daa1c2ac2bae47dfdf6abbd1ade5f749c2e4ad83f0562a649c33cebe33  datasets/data/M4AOnion/val.pkl
4eb23a00cb570a5a707cbbcd3539938c072329320be03741b5418e5b3a1916e1  datasets/data/M4AOnion/test.pkl
0f8a8fe95a21061de89f5e1872db3ee334fa2e34d0e68f6692507edc9081a941  datasets/data/M4AOnion_raw/userid_trackid_timestamp.tsv
27eefb8a651562715d58221b8581c9bcbc517afa95385cd9192970956c96d1f8  datasets/data/M4AOnion_raw/id_lyrics_sentiment_functionals.tsv
69534a2fc203478b94d7929bdf79f617596144fb343ebd1fc42970ed349380c0  iceta_probe/cache/va_by_itemid.npy
118b7e937ff2652fda5bb3f24316cd8a80cc73736483cdb1d2d6a4c8aa5fbade  log/m4a_onion_sasrec_predictions.pkl
c717bb3b0c2e9c0549f5234b251aefae6cf6c1e900a182897b29d9e5cbc5c2ac  log/m4a_onion_bert4rec_predictions.pkl
5a9cf71da761a042122612e5c21e15c35e5d67d7902745d088085f208f75c491  log/m4a_onion_popularity_predictions.pkl
b72a35f5cada07e569526a2258786a2447c664f0317c7e1519c8764e932854b1  log/m4a_onion_recency_predictions.pkl
```

(Additional per-seed SASRec/BERT4Rec/ID-DiffuRec prediction pkls in `log/` will be hashed and
listed here as they are read for Probe 3 / seeded tables.)

## Critical finding affecting Probe 1 / Probe 2 scope

There are **no acoustic audio content features** anywhere in EACA_Onion for Music4All-Onion.
Despite the `audio_only` naming convention used throughout the old repo's scripts, that arm is an
item-ID embedding DiffuRec (renamed **ID-DiffuRec** in later scripts specifically to flag this —
see `src/gauntlet_seeded.py` header comment). The only real content channel is a 2-D
recency-weighted, z-scored **lyric-sentiment** valence/arousal vector (`context_emotion`, derived
from `id_lyrics_sentiment_functionals.tsv`'s `V_mean`/`A_mean` columns — NOT acoustic/audio-derived
affect), plus per-item raw V/A cached at `iceta_probe/cache/va_by_itemid.npy`. Probe 1's content
inventory will need to report this explicitly; Probe 2's "content channels" for Music4All-Onion are
effectively limited to this 2-D signal (already established by prior work to add nothing on top of
behavioral features) — this is expected to bear on the Probe 2 pass/fail read.

## CONTROL-T1 addendum (2026-07-16): va_by_itemid.npy copied to data/

Per `CONTROL_T1_HANDOFF.md` §0, the V/A attribute needs a provenance-copied per-track
feature. `iceta_probe/cache/va_by_itemid.npy` (hash `69534a2f...` above, already read
in place for ICETA-era work) is now additionally COPIED (small derived cache, permitted
by this file's own data/artifacts rule) to
`discovery-fusion/data/m4a_onion_va_by_itemid.npy` (same hash, verified identical).
Shape `(56496, 2)` float32, 1-indexed with index 0 = pad (all-zero row, consistent with
this repo's `item1idx = zero_indexed_id + 1` convention used throughout `legacy_io` and
`probes/pilotA_steering`). Columns are raw (unnormalized) lyric-sentiment valence/arousal
functionals — NOT the recency-weighted `context_emotion` baked into train/val/test.pkl,
and NOT acoustic/audio-derived (see the critical finding above: no real audio content
exists for this dataset). Population stats (excluding pad row 0): V mean=5.162 std=1.788
range=[0, 8.752]; A mean=3.821 std=1.312 range=[0, 8.286].

## Isolation compliance

No `sys.path` additions into `EACA_Onion`; no writes to `EACA_Onion`; no git operations there
(it has no `.git` to operate on regardless). All reads used in this project were done via
absolute paths from `discovery-fusion`'s own code in `legacy_io/`.

## 2026-07-19 — BERT4Rec architecture copied for CONTROL-T2 S5

`legacy_io/bert4rec.py` reproduces the `BERT4Rec` class + `cloze_mask` + `_append_mask` from
`/home/arthur/erich/EACA_Onion/src/train_neural_baselines.py` (read in place 2026-07-19; EACA_Onion
is not a git repo, no commit hash). Only the ARCHITECTURE is reused; a `forward` was added so the
model is a drop-in for the control harness. The S5 backbone is trained FRESH on discovery-fusion's
own M4A splits (item_seq), NOT loaded from EACA (whose cached artifacts are top-100 predictions
only — no scores/checkpoint — and use a possibly-different item-id space). Tuned config recovered
from EACA's saved predictions-pkl `cfg`: hidden=128, lr=5e-4, mask_prob=0.3 (ref val NDCG@10 27.68).
No sys.path into EACA_Onion, no writes there.
