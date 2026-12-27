# PREFLIGHT — CONTROL-T1 Stage 1 (naive-baseline characterization)

**Scaling analysis (static):** per-batch (<=1024, n_items+1=56496) logits tensor computed
once per batch, reused (via dense boost-vector addition, see common.py docstring for why
this replaces an explicit top-2000 U pool candidate-set reduction) across all 19
single-attribute x 11 s-grid B-lambda evaluations, all 18 composed-request x 11 s-grid
B-lambda evaluations, and all 37 B-filter evaluations. Never persisted beyond one batch.
Match vectors: 19 dense (n_items+1,) float32 tensors resident on GPU for the whole run
(~4.3MB total) -- catalog-level, not example-level, no growth with N.
Coverage masks: (37 requests x 11 s-points + 18 composed x (1 joint + <=3 per-attr) x 11 +
37 filter) boolean (n_items+1,) arrays -- a few hundred, ~7KB each, ~a few MB total.

**Pool / candidate-set size distribution** (the handoff's "log the union-size
distribution" requirement, realized as per-value pool sizes since candidate sets are
computed via dense masking rather than a materialized union -- see common.py docstring):
{
  "genre:pop": 4219,
  "genre:indie rock": 1783,
  "genre:electronic": 1352,
  "genre:alternative rock": 1138,
  "genre:singer-songwriter": 1772,
  "genre:hard rock": 976,
  "genre:soul": 1541,
  "genre:indie pop": 1240,
  "genre:punk": 626,
  "genre:synthpop": 548,
  "novelty_tier:HEAD": 565,
  "novelty_tier:TORSO": 5085,
  "novelty_tier:TAIL": 50845,
  "va:HVHA": 1499,
  "va:LVHA": 1499,
  "va:LVLA": 1499,
  "va:HVLA": 1499,
  "va:EXT_HIGH_V": 1499,
  "va:EXT_HIGH_A": 1499
}

**B-filter cascade relaxation** (composed requests where the full attribute intersection
was too small (<10 items) and the cascade had to drop an attribute):
{
  "c3:pop+HVHA+HEAD": {
    "surviving_attrs": [
      "genre:pop",
      "va:HVHA"
    ],
    "n_candidates": 176,
    "cascade_relaxed": true
  },
  "c3:soul+HVLA+TORSO": {
    "surviving_attrs": [
      "genre:soul",
      "va:HVLA"
    ],
    "n_candidates": 66,
    "cascade_relaxed": true
  },
  "c3:electronic+LVLA+HEAD": {
    "surviving_attrs": [
      "genre:electronic",
      "va:LVLA"
    ],
    "n_candidates": 33,
    "cascade_relaxed": true
  },
  "c3:singer-songwriter+EXT_HIGH_A+HEAD": {
    "surviving_attrs": [
      "genre:singer-songwriter",
      "va:EXT_HIGH_A"
    ],
    "n_candidates": 31,
    "cascade_relaxed": true
  }
}

**Measured this run:** peak RSS=0.83GiB, peak VRAM=1369MiB,
elapsed=61s. Both trivially within the 60%RAM/80%VRAM launch thresholds.

**Disk:** stage1_results.json + gate_c1_results.json, both small (<5MB); no large caches
written.

**Launch verdict:** OK (static analysis; provably bounded by construction).
