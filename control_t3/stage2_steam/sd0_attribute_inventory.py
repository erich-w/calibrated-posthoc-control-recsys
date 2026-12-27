"""CONTROL-T3 Stage 2 SD0 (part 2) — Steam attribute inventory BEFORE any evaluation (§3.2 discipline).

Aligns steam_games.json.gz metadata to the SD0 item2id map and builds per-item lookups for the
three attribute TYPES with attribute-type parity to Amazon:
  - genres (multi-label categorical): pre-declared floor = each panel genre needs >=300 items.
  - price (continuous): log-price on the price-present subset only, nothing imputed; free-to-play
    (price == 0 / 'Free To Play') is its OWN declared band, EXCLUDED from log-price (log 0 undefined),
    exclusion fraction reported.
  - popularity tier (ordinal): head/mid/tail by review-count terciles over items (from the 5-core
    interactions), edges recorded.

SD0 stop-on-fail (attribute half): <60% of items carry at least one usable METADATA attribute
(genres or price) -> FAIL. Popularity tier is available for every item by construction (reported).

Writes control_t3/outputs/sd_attribute_lookups.npz (+ _meta.json) and extends the SD0 results JSON.
Run:  python control_t3/stage2_steam/sd0_attribute_inventory.py
"""
import os
import re
import ast
import gzip
import json
import pickle

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data", "steam_processed")
GAMES = os.path.join(REPO, "data", "steam_raw", "steam_games.json.gz")
OUT = os.path.join(REPO, "control_t3", "outputs")
LOOKUPS_NPZ = os.path.join(OUT, "sd_attribute_lookups.npz")
LOOKUPS_META = os.path.join(OUT, "sd_attribute_lookups_meta.json")
SD0_JSON = os.path.join(OUT, "sd0_preprocess_results.json")

GENRE_FLOOR = 300
FREE_STRINGS = {"Free To Play", "Free to Play", "Free", "Play for Free!", "Free Mod", "Install Now"}


def parse_games():
    out = {}
    with gzip.open(GAMES, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = ast.literal_eval(line)
            except Exception:
                continue
            gid = d.get("id")
            if gid is None:
                continue
            out[str(gid)] = {"genres": d.get("genres", []), "price": d.get("price", None)}
    return out


def parse_price(p):
    """Return (log_price or None, is_free). None = price absent/unusable."""
    if p is None:
        return None, False
    if isinstance(p, str):
        if p.strip() in FREE_STRINGS:
            return None, True
        m = re.search(r"(\d+\.?\d*)", p)
        if not m:
            return None, False
        v = float(m.group(1))
    else:
        v = float(p)
    if v <= 0:
        return None, True    # price 0 = free band, excluded from log-price
    return float(np.log1p(v)), False


def main():
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    item2id = meta["item2id"]; n_items = meta["n_items"]
    games = parse_games()

    genre_id_lists = [[] for _ in range(n_items + 1)]
    log_price = np.full(n_items + 1, np.nan, dtype=np.float64)
    is_free = np.zeros(n_items + 1, dtype=bool)
    has_genre = np.zeros(n_items + 1, dtype=bool)
    genre_counts = {}
    for appid, iid in item2id.items():
        g = games.get(appid)
        if g is None:
            continue
        for gn in (g["genres"] or []):
            genre_id_lists[iid].append(gn)
            genre_counts[gn] = genre_counts.get(gn, 0) + 1
        if g["genres"]:
            has_genre[iid] = True
        lp, free = parse_price(g["price"])
        if lp is not None:
            log_price[iid] = lp
        is_free[iid] = free

    # popularity tier from 5-core interaction counts (review counts per item)
    freq = np.zeros(n_items + 1, dtype=np.int64)
    for split in ("train", "val", "test"):
        d = pickle.load(open(os.path.join(DATA, f"{split}.pkl"), "rb"))
        # use test full sequences once (item_seq + target) to avoid train augmentation double counts
        if split == "test":
            for ex in d:
                s = ex["item_seq"]; np.add.at(freq, s[s > 0], 1)
                freq[int(ex["target"][0])] += 1
    pos = freq[1:]
    order = np.argsort(-pos)  # by popularity
    # terciles over items (by count)
    q1, q2 = np.percentile(pos[pos > 0], [100 / 3, 200 / 3])
    pop_tier = np.zeros(n_items + 1, dtype=np.int64)  # 0 pad; 1 TAIL,2 MID,3 HEAD
    for iid in range(1, n_items + 1):
        c = freq[iid]
        pop_tier[iid] = 3 if c > q2 else (2 if c > q1 else 1)

    # coverage
    price_present = np.isfinite(log_price)
    n_price = int(price_present[1:].sum()); n_free = int(is_free[1:].sum())
    n_genre = int(has_genre[1:].sum())
    n_any_meta = int((has_genre | price_present | is_free)[1:].sum())
    meta_cov = n_any_meta / n_items

    # panel genres with >=300 items
    panel_genres = sorted([g for g, c in genre_counts.items() if c >= GENRE_FLOOR],
                          key=lambda g: -genre_counts[g])

    # price percentile targets on present subset
    present_vals = np.sort(log_price[price_present])
    price_pctls = {p: float(np.percentile(present_vals, int(p[1:]))) for p in ["P10", "P50", "P90"]}

    # pre-declared SD2a panel (>=8 values across all 3 types, >=1 continuous)
    panel = {
        "genres": panel_genres[:8],                       # categorical (top-8 by item count, >=300)
        "price_points": ["P10", "P50", "P90"],            # continuous log-price
        "pop_tiers": ["HEAD", "MID", "TAIL"],             # ordinal
    }

    # save lookups (genre stored as pipe-joined string list per item for compactness)
    genre_join = np.array(["|".join(g) for g in genre_id_lists], dtype=object)
    np.savez(LOOKUPS_NPZ, log_price=log_price, is_free=is_free, pop_tier=pop_tier,
             freq=freq, genre_join=genre_join.astype(str))
    lmeta = {
        "n_items": n_items, "panel": panel,
        "genre_counts_ge_floor": {g: genre_counts[g] for g in panel_genres},
        "genre_floor": GENRE_FLOOR,
        "price_pctl_logprice_targets": price_pctls,
        "price_present_pct": round(100 * n_price / n_items, 3),
        "free_to_play_pct": round(100 * n_free / n_items, 3),
        "pop_tier_tercile_edges_logcount": {"q1_count": float(q1), "q2_count": float(q2)},
        "pop_tier_ids": {"TAIL": 1, "MID": 2, "HEAD": 3},
    }
    json.dump(lmeta, open(LOOKUPS_META, "w"), indent=2)

    inv = {
        "genres_coverage_pct": round(100 * n_genre / n_items, 3),
        "price_present_pct": round(100 * n_price / n_items, 3),
        "free_to_play_pct": round(100 * n_free / n_items, 3),
        "any_metadata_attr_coverage_pct": round(100 * meta_cov, 3),
        "n_panel_genres_ge_300": len(panel_genres), "panel_genres_top8": panel_genres[:8],
        "price_pctl_logprice_targets": price_pctls,
        "pop_tier_available_pct": 100.0,
        "sd0_attr_pass_ge_60pct": meta_cov >= 0.60,
    }
    # extend SD0 results
    sd0 = json.load(open(SD0_JSON))
    sd0["attribute_inventory"] = inv
    sd0["sd0_overall_pass"] = bool(sd0.get("sd0_pass_test_users_ge_5000") and inv["sd0_attr_pass_ge_60pct"])
    json.dump(sd0, open(SD0_JSON, "w"), indent=2)
    print(json.dumps(inv, indent=2))
    print(f"\nSD0 attribute half PASS (>=60% metadata coverage): {inv['sd0_attr_pass_ge_60pct']} "
          f"({inv['any_metadata_attr_coverage_pct']}%)")
    print(f"SD0 OVERALL PASS: {sd0['sd0_overall_pass']}")


if __name__ == "__main__":
    main()
