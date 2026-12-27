"""CONTROL-T2 S2 — build per-item attribute lookups for the Amazon control layer.

Analogue of control_t1/outputs/attribute_lookups.npz, but for the item-kNN backbone
on Amazon Beauty. Produces, indexed by INTERNAL item id (0=pad, 1..n_items as in
meta.pkl's item2id VALUES), the three pre-registered attributes (DECISION6, S2 attribute
pre-registration entry):

  category_l1_id   int32   (n_items+1,)  index into the pre-declared category panel value
                                          list (>=500-item real L1 values); -1 if none/junk
  brand_tier       int8    (n_items+1,)  0=head(>=100 items) 1=mid(10-99) 2=tail(<10) -1=none
  log_price        float32 (n_items+1,)  natural-log price; NaN if price absent (58.2% present)

Streams the 2.8 GB metadata JSONL once (same low-RAM pattern as attribute_inventory.py).
Writes control_t2/outputs/s2_attribute_lookups.npz + a small meta JSON with the exact
category panel value list and brand-tier / price-band edges, so the panel is fully
reproducible. Run from repo root:
    python control_t2/s2_amazon/build_attribute_lookups.py
"""
import os
import json
import pickle
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "data/amazon2023_processed/beauty_personal_care")
JSONL = os.path.join(REPO, "data/amazon2023_raw/meta_jsonl/meta_Beauty_and_Personal_Care.jsonl")
OUT_NPZ = os.path.join(REPO, "control_t2/outputs/s2_attribute_lookups.npz")
OUT_META = os.path.join(REPO, "control_t2/outputs/s2_attribute_lookups_meta.json")

CATEGORY_MIN_ITEMS = 500   # pre-declared floor: real L1 product categories only (excludes promo junk)
BRAND_HEAD_MIN = 100       # >=100 items -> head brand
BRAND_MID_MIN = 10         # 10..99 -> mid; <10 -> tail


def parse_price(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v and v > 0 else None
    if isinstance(v, str):
        s = v.strip().replace("$", "").replace(",", "").split("-")[0].strip()
        try:
            f = float(s)
            return f if f > 0 else None
        except ValueError:
            return None
    return None


def main():
    meta = pickle.load(open(os.path.join(DATA, "meta.pkl"), "rb"))
    item2id = meta["item2id"]                       # parent_asin -> internal id (1..n_items)
    n_items = int(meta["n_items"])
    N = n_items + 1                                  # +pad(0)

    # Pass 1 already done by attribute_inventory / s2_category_L1_full.json: get the
    # pre-declared category panel value list (>=CATEGORY_MIN_ITEMS, real categories).
    L1 = json.load(open(os.path.join(REPO, "control_t2/outputs/s2_category_L1_full.json")))["L1_full"]
    panel_categories = [e["value"] for e in L1 if e["count"] >= CATEGORY_MIN_ITEMS]
    cat2panel = {c: i for i, c in enumerate(panel_categories)}
    print(f"category panel ({len(panel_categories)} values, >= {CATEGORY_MIN_ITEMS} items):")
    for i, c in enumerate(panel_categories):
        print(f"  [{i}] {c}")

    category_l1_id = np.full(N, -1, dtype=np.int32)
    log_price = np.full(N, np.nan, dtype=np.float32)
    store_of = {}                                   # internal id -> store string (for tiering)
    store_item_count = {}                           # store -> item count (over catalog)

    seen = set()
    with open(JSONL, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 200000 == 0:
                print(f"  ...{i} lines, {len(seen)}/{n_items} matched")
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            pa = r.get("parent_asin")
            iid = item2id.get(pa)
            if iid is None or pa in seen:
                continue
            seen.add(pa)
            iid = int(iid)
            cats = r.get("categories") or []
            if isinstance(cats, list) and len(cats) > 1:
                v = str(cats[1]).strip()
                if v in cat2panel:
                    category_l1_id[iid] = cat2panel[v]
            p = parse_price(r.get("price"))
            if p is not None:
                log_price[iid] = np.log(p)
            store = r.get("store")
            if store and str(store).strip():
                s = str(store).strip()
                store_of[iid] = s
                store_item_count[s] = store_item_count.get(s, 0) + 1

    # brand tier from store item counts
    brand_tier = np.full(N, -1, dtype=np.int8)
    for iid, s in store_of.items():
        c = store_item_count[s]
        brand_tier[iid] = 0 if c >= BRAND_HEAD_MIN else (1 if c >= BRAND_MID_MIN else 2)

    # price-band quartile edges over the price-present items (for the categorical band attribute)
    present = np.isfinite(log_price)
    lp = np.sort(log_price[present])
    q = [lp[int(round(k * len(lp) / 4))] for k in (1, 2, 3)]
    price_band_logedges = [float(x) for x in q]

    np.savez(OUT_NPZ,
             category_l1_id=category_l1_id,
             brand_tier=brand_tier,
             log_price=log_price)
    meta_out = {
        "n_items": n_items,
        "n_matched": len(seen),
        "category_panel_values": panel_categories,
        "category_min_items": CATEGORY_MIN_ITEMS,
        "category_coverage_pct": round(100.0 * int((category_l1_id > 0).sum() + (category_l1_id == 0).sum())
                                       / n_items, 3),
        "brand_tier_scheme": {"head_min_items": BRAND_HEAD_MIN, "mid_min_items": BRAND_MID_MIN},
        "brand_tier_coverage_pct": round(100.0 * int((brand_tier >= 0).sum()) / n_items, 3),
        "brand_tier_counts": {int(t): int((brand_tier == t).sum()) for t in (0, 1, 2)},
        "price_coverage_pct": round(100.0 * int(present.sum()) / n_items, 3),
        "price_band_logedges": price_band_logedges,
        "price_band_edges_dollars": [round(float(np.exp(x)), 2) for x in price_band_logedges],
        "logprice_present_min": float(lp[0]), "logprice_present_max": float(lp[-1]),
        "logprice_present_median": float(lp[len(lp) // 2]),
    }
    json.dump(meta_out, open(OUT_META, "w"), indent=2)
    print("\nwrote", OUT_NPZ)
    print(json.dumps(meta_out, indent=2))


if __name__ == "__main__":
    main()
