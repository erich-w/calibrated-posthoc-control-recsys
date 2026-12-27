"""CONTROL-T2 S2 — Amazon Beauty attribute inventory (the pre-registration half-day).

Streams the 2.8 GB item-metadata JSONL, keeps ONLY the 207,649 items that survived
5-core (keyed by parent_asin == meta.pkl's item2id keys), and inventories the candidate
control attributes so the EXACT fields can be pre-registered by measured coverage BEFORE
any panel or evaluation is built (CONTROL_T2_PHASE2_HANDOFF.md §S2).

Candidate attributes (handoff §S2):
  - category    : `categories` hierarchy — choose the level by coverage x usable cardinality
  - price band  : `price` — quantile bins (continuous -> categorical)
  - brand tier  : `store` — head/mid/tail tiers by item count (categorical)
  - price-continuous / average_rating : the second continuous attribute, so the
    categorical+continuous composition case replicates Phase 1's genre x V/A structure.

Resource safety (§0): pure-CPU streaming, one json.loads per line; only small per-item
fields are retained for the 207,649 catalog items (~tens of MB RAM). No GPU. Idempotent:
overwrites its single JSON summary. Run from repo root:
    python control_t2/s2_amazon/attribute_inventory.py
"""
import os
import sys
import json
import pickle
from collections import Counter

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META_PKL = os.path.join(REPO, "data/amazon2023_processed/beauty_personal_care/meta.pkl")
JSONL = os.path.join(REPO, "data/amazon2023_raw/meta_jsonl/meta_Beauty_and_Personal_Care.jsonl")
OUT = os.path.join(REPO, "control_t2/outputs/s2_attribute_inventory.json")


def parse_price(v):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v and v > 0 else None  # NaN-safe, positive
    if isinstance(v, str):
        s = v.strip().replace("$", "").replace(",", "")
        if not s:
            return None
        # some prices are ranges "10.0 - 20.0"; take the low end
        s = s.split("-")[0].strip()
        try:
            f = float(s)
            return f if f > 0 else None
        except ValueError:
            return None
    return None


def quantile_edges(sorted_vals, k):
    n = len(sorted_vals)
    return [sorted_vals[min(n - 1, int(round(i * n / k)))] for i in range(1, k)]


def main():
    meta = pickle.load(open(META_PKL, "rb"))
    catalog = set(meta["item2id"].keys())
    n_catalog = len(catalog)
    print(f"catalog items (5-core survivors): {n_catalog}")

    # accumulators over catalog items only
    seen = set()
    cat_depth_present = Counter()            # depth -> #items having a category value at that depth
    cat_level_counter = {d: Counter() for d in range(0, 6)}  # depth -> value -> count
    main_cat = Counter()
    store_counter = Counter()
    n_store_present = 0
    prices = []
    ratings = []
    n_price_present = 0
    n_rating_present = 0

    with open(JSONL, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % 200000 == 0:
                print(f"  ...{i} lines streamed, {len(seen)}/{n_catalog} catalog items matched")
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            pa = r.get("parent_asin")
            if pa not in catalog or pa in seen:
                continue
            seen.add(pa)

            cats = r.get("categories") or []
            if isinstance(cats, list):
                for d, val in enumerate(cats):
                    if val is not None and str(val).strip():
                        cat_depth_present[d] += 1
                        cat_level_counter[d][str(val).strip()] += 1
            mc = r.get("main_category")
            if mc:
                main_cat[str(mc).strip()] += 1
            store = r.get("store")
            if store and str(store).strip():
                store_counter[str(store).strip()] += 1
                n_store_present += 1
            p = parse_price(r.get("price"))
            if p is not None:
                prices.append(p)
                n_price_present += 1
            ar = r.get("average_rating")
            if isinstance(ar, (int, float)) and ar == ar and ar > 0:
                ratings.append(float(ar))
                n_rating_present += 1

    n_matched = len(seen)
    print(f"catalog items matched in JSONL: {n_matched}/{n_catalog} "
          f"({100.0*n_matched/n_catalog:.2f}%)")

    def top_share(counter, k=10):
        tot = sum(counter.values())
        top = counter.most_common(k)
        return [{"value": v, "count": c, "share_of_present_pct": round(100.0 * c / tot, 3)}
                for v, c in top], tot

    # category-level summary
    cat_levels = {}
    for d in range(0, 5):
        present = cat_depth_present.get(d, 0)
        counter = cat_level_counter[d]
        top, _ = top_share(counter, 10)
        cat_levels[f"L{d}"] = {
            "coverage_pct": round(100.0 * present / n_matched, 3),
            "n_unique": len(counter),
            "top10": top,
        }

    prices.sort()
    ratings.sort()
    price_summary = {
        "coverage_pct": round(100.0 * n_price_present / n_matched, 3),
        "n_present": n_price_present,
        "min": prices[0] if prices else None,
        "max": prices[-1] if prices else None,
        "median": prices[len(prices) // 2] if prices else None,
        "quartile_edges": quantile_edges(prices, 4) if prices else None,
        "quintile_edges": quantile_edges(prices, 5) if prices else None,
    }
    rating_summary = {
        "coverage_pct": round(100.0 * n_rating_present / n_matched, 3),
        "n_present": n_rating_present,
        "min": ratings[0] if ratings else None,
        "max": ratings[-1] if ratings else None,
        "median": ratings[len(ratings) // 2] if ratings else None,
        "quartile_edges": quantile_edges(ratings, 4) if ratings else None,
    }
    top_stores, store_total = top_share(store_counter, 20)
    # brand tiers by item count: head = brands with >=100 items, mid 10-99, tail <10
    tier = Counter()
    for _, c in store_counter.items():
        tier["head(>=100 items)"] += 1 if c >= 100 else 0
        tier["mid(10-99)"] += 1 if 10 <= c < 100 else 0
        tier["tail(<10)"] += 1 if c < 10 else 0
    store_summary = {
        "coverage_pct": round(100.0 * n_store_present / n_matched, 3),
        "n_unique_stores": len(store_counter),
        "top20": top_stores,
        "brand_tier_counts": dict(tier),
        "items_in_head_brands_pct": round(
            100.0 * sum(c for c in store_counter.values() if c >= 100) / store_total, 3)
        if store_total else None,
    }

    out = {
        "dataset": "amazon2023_beauty_personal_care",
        "n_catalog_items": n_catalog,
        "n_matched_in_jsonl": n_matched,
        "match_pct": round(100.0 * n_matched / n_catalog, 3),
        "category_hierarchy": cat_levels,
        "main_category": {"n_unique": len(main_cat),
                          "top10": top_share(main_cat, 10)[0]},
        "price": price_summary,
        "average_rating": rating_summary,
        "store_brand": store_summary,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {OUT}")
    print(json.dumps({k: out[k] for k in
                      ["match_pct", "category_hierarchy", "price", "average_rating", "store_brand"]},
                     indent=2)[:4000])


if __name__ == "__main__":
    main()
