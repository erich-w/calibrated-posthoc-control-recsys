"""Post-review check (not pre-registered): do the sub-base-rate targets that a positive boost cannot
reach become reachable with negative boosts?

The avoidance gates tested targets of 5, 10 and 20% only. The December evaluation also ran the
two-sided maps on the 20, 40, 60 and 80% targets, and this script reads those stored results. On
Steam and Amazon the two-sided grid stops at +0.3 lambda_full, so it cannot reach high targets for
rare values. A layer that holds both maps would use the two-sided map only when the target is below
the value's unsteered share, and the positive map otherwise. That rule is scored here.

No model or data is needed.   python control_t5_review/two_sided_direction_rule.py
"""
import json
import os

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
OUT = os.path.join(SRC, "two_sided_direction_rule.json")
TARGETS = ["0.2", "0.4", "0.6", "0.8"]


def main():
    out = {}
    for name in ("m4a", "amazon", "steam"):
        d = json.load(open(os.path.join(SRC, f"phase2_{name}.json")))
        pos, two = d["pos_per_val"]["calibrator_pos"], d["pos_per_val"]["calibrator_bidir"]
        err = {"positive": [], "two_sided": [], "direction_rule": []}
        switched, per_val = 0, {}
        for v in pos:
            base = d["unsteered_by_val"][v]["base_rate_pct"]
            row = []
            for t in TARGETS:
                tau = float(t) * 100
                a, b = pos[v][t]["pop_achieved_pct"], two[v][t]["pop_achieved_pct"]
                c = b if tau < base else a
                switched += tau < base
                for k, x in zip(err, (a, b, c)):
                    err[k].append(abs(x - tau))
                row.append(round(c, 2))
            per_val[v] = {"base_rate_pct": base, "direction_rule_achieved_pct": row}
        out[name] = {"error_pp": {k: sum(x) / len(x) for k, x in err.items()},
                     "cells_below_base_rate": int(switched), "cells": len(err["positive"]), "per_value": per_val}
        print(name, {k: round(x, 3) for k, x in out[name]["error_pp"].items()}, switched, "of", len(err["positive"]))
    json.dump(out, open(OUT, "w"), indent=2)


if __name__ == "__main__":
    main()
