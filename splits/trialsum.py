"""What the trial run writes (WP22 decisions 2 and 6).

From the 200 trial draws (counts only):

    species_by_k.csv    one row per draw and k: species usable in validation,
                        test and train alone, and the shared fixed set with
                        and without held-out-genus species (for the plot that
                        sets the largest k)
    draws.csv           one row per draw: every standard's value, the
                        held-out genera, and each source's division
    genera.csv          how often each eligible genus was held out
    summary.json        quantiles of every value; proposed limits, each where
                        about 98% of draws meet it; how often draws pass each
                        standard and all of them, for largest k = 50 and 100
                        and the fixed set with and without held-out species

Proposals are for Mario to decide on, not settings: nothing here writes the
spec. Pass rates are computed with splits.standards.failed, the code the real
draw uses, on the exact values.
"""
from __future__ import annotations

import csv
import io
import json
import math
from collections import Counter
from fractions import Fraction

from splits import standards

MEET = Fraction(98, 100)          # each limit met by about 98% of draws
QS = [0, 1, 2, 5, 25, 50, 75, 95, 98, 99, 100]


def quantile(values, q):
    """Nearest-rank quantile (q in percent) of a list of numbers."""
    v = sorted(values)
    if not v:
        return None
    i = min(len(v) - 1, max(0, math.ceil(q / 100 * len(v)) - 1))
    return v[i]


def summary_of(values):
    return {f"p{q}": _num(quantile(values, q)) for q in QS}


def floor_meeting(values, share=MEET):
    """The largest m with at least `share` of values >= m."""
    v = sorted(values)
    return v[len(v) - math.ceil(share * len(v))]


def ceil_meeting(values, share=MEET):
    """The smallest m with at least `share` of values <= m."""
    v = sorted(values)
    return v[math.ceil(share * len(v)) - 1]


def round_up(x, step):
    """x rounded up to a multiple of step (exact, for Fraction or int x)."""
    step = Fraction(str(step))
    return math.ceil(Fraction(x) / step) * step


def _num(x):
    if isinstance(x, Fraction):
        return round(float(x), 4)
    return x


def max_dev(values):
    return max(abs(d) for d in values["share_dev"].values())


def propose(trial_out, rules, candidates=(50, 100), band_step="0.1",
            cap_step="0.5"):
    """Proposed limits for each candidate largest k and each fixed-set
    version, and how often draws pass each standard and all of them."""
    vals = [t["values"] for t in trial_out]
    band = round_up(ceil_meeting([max_dev(v) for v in vals]), band_step)
    cap = round_up(ceil_meeting([v["heldout_cap"] for v in vals]), cap_step)
    out = {}
    for k in candidates:
        for incl in (True, False):
            key = "fixed_set" if incl else "fixed_set_no_heldout"
            lim = {"largest_k": k,
                   "fixed_set_min": floor_meeting([v[key][k] for v in vals]),
                   "unseen_min": 10,
                   "share_band_points": float(band),
                   "heldout_cap_percent": float(cap),
                   "fixed_set_includes_heldout": incl}
            fails = [standards.failed(v, lim) for v in vals]
            n = len(vals)
            out[f"k{k}_{'with' if incl else 'without'}_heldout"] = {
                "limits": lim,
                "pass_rate": {s: round(sum(s not in f for f in fails) / n, 4)
                              for s in standards.STANDARDS},
                "pass_all": round(sum(not f for f in fails) / n, 4),
            }
    return out


def csv_text(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def tables(trial_out, inp, rules):
    """-> {file name: text} for the CSV outputs."""
    ks = rules["usable"]["ks"]
    parts = rules["partitions"]
    sbk = []
    for t in trial_out:
        v = t["values"]
        for k in ks:
            sbk.append([t["seed"], k, v["usable"]["validation"][k],
                        v["usable"]["test"][k], v["usable"]["train"][k],
                        v["fixed_set"][k], v["fixed_set_no_heldout"][k]])
    srcs = sorted(rules["sources"])
    head = (["seed", "genera", "unseen_test", "unseen_validation",
             "unseen_train"] + [f"share_{p}" for p in parts]
            + ["max_abs_share_dev", "heldout_cap"]
            + [f"fixed_set_k{k}" for k in ks]
            + [f"fixed_set_no_heldout_k{k}" for k in ks]
            + [f"{s}_{p}_{w}" for s in srcs for w in ("groups", "crops")
               for p in parts])
    rows = []
    for t in trial_out:
        v = t["values"]
        rows.append(
            [t["seed"], ";".join(t["genera"]), v["unseen"]["test"],
             v["unseen"]["validation"], v["unseen"]["train"]]
            + [_num(v["share"][p]) for p in parts]
            + [_num(max_dev(v)), _num(v["heldout_cap"])]
            + [v["fixed_set"][k] for k in ks]
            + [v["fixed_set_no_heldout"][k] for k in ks]
            + [t["sources"][s][w][p] for s in srcs for w in ("groups", "crops")
               for p in parts])
    freq = Counter(g for t in trial_out for g in t["genera"])
    gen = [[g, freq.get(g, 0)] for g in inp.eligible]
    return {
        "species_by_k.csv": csv_text(
            ["seed", "k", "validation", "test", "train", "fixed_set",
             "fixed_set_no_heldout"], sbk),
        "draws.csv": csv_text(head, rows),
        "genera.csv": csv_text(["genus", "times_held_out"], gen),
    }


def summary(trial_out, inp, rules):
    ks = rules["usable"]["ks"]
    parts = rules["partitions"]
    vals = [t["values"] for t in trial_out]
    s = {"n_draws": len(trial_out),
         "eligible_genera": list(inp.eligible),
         "species_by_k": {}, "values": {}}
    for key in ("fixed_set", "fixed_set_no_heldout"):
        s["species_by_k"][key] = {str(k): summary_of([v[key][k] for v in vals])
                                  for k in ks}
    for p in parts:
        s["species_by_k"][p] = {str(k): summary_of([v["usable"][p][k]
                                                    for v in vals]) for k in ks}
    for p in parts:
        s["values"][f"unseen_{p}"] = summary_of([v["unseen"][p] for v in vals])
        s["values"][f"share_{p}"] = summary_of([v["share"][p] for v in vals])
    s["values"]["max_abs_share_dev"] = summary_of([max_dev(v) for v in vals])
    s["values"]["heldout_cap"] = summary_of([v["heldout_cap"] for v in vals])
    for src in sorted(rules["sources"]):
        for p in parts:
            s["values"][f"{src}_{p}_groups"] = summary_of(
                [t["sources"][src]["groups"][p] for t in trial_out])
            s["values"][f"{src}_{p}_crops"] = summary_of(
                [t["sources"][src]["crops"][p] for t in trial_out])
    s["proposals"] = propose(trial_out, rules)
    return s


def dumps(obj):
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"
