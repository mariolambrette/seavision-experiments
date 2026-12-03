#!/usr/bin/env python3
"""Checks of the trial run (splits/trialsum.py, experiments/v3_split/trial.py;
WP22 part 2c-ii), on made-up data.

  1  helpers      quantiles; the value met by at least 98% of draws (from
                  below and from above); rounding limits up
  2  proposals    on 200 synthetic trial draws: each proposed limit is met by
                  at least 98% of draws and is the tightest such value; pass
                  rates recomputed by hand equal those reported; the fixed set
                  with and without held-out species proposed separately
  3  tables       one species_by_k row per draw and k, equal to a fresh
                  draw_once; draws.csv and genera.csv complete; each source's
                  division adds up
  4  end to end   the record-list fixture -> run_trial: files written with
                  their hashes, the same run twice gives identical tables, an
                  existing trial is never written into, the report prints
  5  fine k grid  the same draws counted at trialsum.KGRID: the rules left
                  untouched, every draw identical, the shared ks equal to the
                  ordinary trial's, counts never rising with k, proposals at
                  50, 75 and 100; end to end into trial_kgrid/, beside the
                  ordinary trial and never over it

    python tests/test_split_trial.py
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_split"))
from splits import draw as D  # noqa: E402
from splits import records as R  # noqa: E402
from splits import trialsum as T  # noqa: E402
from splits.spec import load_spec  # noqa: E402
import test_splits_v3 as core  # noqa: E402
import test_split_records as recs  # noqa: E402
import trial as entry  # noqa: E402

SPEC = load_spec(os.path.join(ROOT, "experiments", "v3_split", "spec.yaml"))
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def quiet(*a, **k):
    pass


# --------------------------------------------------------------- helpers
def test_helpers():
    print("1. helpers")
    v = list(range(1, 201))
    check("value met from below by 98% of 1..200 is 5 (196 draws >= 5)",
          T.floor_meeting(v) == 5 and sum(x >= 5 for x in v) == 196
          and sum(x >= 6 for x in v) == 195)
    check("value met from above by 98% of 1..200 is 196",
          T.ceil_meeting(v) == 196 and sum(x <= 196 for x in v) == 196)
    check("with ties: 10 draws at 1 and 190 at 3 -> 1 (only 95% reach 3)",
          T.floor_meeting([1] * 10 + [3] * 190) == 1)
    check("rounding up to the step, exactly",
          T.round_up(Fraction(231, 100), "0.1") == Fraction(24, 10)
          and T.round_up(Fraction(926, 100), "0.5") == Fraction(95, 10)
          and T.round_up(Fraction(5, 2), "0.5") == Fraction(5, 2))
    check("nearest-rank quantiles", T.quantile(v, 50) == 100
          and T.quantile(v, 2) == 4 and T.quantile(v, 100) == 200
          and T.quantile(v, 0) == 1)


# ------------------------------------------------------------ proposals
def synthetic_trial(n=200):
    rules = copy.deepcopy(SPEC["rules"])
    rules["trial"]["n_draws"] = n
    inp = core.synthetic_input()
    return D.trial(inp, rules), rules, inp


def by_hand(vals, lim):
    """Every standard checked directly, not through standards.failed."""
    key = "fixed_set" if lim["fixed_set_includes_heldout"] else "fixed_set_no_heldout"
    band = Fraction(str(lim["share_band_points"]))
    cap = Fraction(str(lim["heldout_cap_percent"]))
    ok = {"fixed_set": [v[key][lim["largest_k"]] >= lim["fixed_set_min"] for v in vals],
          "unseen": [v["unseen"]["test"] >= lim["unseen_min"] for v in vals],
          "shares": [all(abs(d) <= band for d in v["share_dev"].values()) for v in vals],
          "heldout_cap": [v["heldout_cap"] <= cap for v in vals]}
    rate = {k: round(sum(x) / len(vals), 4) for k, x in ok.items()}
    allp = round(sum(all(x[i] for x in ok.values()) for i in range(len(vals)))
                 / len(vals), 4)
    return rate, allp


def test_proposals():
    print("2. proposals")
    tr, rules, _ = synthetic_trial()
    vals = [t["values"] for t in tr]
    props = T.propose(tr, rules, candidates=(20, 50))
    check("four proposals: k 20 and 50, with and without held-out species",
          sorted(props) == ["k20_with_heldout", "k20_without_heldout",
                            "k50_with_heldout", "k50_without_heldout"])
    ok_min = ok_tight = ok_rates = True
    for name, p in props.items():
        lim = p["limits"]
        key = "fixed_set" if lim["fixed_set_includes_heldout"] else "fixed_set_no_heldout"
        xs = [v[key][lim["largest_k"]] for v in vals]
        m = lim["fixed_set_min"]
        ok_min &= sum(x >= m for x in xs) >= 196
        above = [x for x in sorted(set(xs)) if x > m]
        ok_tight &= not above or sum(x >= above[0] for x in xs) < 196
        rate, allp = by_hand(vals, lim)
        ok_rates &= rate == p["pass_rate"] and allp == p["pass_all"]
    check("each fixed_set_min met by at least 98% of draws", ok_min)
    check("each fixed_set_min the tightest such value", ok_tight)
    check("pass rates and pass-all equal a by-hand recount", ok_rates)
    lim = props["k20_with_heldout"]["limits"]
    devs = [max(abs(d) for d in v["share_dev"].values()) for v in vals]
    band = Fraction(str(lim["share_band_points"]))
    check("share band met by at least 98%, and 0.1 tighter is not",
          sum(d <= band for d in devs) >= 196
          and sum(d <= band - Fraction(1, 10) for d in devs) < 196)
    caps = [v["heldout_cap"] for v in vals]
    cap = Fraction(str(lim["heldout_cap_percent"]))
    check("held-out cap met by at least 98%, and 0.5 tighter is not",
          sum(c <= cap for c in caps) >= 196
          and sum(c <= cap - Fraction(1, 2) for c in caps) < 196)
    un = [v["unseen"]["test"] for v in vals]
    m = lim["unseen_min"]
    above = [x for x in sorted(set(un)) if x > m]
    check(f"unseen_min ({m}) met by at least 98% of draws, and the tightest such",
          sum(x >= m for x in un) >= 196
          and (not above or sum(x >= above[0] for x in un) < 196))
    check("unseen_min the same in every proposal (it does not depend on k)",
          len({p["limits"]["unseen_min"] for p in props.values()}) == 1)
    check("control: unseen_min is not the old fixed 10 here",
          m != 10 and sum(x >= 10 for x in un) < 196)
    lim2 = dict(lim)
    check("matching_proposal finds the proposal equal to given limits",
          T.matching_proposal(props, lim2) == "k20_with_heldout"
          and T.matching_proposal(props, dict(reversed(list(lim2.items()))))
          == "k20_with_heldout")
    check("control: one limit changed matches no proposal",
          T.matching_proposal(props, dict(lim2, heldout_cap_percent=
                                          lim2["heldout_cap_percent"] + 0.5)) is None
          and T.matching_proposal(props, dict(lim2, unseen_min=m + 1)) is None)
    w, wo = props["k20_with_heldout"]["limits"], props["k20_without_heldout"]["limits"]
    check("the version without held-out species never asks for more species",
          wo["fixed_set_min"] <= w["fixed_set_min"])
    bad = copy.deepcopy(lim)
    bad["fixed_set_min"] += 10 ** 6
    rate, allp = by_hand(vals, bad)
    check("control: an impossible fixed_set_min passes no draw",
          rate["fixed_set"] == 0 and allp == 0)


# --------------------------------------------------------------- tables
def read_csv(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_tables():
    print("3. tables")
    tr, rules, inp = synthetic_trial(n=30)
    files = T.tables(tr, inp, rules)
    ks = rules["usable"]["ks"]
    sbk = read_csv(files["species_by_k.csv"])
    check("species_by_k: one row per draw and k", len(sbk) == 30 * len(ks))
    d = D.draw_once(inp, rules, "trial-7")
    rows7 = {int(r["k"]): r for r in sbk if r["seed"] == "trial-7"}
    ok = all(int(rows7[k]["validation"]) == d["values"]["usable"]["validation"][k]
             and int(rows7[k]["test"]) == d["values"]["usable"]["test"][k]
             and int(rows7[k]["fixed_set"]) == d["values"]["fixed_set"][k]
             and int(rows7[k]["fixed_set_no_heldout"]) == d["values"]["fixed_set_no_heldout"][k]
             for k in ks)
    check("trial-7's rows equal a fresh draw_once('trial-7')", ok)
    dr = read_csv(files["draws.csv"])
    check("draws.csv: one row per draw, genera listed",
          len(dr) == 30 and all(len(r["genera"].split(";")) == 5 for r in dr))
    gen = read_csv(files["genera.csv"])
    check("genera.csv: every eligible genus, picks summing to 5 x 30",
          [g["genus"] for g in gen] == list(inp.eligible)
          and sum(int(g["times_held_out"]) for g in gen) == 150)
    def usable_by_sets(counts, k, q_min):
        """Reachable subset sums as a plain set (not the bitset under test)."""
        sums = {0}
        for c in counts:
            sums |= {x + c for x in sums}
        total = sum(counts)
        return any(k <= x <= total - q_min for x in sums)
    hand = {}
    for sp, deps in inp.species_groups.items():
        g = inp.genus_of[sp]
        h = hand.setdefault(g, [0, 0, 0, set()])
        h[0] += 1
        h[1] += usable_by_sets(list(deps.values()), 20, 10)
        h[2] += sum(deps.values())
        h[3].update(deps)
    ok = all([int(g["species"]), int(g["species_usable_k20"]), int(g["crops"]),
              int(g["deployments"])] == hand[g["genus"]][:3]
             + [len(hand[g["genus"]][3])] for g in gen)
    check("genera.csv sizes equal a by-hand count (plain subset sums)", ok)
    check("every eligible genus has at least 2 species usable at k 20",
          all(int(g["species_usable_k20"]) >= 2 for g in gen))
    sizes = [int(g["species_usable_k20"]) for g in gen]
    check("control: genus sizes differ (the columns are not constant)",
          len(set(sizes)) > 1 and len({g["crops"] for g in gen}) > 1)
    tot = {s: sum(n for (src, g), n in inp.group_crops.items() if src == s)
           for s in rules["sources"]}
    adds = all(sum(int(r[f"{s}_{p}_groups"]) for p in rules["partitions"])
               == sum(len(gs) for gs in inp.strata[s].values())
               for r in dr for s in rules["sources"])
    check("each source's groups add up to all its groups", adds)
    check("FishWIO never has training groups",
          all(r["fishwio_train_groups"] == "0" for r in dr))
    check("crops columns present (zero: the synthetic input has no counts)",
          all(r["ozfish_train_crops"] == "0" for r in dr) and not any(tot.values()))


# ----------------------------------------------------------- end to end
def test_end_to_end(base):
    print("4. end to end (record-list fixture)")
    tmp = os.path.join(base, "world")
    os.makedirs(tmp)
    run, rules, _ = recs.make_fixture(tmp)
    rules["heldout_genera"]["n"] = 0          # the tiny world has none eligible
    rules["trial"]["n_draws"] = 20
    R.build(run, rules, run["out"], log=quiet)
    spec = {"rules": rules, "limits": SPEC["limits"]}
    out = entry.run_trial(run, spec, {"commit": "test"}, log=quiet)
    names = ["species_by_k.csv", "draws.csv", "genera.csv", "summary.json",
             "trial_manifest.json"]
    check("all five files written", all(os.path.isfile(os.path.join(out, n))
                                        for n in names))
    man = json.load(open(os.path.join(out, "trial_manifest.json")))
    ok = all(hashlib.sha256(open(os.path.join(out, n), "rb").read()).hexdigest().upper()
             == h for n, h in man["files_sha256"].items())
    check("manifest hashes equal the files", ok and len(man["files_sha256"]) == 4)
    check("manifest records the rules fingerprint and the record files",
          len(man["spec_rules_sha256"]) == 64 and man["records_manifest_files"])
    run2 = dict(run)
    shutil.copytree(os.path.join(run["out"], "records"),
                    os.path.join(base, "out2", "records"))
    run2["out"] = os.path.join(base, "out2")
    out2 = entry.run_trial(run2, spec, {"commit": "test"}, log=quiet)
    same = all(open(os.path.join(out, n), "rb").read()
               == open(os.path.join(out2, n), "rb").read() for n in names[:4])
    check("the same run twice gives identical tables and summary", same)
    try:
        entry.run_trial(run, spec, {"commit": "test"}, log=quiet)
        refused = False
    except R.RecordError:
        refused = True
    check("an existing trial is never written into", refused)
    spec2 = copy.deepcopy(spec)
    spec2["rules"]["seed"] = 1
    run3 = dict(run, out=os.path.join(base, "out2"))
    shutil.rmtree(os.path.join(base, "out2", "trial"))
    check("refuses a record list built under other rules",
          raises(lambda: entry.run_trial(run3, spec2, {}, log=quiet), R.RecordError))
    dr = list(csv.DictReader(open(os.path.join(out, "draws.csv"))))
    want = {"ozfish": 6, "fishwio": 7, "fathomnet": 3, "yolo-bruv": 3}
    got = {s: {sum(int(r[f"{s}_{p}_crops"]) for p in rules["partitions"])
               for r in dr} for s in want}
    check("each source's crops per partition add up to its grouped crops",
          got == {s: {n} for s, n in want.items()}, str(got))
    oz = {r["seed"]: [int(r[f"ozfish_{p}_crops"]) for p in rules["partitions"]]
          for r in dr}
    check("control: the OzFish crops do move between partitions across draws",
          len({tuple(v) for v in oz.values()}) > 1)
    lines = []
    entry.report(out, log=lines.append)
    check("the report prints species by k and the proposals",
          any("Species usable" in x for x in lines)
          and any("pass all" in x for x in lines))
    check("manifest records the spec's limits; they match no fixture proposal",
          man["spec_limits"] == SPEC["limits"] and man["spec_limits_match"] is None
          and any("equal no proposal" in x for x in lines))
    summ = json.load(open(os.path.join(out, "summary.json")))
    own = summ["proposals"]["k50_with_heldout"]["limits"]
    run4 = dict(run, out=os.path.join(base, "out4"))
    shutil.copytree(os.path.join(run["out"], "records"),
                    os.path.join(base, "out4", "records"))
    out4 = entry.run_trial(run4, {"rules": rules, "limits": own},
                           {"commit": "test"}, log=quiet)
    man4 = json.load(open(os.path.join(out4, "trial_manifest.json")))
    lines = []
    entry.report(out4, log=lines.append)
    check("limits equal to a proposal: the manifest names it, the report says so",
          man4["spec_limits_match"] == "k50_with_heldout"
          and any("equal proposal k50_with_heldout" in x for x in lines))
    same4 = all(open(os.path.join(out, n), "rb").read()
                == open(os.path.join(out4, n), "rb").read() for n in names[:4])
    check("the limits change only the manifest, never the tables or summary", same4)


# ---------------------------------------------------------- fine k grid
def test_kgrid(base):
    print("5. fine k grid")
    rules = copy.deepcopy(SPEC["rules"])
    before = json.dumps(rules, sort_keys=True)
    g = T.with_ks(rules, T.KGRID)
    check("with_ks leaves the rules untouched",
          json.dumps(rules, sort_keys=True) == before)
    check("with_ks changes usable.ks and nothing else",
          g["usable"]["ks"] == list(T.KGRID)
          and {k: v for k, v in g.items() if k != "usable"}
          == {k: v for k, v in rules.items() if k != "usable"}
          and {k: v for k, v in g["usable"].items() if k != "ks"}
          == {k: v for k, v in rules["usable"].items() if k != "ks"})
    check("the grid holds the rules' ks and 75",
          set(rules["usable"]["ks"]) <= set(T.KGRID) and 75 in T.KGRID
          and set(T.KGRID_CANDIDATES) <= set(T.KGRID))
    check("refuses an unsorted, repeated or non-positive grid",
          raises(lambda: T.with_ks(rules, [5, 1]), ValueError)
          and raises(lambda: T.with_ks(rules, [1, 1, 5]), ValueError)
          and raises(lambda: T.with_ks(rules, [0, 5]), ValueError)
          and raises(lambda: T.with_ks(rules, []), ValueError))
    rules["trial"]["n_draws"] = 60
    inp = core.synthetic_input()
    a = D.trial(inp, rules)
    b = D.trial(inp, T.with_ks(rules, T.KGRID))
    same = all(x["seed"] == y["seed"] and x["genera"] == y["genera"]
               and x["sources"] == y["sources"]
               and x["values"]["unseen"] == y["values"]["unseen"]
               and x["values"]["share"] == y["values"]["share"]
               and x["values"]["heldout_cap"] == y["values"]["heldout_cap"]
               for x, y in zip(a, b)) and len(a) == len(b) == 60
    check("every draw the same draw: seeds, genera, divisions, standards", same)
    ks = rules["usable"]["ks"]
    shared = all(x["values"][key][k] == y["values"][key][k]
                 for x, y in zip(a, b) for k in ks
                 for key in ("fixed_set", "fixed_set_no_heldout"))
    shared &= all(x["values"]["usable"][p][k] == y["values"]["usable"][p][k]
                  for x, y in zip(a, b) for k in ks for p in rules["partitions"])
    check("counts at the rules' ks equal the ordinary trial's", shared)
    mono = all(y["values"][key][k1] >= y["values"][key][k2]
               for y in b for k1, k2 in zip(T.KGRID, T.KGRID[1:])
               for key in ("fixed_set", "fixed_set_no_heldout"))
    check("the shared set never grows as k rises", mono)
    moves = any(y["values"]["fixed_set"][70] != y["values"]["fixed_set"][80]
                for y in b) or any(y["values"]["fixed_set"][10]
                                   != y["values"]["fixed_set"][20] for y in b)
    check("control: the new ks are counted, not copied from a neighbour", moves)
    props = T.propose(b, T.with_ks(rules, T.KGRID), candidates=T.KGRID_CANDIDATES)
    check("proposals at k 50, 75 and 100, with and without held-out species",
          sorted(props) == sorted(f"k{k}_{w}_heldout" for k in (50, 75, 100)
                                  for w in ("with", "without")))
    pa = T.propose(a, rules, candidates=(50, 100))
    check("the k 50 and 100 proposals equal the ordinary trial's",
          all(pa[n] == props[n] for n in pa))
    check("refuses a candidate k that was not counted",
          raises(lambda: T.propose(a, rules, candidates=(75,)), ValueError))

    # end to end, beside an ordinary trial
    tmp = os.path.join(base, "kworld")
    os.makedirs(tmp)
    run, frules, _ = recs.make_fixture(tmp)
    frules["heldout_genera"]["n"] = 0
    frules["trial"]["n_draws"] = 20
    R.build(run, frules, run["out"], log=quiet)
    spec = {"rules": frules, "limits": SPEC["limits"]}
    plain = entry.run_trial(run, spec, {"commit": "test"}, log=quiet)
    before = {n: open(os.path.join(plain, n), "rb").read()
              for n in os.listdir(plain)}
    fine = entry.run_trial(run, spec, {"commit": "test"}, log=quiet, kgrid=True)
    check("written to trial_kgrid/, beside the ordinary trial",
          os.path.basename(fine) == "trial_kgrid"
          and os.path.dirname(fine) == os.path.dirname(plain))
    check("the ordinary trial left byte for byte as it was",
          before == {n: open(os.path.join(plain, n), "rb").read()
                     for n in os.listdir(plain)})
    mp = json.load(open(os.path.join(plain, "trial_manifest.json")))
    mf = json.load(open(os.path.join(fine, "trial_manifest.json")))
    check("manifest: same rules fingerprint, the grid and candidates recorded",
          mf["spec_rules_sha256"] == mp["spec_rules_sha256"]
          and mf["ks_counted"] == list(T.KGRID)
          and mf["ks_in_rules"] == frules["usable"]["ks"]
          and mf["candidate_largest_k"] == list(T.KGRID_CANDIDATES)
          and mp["ks_counted"] == frules["usable"]["ks"])
    sp = read_csv(open(os.path.join(plain, "species_by_k.csv")).read())
    sf = read_csv(open(os.path.join(fine, "species_by_k.csv")).read())
    check("species_by_k: one row per draw and grid k",
          len(sf) == 20 * len(T.KGRID)
          and sorted({int(r["k"]) for r in sf}) == list(T.KGRID))
    keyed = {(r["seed"], r["k"]): r for r in sf}
    check("its rows at the rules' ks equal the ordinary trial's",
          all(keyed[(r["seed"], r["k"])] == r for r in sp))
    dp = read_csv(open(os.path.join(plain, "draws.csv")).read())
    df = read_csv(open(os.path.join(fine, "draws.csv")).read())
    check("draws.csv: every column of the ordinary trial equal",
          len(dp) == len(df) and all(all(y[c] == x[c] for c in x)
                                     for x, y in zip(dp, df)))
    summ = json.load(open(os.path.join(fine, "summary.json")))
    check("summary proposals at 50, 75 and 100",
          sorted(summ["proposals"]) == sorted(
              f"k{k}_{w}_heldout" for k in (50, 75, 100)
              for w in ("with", "without")))
    check("an existing trial_kgrid is never written into",
          raises(lambda: entry.run_trial(run, spec, {"commit": "test"},
                                         log=quiet, kgrid=True), R.RecordError))
    lines = []
    entry.report(fine, log=lines.append)
    check("the report prints every grid k",
          all(any(x.strip().startswith(f"{k} ") for x in lines) for k in T.KGRID))


if __name__ == "__main__":
    base = tempfile.mkdtemp(prefix="wp22_trial_")
    try:
        test_helpers()
        test_proposals()
        test_tables()
        test_end_to_end(base)
        test_kgrid(base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
