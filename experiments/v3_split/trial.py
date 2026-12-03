#!/usr/bin/env python3
"""The v3 split's trial run (schedule WP22, part 2c-ii; decisions 2 and 6).

200 draws under the spec's `rules`, seeds trial-1 ... trial-200, counts only:
no embedding or result is read. Reads the record list (<out>/records),
writes <out>/trial/ (species_by_k.csv, draws.csv, genera.csv, summary.json,
trial_manifest.json). From these the largest k is set (from the species-by-k
plot alone) and then the limits, which are committed before the real draw.

    python experiments/v3_split/trial.py
    python experiments/v3_split/trial.py --kgrid

--kgrid counts the same 200 draws at the fine k grid (trialsum.KGRID: 1, 5,
10, 20 ... 120, with 75) and proposes limits at k = 50, 75 and 100, into
<out>/trial_kgrid/. It changes only what is counted: the spec's rules, the
seeds and the draws are the same, and the manifest records the grid.

Refuses uncommitted changes, a record list built under other rules, and an
existing trial folder (a complete output is never written into).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from extract.provenance import git_state  # noqa: E402
from splits import draw, records, trialsum  # noqa: E402
from splits.spec import load_spec, load_yaml_strict, rules_hash  # noqa: E402


def run_trial(run, spec, provenance, log=print, kgrid=False):
    """-> the trial folder. Raises records.RecordError on refusal.
    kgrid: count at trialsum.KGRID into trial_kgrid/ (same draws)."""
    t0 = time.time()
    rules = spec["rules"]
    if kgrid:
        mrules = trialsum.with_ks(rules, trialsum.KGRID)
        candidates = trialsum.KGRID_CANDIDATES
    else:
        mrules, candidates = rules, (50, 100)
    out = os.path.join(run["out"], "trial_kgrid" if kgrid else "trial")
    if os.path.exists(out):
        raise records.RecordError(f"{out} exists: a complete trial is never "
                                  "written into")
    part = out + ".part"
    if os.path.exists(part):
        shutil.rmtree(part)
    log("1. record list")
    inp = records.load_draw_input(os.path.join(run["out"], "records"), rules,
                                  log)
    log(f"  {len(inp.species_groups):,} OzFish species, "
        f"{len(inp.eligible)} eligible genera")
    log(f"2. {rules['trial']['n_draws']} trial draws, species counted at k = "
        + ", ".join(str(k) for k in mrules["usable"]["ks"]))
    tr = draw.trial(inp, mrules)
    log(f"  done [{time.time() - t0:,.0f}s]")
    os.makedirs(part)
    files = trialsum.tables(tr, inp, mrules)
    summ = trialsum.summary(tr, inp, mrules, candidates=candidates)
    files["summary.json"] = trialsum.dumps(summ)
    hashes = {}
    for name, text in files.items():
        data = text.encode("utf-8")
        with open(os.path.join(part, name), "wb") as fh:
            fh.write(data)
        hashes[name] = hashlib.sha256(data).hexdigest().upper()
    man = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "provenance": provenance,
           "spec_rules_sha256": rules_hash(spec),
           "ks_counted": list(mrules["usable"]["ks"]),
           "ks_in_rules": list(rules["usable"]["ks"]),
           "candidate_largest_k": list(candidates),
           "spec_limits": spec["limits"],
           "spec_limits_match": trialsum.matching_proposal(
               summ["proposals"], spec["limits"]),
           "records_manifest_files": inp.meta["records_manifest"]["files_sha256"],
           "n_draws": len(tr), "seeds": [t["seed"] for t in tr][:1]
           + ["..."] + [t["seed"] for t in tr][-1:],
           "python": platform.python_version(),
           "files_sha256": hashes,
           "elapsed_s": round(time.time() - t0, 1)}
    with open(os.path.join(part, "trial_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(man, fh, indent=2, sort_keys=True)
    os.replace(part, out)
    return out


def report(out, log=print):
    with open(os.path.join(out, "summary.json"), encoding="utf-8") as fh:
        s = json.load(fh)

    def mr(d):
        return f"{d['p50']} [{d['p2']}-{d['p98']}]"
    log("\nSpecies usable at each k, median [2nd-98th percentile] of "
        f"{s['n_draws']} draws:")
    log(f"  {'k':>4}  {'shared set':>16}  {'shared, no held-out':>20}  "
        f"{'validation':>16}  {'test':>16}")
    for k in sorted(s["species_by_k"]["fixed_set"], key=int):
        log(f"  {k:>4}  {mr(s['species_by_k']['fixed_set'][k]):>16}  "
            f"{mr(s['species_by_k']['fixed_set_no_heldout'][k]):>20}  "
            f"{mr(s['species_by_k']['validation'][k]):>16}  "
            f"{mr(s['species_by_k']['test'][k]):>16}")
    v = s["values"]
    log("\nOther standards, median [2nd-98th]:")
    for key in ("unseen_test", "unseen_validation", "unseen_train",
                "max_abs_share_dev", "heldout_cap"):
        log(f"  {key:<20} {mr(v[key])}")
    log("\nFishWIO shootings, validation / test: "
        f"{mr(v['fishwio_validation_groups'])} / {mr(v['fishwio_test_groups'])}")
    log(f"Eligible genera: {len(s['eligible_genera'])}")
    mpath = os.path.join(out, "trial_manifest.json")
    if os.path.exists(mpath):
        with open(mpath, encoding="utf-8") as fh:
            man = json.load(fh)
        if "spec_limits" in man:
            m = man["spec_limits_match"]
            log("\nThe spec's limits " + (f"equal proposal {m}" if m else
                "equal no proposal of this trial") + ": "
                + ", ".join(f"{k} {v}" for k, v in man["spec_limits"].items()))
    log("\nProposed limits (each met by about 98% of draws) and pass rates:")
    for name, p in s["proposals"].items():
        lim = p["limits"]
        log(f"  {name:<26} fixed_set_min {lim['fixed_set_min']}, band "
            f"{lim['share_band_points']}, cap {lim['heldout_cap_percent']}%  "
            f"-> pass all {p['pass_all']:.1%} ("
            + ", ".join(f"{k} {r:.1%}" for k, r in p["pass_rate"].items()) + ")")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_split", "run.yaml"))
    ap.add_argument("--kgrid", action="store_true",
                    help="count the same draws at the fine k grid, into "
                         "trial_kgrid/")
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_spec(os.path.join(ROOT, run["spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    try:
        out = run_trial(run, spec, {"commit": gs["commit"], "run_yaml": run},
                        kgrid=args.kgrid)
    except records.RecordError as e:
        sys.exit(f"\nNOT WRITTEN: {e}")
    print("\nTrial written:", out)
    report(out)


if __name__ == "__main__":
    main()
