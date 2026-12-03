#!/usr/bin/env python3
"""The v3 split's real draw (schedule WP22, part 2d-i; decisions 6-9).

Seed 12345, then 12346, ... up to 10 attempts, under the spec's `rules` and
`limits` (set from the trial run, 3 December); the first draw meeting every
limit is kept. Every record of the record list is labelled and written to
<out>/split/, then checks 1-12 run on the files as written. Only if all pass
is the folder kept; otherwise nothing is, and the reasons go to
<out>/split.failed.json.

    python experiments/v3_split/real_draw.py

Refuses uncommitted changes, limits not yet set, a record list built under
other rules, and an existing split (a change after the draw is a new
version, v3.1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from extract.provenance import git_state  # noqa: E402
from splits import cut, records  # noqa: E402
from splits.spec import load_spec, load_yaml_strict  # noqa: E402


def report(out, log=print):
    with open(os.path.join(out, "split_manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    v = m["values"]
    k = str(m["spec_limits"]["largest_k"])
    log(f"\nKept seed {m['seed_used']} (attempt {m['attempt'] + 1} of "
        f"{len(m['attempts'])} tried)")
    log("Held-out genera: " + ", ".join(m["heldout_genera"]))
    log(f"Shared species set at k = {k}: {v['fixed_set'][k]} "
        f"({v['fixed_set_no_heldout'][k]} without held-out species); "
        f"usable at k = {cut.EXTRA_K} too: {m['fixed_set_size'][str(cut.EXTRA_K)]}")
    log(f"Unseen species in test at k = 20: {v['unseen']['test']}; "
        f"held-out share of training: {v['heldout_cap']}%")
    log("OzFish shares (points from 40/30/30): " + ", ".join(
        f"{p} {d:+}" for p, d in v["share_dev"].items()))
    log("\nRecords per label:")
    for s, c in m["summary"]["labels"].items():
        log(f"  {s}: " + "  ".join(f"{a} {n:,}" for a, n in c.items()))
    log("\nGroups per partition:")
    for src, d in m["division"].items():
        log(f"  {src:<10} " + "  ".join(f"{p} {n}" for p, n in d["groups"].items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_split", "run.yaml"))
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_spec(os.path.join(ROOT, run["spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    try:
        out = cut.cut(run, spec, {"commit": gs["commit"], "run_yaml": run})
    except (records.RecordError, ValueError) as e:
        sys.exit(f"\nNOT WRITTEN: {e}")
    print("\nSplit written:", out)
    report(out)


if __name__ == "__main__":
    main()
