#!/usr/bin/env python3
"""The v3 split's published files and check 13 (schedule WP22, part 2d-ii;
decision 9).

Reads the working split (<out>/split, as the real draw left it) and the
collation, writes the split per public unit to <out>/published/ (OzFish
deployments, FishWIO videos, FathomNet images, held-out genera with their
AphiaIDs, the fixed species set, a README), and rebuilds every record's
label from those files alone (check 13). Only if it matches the working
files exactly is the folder kept. The small files are then copied into
experiments/v3_split/published/ for the repository; the FathomNet list
(~470,000 images) stays on disk for the Zenodo deposit.

    python experiments/v3_split/publish.py
    python experiments/v3_split/publish.py --copy-only    # copy again

Refuses uncommitted changes, a split drawn under another spec, split or
record files changed since they were written, and an existing folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from extract.provenance import git_state  # noqa: E402
from splits import publish, records  # noqa: E402
from splits.spec import load_spec, load_yaml_strict  # noqa: E402

REPO_DIR = os.path.join(ROOT, "experiments", "v3_split", "published")


def report(out, log=print):
    with open(os.path.join(out, "published_manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    log("\nUnits per partition:")
    for src, c in m["counts"].items():
        log(f"  {src:<10} " + "  ".join(f"{p} {n:,}" for p, n in sorted(c.items())))
    with open(os.path.join(out, "heldout_genera.csv"), encoding="utf-8") as fh:
        rows = fh.read().strip().splitlines()[1:]
    log("Held-out genera (genus, AphiaID): " + "; ".join(r.replace(",", " ")
                                                          for r in rows))
    log(f"Check 13: {'passed' if all(m['checks'].values()) else 'FAILED'} "
        f"({m['records_compared']:,} records rebuilt from the published files)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_split", "run.yaml"))
    ap.add_argument("--copy-only", action="store_true",
                    help="copy the small files of an existing <out>/published "
                         "into the repository again")
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_spec(os.path.join(ROOT, run["spec"]))
    out = os.path.join(run["out"], "published")
    if not args.copy_only:
        gs = git_state(ROOT)
        if gs["dirty"] is not False:
            sys.exit("refusing to run: uncommitted changes in the repository "
                     f"(or git unavailable): {gs['status']}")
        try:
            out = publish.publish(run, spec, {"commit": gs["commit"],
                                              "run_yaml": run})
        except (records.RecordError, ValueError) as e:
            sys.exit(f"\nNOT WRITTEN: {e}")
        print("\nPublished files written:", out)
        report(out)
    try:
        copied = publish.verify_and_copy(out, REPO_DIR)
    except records.RecordError as e:
        sys.exit(f"\nNOT COPIED: {e}")
    print(f"\nCopied into {REPO_DIR} (commit these):")
    for name, h in copied.items():
        print(f"  {name}  {h[:16]}")
    print(f"Kept on disk for Zenodo: {os.path.join(out, publish.FATHOMNET_FILE)}")


if __name__ == "__main__":
    main()
