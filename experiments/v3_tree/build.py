#!/usr/bin/env python3
"""The v3 taxonomy tree (schedule WP16; project doc "WP16 config decisions").

Builds the tree under spec.yaml from the pinned collation, then checks T1-T8
on the files as written. Only if all pass is <out> kept; otherwise nothing
is, and the reasons go to <out>.failed.json. Then copies nodes.csv and
categories.csv into experiments/v3_tree/published/ (to be committed).

    python experiments/v3_tree/build.py
    python experiments/v3_tree/build.py --publish-only   # if the copy failed

Refuses uncommitted changes, inputs whose sha256 differs from the spec, an
existing output (a change is a new version, v3.1) and a non-empty
published/ folder. Reads no embedding or score.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import taxonomy  # noqa: E402
from extract.provenance import git_state  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def report(out, log=print):
    with open(os.path.join(out, taxonomy.MANIFEST), encoding="utf-8") as fh:
        m = json.load(fh)
    c = m["counts"]
    log(f"\n{c['categories']:,} categories placed; nodes by rank "
        f"{c['nodes_by_rank']}")
    log(f"Filled nodes {c['filled_nodes']}")
    log(f"Fixed species {c['fixed_species']}; OzFish {c['ozfish_species']}")
    log(f"Fault-A names reported {c['fault_a_names']}")
    log(f"Elapsed {m['elapsed_s']} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_tree", "run.yaml"))
    ap.add_argument("--publish-only", action="store_true",
                    help="copy an already built tree into published/")
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_yaml_strict(os.path.join(ROOT, run["spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    try:
        if args.publish_only:
            out = os.path.normpath(run["out"])
        else:
            out = taxonomy.v3_build(run, spec, {"commit": gs["commit"],
                                                "run_yaml": run}, ROOT)
            print("\nTree written:", out)
            report(out)
        pub = taxonomy.publish(out, ROOT)
    except (taxonomy.TreeError, ValueError) as e:
        sys.exit(f"\nNOT DONE: {e}")
    print("Published copy:", pub, "(commit it)")


if __name__ == "__main__":
    main()
