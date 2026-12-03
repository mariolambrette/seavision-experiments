#!/usr/bin/env python3
"""Build the v3 record list (schedule WP22, part 2c-i).

Every record of the four shard sets, with its source, group, stratum,
species, genus and public identifier, checked (WP22 checks 1, 10 and 14, plus
the loader's own) and written to <out>/records/ (run.yaml). The trial run and
the real draw both read it. Core: splits/records.py.

    python experiments/v3_split/records.py
    python experiments/v3_split/records.py --run experiments/v3_split/run.yaml

Refuses uncommitted changes, so the manifest names the code that ran.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from extract.provenance import git_state  # noqa: E402
from splits import records  # noqa: E402
from splits.spec import load_spec, load_yaml_strict, rules_hash  # noqa: E402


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
    prov = {"commit": gs["commit"], "run_yaml": run,
            "spec_rules_sha256": rules_hash(spec)}
    try:
        man = records.build(run, spec["rules"], run["out"], provenance=prov)
    except records.RecordError as e:
        sys.exit(f"\nNOT WRITTEN: {e}")
    print("\nRecord list written:", os.path.join(run["out"], "records"))
    for s, c in man["counts"].items():
        print(f"  {s:<11} " + "  ".join(f"{k} {v:,}" for k, v in sorted(c.items())))
    print("  checks: " + ", ".join(f"{k} {'ok' if v else 'FAILED'}"
                                   for k, v in man["checks"].items()))
    print(f"  {man['elapsed_s']:,.0f} s")


if __name__ == "__main__":
    main()
