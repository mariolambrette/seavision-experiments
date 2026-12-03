#!/usr/bin/env python3
"""The v3 draws (schedule WP23; project doc "WP23 config decisions").

Three jobs (main-validation, main-test, additional-test), 10 draws each,
under spec.yaml, from the pinned v3 split; then checks D1-D12 on the files
as written. Only if all pass is <out> kept; otherwise nothing is, and the
reasons go to <out>.failed.json.

    python experiments/v3_draws/make.py

Refuses uncommitted changes, inputs whose sha256 differs from the spec, a
spec that disagrees with the split's, and an existing output (a change is a
new version, v3.1). Reads no embedding: D9 reads key lists only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import draws  # noqa: E402
from extract.provenance import git_state  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def report(out, log=print):
    with open(os.path.join(out, "draws_manifest.json"), encoding="utf-8") as fh:
        m = json.load(fh)
    log(f"\nFixed set {m['fixed_set']} species; k = 100 set {m['k100_set']}")
    for job, c in m["counts"].items():
        log(f"  {job:<16} {c['species']:>4} species  {c['ref_rows']:>8,} "
            f"reference rows  {c['query_rows']:>9,} query rows  "
            f"retried in {c['attempts_over_0']} cases (max attempt "
            f"{c['max_attempt']})")
    log(f"Elapsed {m['elapsed_s']} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_draws", "run.yaml"))
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_yaml_strict(os.path.join(ROOT, run["spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    try:
        out = draws.v3_build(run, spec, {"commit": gs["commit"],
                                         "run_yaml": run}, ROOT)
    except (draws.DrawError, ValueError) as e:
        sys.exit(f"\nNOT WRITTEN: {e}")
    print("\nDraws written:", out)
    report(out)


if __name__ == "__main__":
    main()
