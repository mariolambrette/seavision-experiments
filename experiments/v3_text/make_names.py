#!/usr/bin/env python3
"""The names table of the v3 text embeddings (schedule WP25, decision 2;
project doc "WP25 config decisions", "The text part").

Matches every OzFish species to GBIF's name for it, writes the three strings
the text models are given, and checks the table (N1-N6) as written. Only if
every check passes is it kept, in experiments/v3_text/published/ (to be
committed). Reads no image, embedding or score.

    python experiments/v3_text/make_names.py

Refuses uncommitted changes, inputs whose sha256 differs from the spec, and
an existing table (a change is a new version, v3.1).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import names  # noqa: E402
from extract.provenance import git_state  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_text", "run.yaml"))
    args = ap.parse_args()
    run = load_yaml_strict(args.run)
    spec = load_yaml_strict(os.path.join(ROOT, run["spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    try:
        out = names.v3_names(run, spec, {"commit": gs["commit"]}, ROOT)
    except names.NamesError as e:
        sys.exit(f"\nNOT DONE: {e}")
    with open(os.path.join(out, names.MANIFEST), encoding="utf-8") as fh:
        man = json.load(fh)
    print(f"\nNames table written: {out} (commit it)")
    print("Matched by", man["counts"]["matched_by"])
    print(f"{names.TABLE} sha256 {man['files_sha256'][names.TABLE]}; "
          f"{man['elapsed_s']} s")


if __name__ == "__main__":
    main()
