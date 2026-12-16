#!/usr/bin/env python3
"""Checks the v3 text vectors as written (V1-V6) and, if every check passes,
writes <embeddings>/v3_text/text_manifest.json, whose sha256 the search's
spec pins. Run once all four backbones are made.

Makes every vector again in this process and compares; also compares them
with the ones each model's own library gives for the same names.

    python experiments/v3_text/verify.py
"""
from __future__ import annotations

import sys

from embed import ROOT, arguments, start      # beside this file


def main():
    args = arguments(__doc__).parse_args()
    run, spec, extract_spec, provenance, dev = start(args)
    from evaluate.names import sha256_file
    from extract import text
    from extract.checkpoints import PinError
    try:
        path = text.verify(run, spec, extract_spec, provenance, ROOT, dev)
    except (text.TextError, PinError) as e:
        sys.exit(f"\nNOT DONE: {e}")
    print(f"\nALL PASS. Manifest: {path}\nsha256 {sha256_file(path)}")


if __name__ == "__main__":
    main()
