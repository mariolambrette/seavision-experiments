#!/usr/bin/env python3
"""The v3 text vectors (schedule WP25, decision 2; project doc "WP25 config
decisions", "The text part"): one backbone per command.

Embeds the 545 species' three strings with one image-text model and writes
<embeddings>/v3_text/<backbone>/ (vectors.npy, done.json). Reads the names
table and the model; no image, label or score.

    python experiments/v3_text/embed.py --backbone clip_laion2b

Refuses uncommitted changes, an input that differs from its pin, a string
longer than the model takes, and a backbone already made.
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


def start(args):
    """What both scripts need -> (run, spec, extract spec, provenance,
    device). The hub goes offline before anything imports it: checkpoints
    come from the local cache, at the pinned revision, or not at all."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, ROOT)
    from evaluate.classify import deterministic
    deterministic()
    import torch
    from extract.provenance import device_info, git_state, versions
    from splits.spec import load_yaml_strict
    run = load_yaml_strict(args.run)
    spec = load_yaml_strict(os.path.join(ROOT, run["spec"]))
    extract_spec = load_yaml_strict(os.path.join(ROOT, run["extract_spec"]))
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    dev = torch.device(args.device or run["device"])
    return run, spec, extract_spec, {
        "commit": gs["commit"], "versions": versions(),
        "device": device_info(dev)}, dev


def arguments(doc):
    ap = argparse.ArgumentParser(description=doc.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_text", "run.yaml"))
    ap.add_argument("--device", help="default: run.yaml's")
    return ap


def main():
    ap = arguments(__doc__)
    ap.add_argument("--backbone", required=True)
    args = ap.parse_args()
    run, spec, extract_spec, provenance, dev = start(args)
    from extract import text
    from extract.checkpoints import PinError
    try:
        out = text.extract_backbone(args.backbone, run, spec, extract_spec,
                                    provenance, ROOT, dev)
    except (text.TextError, PinError) as e:
        sys.exit(f"\nNOT DONE: {e}")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()
