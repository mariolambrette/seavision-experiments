#!/usr/bin/env python3
"""Checks of the v3 readout rule (extract/readout_spec.py; schedule WP24).

  1  rule      blocks_for reproduces the WP24 layer table (typed in here
               independently of the spec), and equals f*L rounded half-up in
               exact fractions for every depth from 1 to 64
  2  spec      the loaded model's depth and CLS token must give exactly the
               spec's blocks, tokens and arrays
  3  select    each stored array is the right token at the right 0-based
               block; `final` is the model's own pooled output
  4  models    (with --models) every real architecture, built WITHOUT
               weights on the CPU, has the spec's depth and CLS token, and
               its forward pass gives the spec's `final` source. Needs the
               model libraries; takes a few minutes.

Every check has negative controls that must fail.

    python tests/test_readout_v3.py
    python tests/test_readout_v3.py --models
    python tests/test_readout_v3.py --models --only bioclip25_huge
"""
from __future__ import annotations

import gc
import math
import os
import sys
from fractions import Fraction
from types import SimpleNamespace

import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from extract.backbones.base import Readout  # noqa: E402
from extract.readout_spec import (blocks_for, check_v3_backbone,  # noqa: E402
                                  select_v3, v3_arrays)

with open(os.path.join(ROOT, "experiments", "v3_extract", "spec.yaml"),
          encoding="utf-8") as fh:
    SPEC = yaml.safe_load(fh)
FR = [tuple(f) for f in SPEC["readouts"]["fractions"]]
FAILS = []

# The WP24 table (schedule v3), counted from 1, typed in independently.
TABLE = {24: [16, 18, 20, 22], 32: [21, 24, 27, 29], 27: [18, 20, 23, 25],
         18: [12, 14, 15, 17]}


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=(ValueError, KeyError)):
    try:
        fn()
    except exc:
        return True
    return False


def test_rule():
    print("1. the rule")
    ok = all([k + 1 for k in blocks_for(L, FR)] == want
             for L, want in TABLE.items())
    check("reproduces the WP24 table (L = 18, 24, 27, 32)", ok)
    check("spec fractions are 2/3, 3/4, 5/6, 11/12",
          FR == [(2, 3), (3, 4), (5, 6), (11, 12)])
    bad = []
    for L in range(1, 65):
        try:
            got = blocks_for(L, FR)
        except ValueError:
            continue                       # tiny depths repeat blocks: refused
        ref = [math.floor(Fraction(p, q) * L + Fraction(1, 2)) - 1 for p, q in FR]
        if got != ref:
            bad.append(L)
    check("equals f*L rounded half-up (exact fractions), depths 1-64", not bad,
          f"mismatch at {bad}" if bad else "")
    rnd = {L: [round(p / q * L) for p, q in FR] for L in TABLE}
    check("control: Python's round() gets the table wrong",
          any(rnd[L] != TABLE[L] for L in TABLE),
          "wrong at L = " + ", ".join(str(L) for L in TABLE if rnd[L] != TABLE[L]))
    flo = {L: [int(p / q * L) for p, q in FR] for L in TABLE}
    check("control: truncation gets the table wrong",
          any(flo[L] != TABLE[L] for L in TABLE))
    check("refuses depths where blocks repeat", raises(lambda: blocks_for(3, FR)))
    check("refuses a fraction above 1", raises(lambda: blocks_for(24, [(5, 4)])))


def fake(name):
    b = SPEC["backbones"][name]
    return SimpleNamespace(n_layers=b["n_layers"],
                           has_cls="cls" in b["layer_tokens"])


def test_spec():
    print("2. loaded model against the spec")
    for name, b in SPEC["backbones"].items():
        try:
            got = check_v3_backbone(fake(name), name, b, FR)
            check(name, got["arrays"] == b["arrays"],
                  f"blocks {got['blocks_from_1']} (from 1)")
        except ValueError as e:
            check(name, False, str(e))
    total = sum(len(b["arrays"]) for b in SPEC["backbones"].values())
    check("68 readouts in all", total == 68 == SPEC["readouts"]["count"])

    def broken(name, adapter_change=None, spec_change=None):
        b = dict(SPEC["backbones"][name], **(spec_change or {}))
        a = fake(name)
        for k, v in (adapter_change or {}).items():
            setattr(a, k, v)
        return lambda: check_v3_backbone(a, name, b, FR)

    sig, dv2 = SPEC["backbones"]["siglip2_naflex"], SPEC["backbones"]["dinov2_vitl14_reg"]
    for label, fn in [
        ("Bio-DINO loaded with 24 blocks (wrong checkpoint)",
         broken("bio_dino_252", {"n_layers": 24})),
        # Each control below is internally consistent, so only the check it
        # targets can catch it (blocks and arrays still agree with the rule).
        ("spec depth differs from the loaded model (blocks still match)",
         broken("clip_laion2b", spec_change={"n_layers": 25})),
        ("CLS asked of SigLIP 2, arrays consistent", broken(
            "siglip2_naflex", spec_change={
                "layer_tokens": ["cls", "patch_mean"],
                "arrays": v3_arrays(sig["blocks"], ["cls", "patch_mean"])})),
        ("CLS skipped for a model that has one, arrays consistent", broken(
            "dinov2_vitl14_reg", spec_change={
                "layer_tokens": ["patch_mean"],
                "arrays": v3_arrays(dv2["blocks"], ["patch_mean"])})),
        ("spec blocks by round() for SigLIP 2",
         broken("siglip2_naflex", spec_change={"blocks": [17, 19, 21, 24]})),
        ("spec blocks counted from 1 (not 0-based)",
         broken("clip_laion2b", spec_change={"blocks": [16, 18, 20, 22]})),
        ("CLS asked of SigLIP 2", broken("siglip2_naflex", spec_change={
            "layer_tokens": ["cls", "patch_mean"]})),
        ("model has a CLS but the spec skips it",
         broken("dinov2_vitl14_reg", spec_change={"layer_tokens": ["patch_mean"]})),
        ("arrays out of order", broken("bioclip2", spec_change={
            "arrays": list(reversed(SPEC["backbones"]["bioclip2"]["arrays"]))})),
        ("final missing from arrays", broken("dinov3_vitl16", spec_change={
            "arrays": SPEC["backbones"]["dinov3_vitl16"]["arrays"][:-1]})),
    ]:
        check(f"control: {label}", raises(fn))


def fake_readout(L, has_cls, pooled):
    """Values encode (token, block): cls 1000+k, patch_mean 2000+k,
    normed 3000+k; pooled outputs 9000+i."""
    B, d = 2, 3
    lay = torch.arange(L, dtype=torch.float32).view(1, L, 1).expand(B, L, d)
    return Readout(cls=(1000 + lay) if has_cls else None,
                   patch_mean=2000 + lay, patch_mean_normed=3000 + lay,
                   pooled={p: torch.full((B, d), 9000.0 + i)
                           for i, p in enumerate(pooled)})


# Only DINOv2 runs at a size its position grid was not trained at (224 px from
# a 518 px grid; spec.yaml and WP24 decision 2). Every other v3 size is native.
EXPECT_INTERPOLATED = {"dinov2_vitl14_reg"}

POOLED = {"open_clip": ["pre_projection", "post_projection"],
          "dinov2": ["pooler_output"], "dinov3": ["pooler_output"],
          "birder": ["embedding"], "siglip2": ["attention_pool"]}


def test_select():
    print("3. selection from a batch")
    ok = True
    for name, b in SPEC["backbones"].items():
        has_cls = "cls" in b["layer_tokens"]
        pooled = POOLED[b["adapter"]]
        r = fake_readout(b["n_layers"], has_cls, pooled)
        got = select_v3(r, b["arrays"], b["final"])
        for n, t in got.items():
            if n == "final":
                want = 9000.0 + pooled.index(b["final"])
            else:
                tok, k = n.split("@")
                want = {"cls": 1000, "patch_mean": 2000}[tok] + int(k)
            ok &= bool((t == want).all()) and tuple(t.shape) == (2, 3)
    check("every array is the right token at the right block", ok)
    b = SPEC["backbones"]["clip_laion2b"]
    r = fake_readout(24, True, POOLED["open_clip"])
    got = select_v3(r, b["arrays"], b["final"])
    check("CLIP-family final is post-projection, not pre-projection",
          bool((got["final"] == 9001.0).all()))
    check("control: a final source the model lacks",
          raises(lambda: select_v3(r, ["final"], "pooler_output")))
    check("control: the normed patch mean (not in v3)",
          raises(lambda: select_v3(r, ["patch_mean_normed@15"], "post_projection")))
    rs = fake_readout(27, False, POOLED["siglip2"])
    check("control: CLS from SigLIP 2",
          raises(lambda: select_v3(rs, ["cls@17"], "attention_pool")))
    check("v3_arrays order: per block CLS then patch mean, final last",
          v3_arrays([1, 2], ["cls", "patch_mean"]) ==
          ["cls@1", "patch_mean@1", "cls@2", "patch_mean@2", "final"])


def test_models(only=None):
    print("4. real architectures, no weights, CPU")
    from extract.backbones import REGISTRY
    from extract.preprocess import naflex_inputs
    from PIL import Image
    img = Image.new("RGB", (120, 80), (90, 140, 160))
    for name, b in SPEC["backbones"].items():
        if only and name not in only:
            continue
        ad = None
        try:
            ad = REGISTRY[name]().load(torch.device("cpu"), b["size"],
                                       no_weights=True)
            got = check_v3_backbone(ad, name, b, FR)
            if ad.input_mode == "naflex":
                p, m, s = naflex_inputs(img, "native", b["size"], ad.patch_size,
                                        ad.mean, ad.std)
                r = ad.forward(p[None], m[None], s[None])
            else:
                r = ad.forward(torch.zeros(1, 3, b["size"], b["size"]))
            out = select_v3(r, got["arrays"], b["final"])
            interp_ok = ad.interpolated == (name in EXPECT_INTERPOLATED)
            check(name, len(out) == len(b["arrays"]) and interp_ok,
                  f"{ad.n_layers} blocks, cls {ad.has_cls}, final "
                  f"{b['final']} {tuple(out['final'].shape)}, interpolated "
                  f"{ad.interpolated}")
        except Exception as e:                      # noqa: BLE001
            check(name, False, f"{type(e).__name__}: {e}")
        finally:
            del ad                  # one model in memory at a time
            gc.collect()


if __name__ == "__main__":
    test_rule()
    test_spec()
    test_select()
    if "--models" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1:] if "--only" in sys.argv else None
        test_models(only)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)