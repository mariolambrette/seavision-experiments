#!/usr/bin/env python3
"""Checks of checkpoint pinning and the registry against the v3 spec (WP24).

  1  registry    every spec backbone has a registry entry that loads what the
                 spec says (names, architecture, birder's checkpoint and size)
  2  hub pins    a cache holding the pinned commit passes; a different
                 commit, a missing snapshot, a missing repo, an online hub
                 and a spec with no pin or two pins are all stopped
  3  birder pin  the weights file with the pinned sha256 passes; a changed
                 or missing file is stopped (it would be downloaded)

By default the hub checks run against a FAKE cache built in a temporary
folder, so this runs anywhere. With --real they also run against this
machine's actual Hugging Face cache and birder weights: the check WP24's run
will make before loading anything.

    python tests/test_checkpoints_v3.py
    python tests/test_checkpoints_v3.py --real
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile

# Must happen before anything imports huggingface_hub.
REAL = "--real" in sys.argv
FAKE_CACHE = tempfile.mkdtemp(prefix="fake_hf_cache_")
os.environ["HF_HUB_OFFLINE"] = "1"
if not REAL:
    os.environ["HF_HUB_CACHE"] = FAKE_CACHE

import yaml  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from extract.backbones import REGISTRY  # noqa: E402
from extract.checkpoints import (PinError, check_pin, check_registry,  # noqa: E402
                                 sha256_file)

with open(os.path.join(ROOT, "experiments", "v3_extract", "spec.yaml"),
          encoding="utf-8") as fh:
    SPEC = yaml.safe_load(fh)
BACKBONES = SPEC["backbones"]
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def stops(fn):
    try:
        fn()
    except PinError:
        return True
    return False


def control(name, fn):
    """A negative control passes when the broken case is STOPPED."""
    check(f"control: {name}", stops(fn))


def test_registry():
    print("1. registry matches the spec")
    for name, b in BACKBONES.items():
        ok = name in REGISTRY and not stops(
            lambda: check_registry(name, b, REGISTRY[name]()))
        check(name, ok)
    ad = REGISTRY["bio_dino_252"]()
    check("bio_dino_252 is the 252 px checkpoint at its own size",
          ad.default_checkpoint.endswith("-252px") and ad.default_size == 252)
    ad = REGISTRY["bio_dino"]()
    check("bio_dino still the 224 px checkpoint (WP8/WP9)",
          ad.default_checkpoint.endswith("-224px") and ad.default_size == 224)

    def broken(name, **change):
        b = copy.deepcopy(BACKBONES[name])
        b.update(change)
        return lambda: check_registry(name, b, REGISTRY[name]())

    control("wrong birder checkpoint (224 px)",
            broken("bio_dino_252",
                   checkpoint="vit_reg4_so150m_p14_ls_dino-v2-bio-224px"))
    control("wrong birder native size", broken("bio_dino_252", size=224))
    control("wrong open_clip architecture", broken("bioclip25_huge", arch="ViT-L-14"))
    control("wrong hub checkpoint", broken("dinov3_vitl16",
                                           checkpoint="facebook/dinov3-vits16-pretrain-lvd1689m"))
    control("hub_repo disagrees with checkpoint",
            broken("siglip2_naflex", hub_repo="google/siglip2-so400m-patch14-384"))
    control("wrong adapter family", broken("dinov2_vitl14_reg", adapter="dinov3"))
    control("spec names the wrong registry entry",
            lambda: check_registry("bio_dino_252", BACKBONES["bio_dino_252"],
                                   REGISTRY["bio_dino"]()))


def fake_cache(repo, main, snapshots):
    d = os.path.join(FAKE_CACHE, "models--" + repo.replace("/", "--"))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "refs"))
    with open(os.path.join(d, "refs", "main"), "w", encoding="utf-8") as fh:
        fh.write(main)
    for s in snapshots:
        os.makedirs(os.path.join(d, "snapshots", s))


def test_hub_pins():
    print("2. hub pins (fake cache)")
    hub = {n: b for n, b in BACKBONES.items() if "revision" in b}
    import huggingface_hub.constants as C
    saved = C.HF_HUB_CACHE
    C.HF_HUB_CACHE = FAKE_CACHE
    try:
        for n, b in hub.items():
            fake_cache(b["hub_repo"], b["revision"], [b["revision"]])
        ok = all(not stops(lambda n=n, b=b: check_pin(n, b, ROOT, "models"))
                 for n, b in hub.items())
        check(f"all {len(hub)} hub backbones pass with the pinned commit", ok)
        n, b = "dinov3_vitl16", hub["dinov3_vitl16"]
        other = "0" * 40
        fake_cache(b["hub_repo"], other, [b["revision"], other])
        control("cache main moved to another commit",
                lambda: check_pin(n, b, ROOT, "models"))
        fake_cache(b["hub_repo"], b["revision"], [])
        control("pinned snapshot missing", lambda: check_pin(n, b, ROOT, "models"))
        shutil.rmtree(os.path.join(FAKE_CACHE, "models--" +
                                   b["hub_repo"].replace("/", "--")))
        control("repo not in the cache", lambda: check_pin(n, b, ROOT, "models"))
        fake_cache(b["hub_repo"], b["revision"], [b["revision"]])
        C.HF_HUB_OFFLINE = False
        control("hub online", lambda: check_pin(n, b, ROOT, "models"))
        C.HF_HUB_OFFLINE = True
        both = dict(b, weights_sha256="A" * 64, weights_file="x.pt")
        control("two pins", lambda: check_pin(n, both, ROOT, "models"))
        none = {k: v for k, v in b.items() if k != "revision"}
        control("no pin", lambda: check_pin(n, none, ROOT, "models"))
    finally:
        C.HF_HUB_CACHE = saved
        C.HF_HUB_OFFLINE = True


def test_birder_pin():
    print("3. birder pin (temporary weights file)")
    b = BACKBONES["bio_dino_252"]
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "models"))
    path = os.path.join(d, "models", b["weights_file"])
    with open(path, "wb") as fh:
        fh.write(os.urandom(1 << 20))
    fake = dict(b, weights_sha256=sha256_file(path))
    check("file with the pinned sha256 passes",
          not stops(lambda: check_pin("bio_dino_252", fake, d, "models")))
    with open(path, "r+b") as fh:
        fh.seek(12345)
        fh.write(b"\x00\x01")
    control("one changed byte", lambda: check_pin("bio_dino_252", fake, d, "models"))
    os.remove(path)
    control("file missing (would be downloaded)",
            lambda: check_pin("bio_dino_252", fake, d, "models"))
    shutil.rmtree(d)


def test_real():
    print("4. this machine's cache and weights against the spec (--real)")
    for name, b in BACKBONES.items():
        try:
            got = check_pin(name, b, ROOT, "models")
            check(name, True, got.get("revision", got.get("weights_sha256", ""))[:12])
        except PinError as e:
            check(name, False, str(e))


if __name__ == "__main__":
    test_registry()
    test_hub_pins()
    test_birder_pin()
    if REAL:
        test_real()
    shutil.rmtree(FAKE_CACHE, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)