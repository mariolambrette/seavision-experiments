#!/usr/bin/env python3
"""Checks of the v3 image options in extract/preprocess.py (schedule WP24).

Synthetic images only (smooth texture, blue-green cast, odd and even padding,
small and large crops), so it runs anywhere in seconds. Every check has a
negative control: a deliberately wrong version that must FAIL the same test.

  1  unchanged   with the defaults (no CLAHE, no mirror) every path returns
                 exactly what the pre-v3 code returned (a frozen copy of it
                 is below), bit for bit, for every geometry and size
  2  mirror      the mirror input is the original input flipped left-right,
                 bit for bit, for every geometry, enhancement and size;
                 NaFlex compared after un-patching
  3  padding     letterbox padding is identical with and without CLAHE
  4  CLAHE       matches a direct OpenCV call with the spec's settings; only
                 L* changes (a*, b* within the Lab round trip); parameters are
                 required and honoured
  5  determinism two calls give identical inputs

With --tar, real crops from a shard tar (evenly spaced records) are added to
the synthetic images, so the same checks also run on a real sample.

    python tests/test_preprocess_v3.py
    python tests/test_preprocess_v3.py --tar <shards>/crops/crops-ozfish-000000.tar --n 100
"""
from __future__ import annotations

import argparse
import io
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from extract import preprocess as P  # noqa: E402

import cv2  # noqa: E402

CLAHE = {"clip_limit": 2.0, "tile_grid": [8, 8]}         # spec.yaml values
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258,
                                                    0.27577711)
FIXED_SIZES = (224, 252, 256)
GEOMS = ("letterbox", "distort", "square_m00", "square_m10")
NAFLEX_GEOMS = ("letterbox", "distort", "native")
BUDGET, PATCH = 256, 16

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def control(name, broken_passes):
    """A negative control passes when the broken version FAILS the test."""
    check(f"control: {name}", not broken_passes)


# ------------------------------------------------ frozen pre-v3 code (b39f9ae)
def old_to_tensor(img, size, mean, std):
    img = img.resize((size, size), Image.BICUBIC, reducing_gap=None)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


def old_geometry(img, geometry, mean):
    img = img.convert("RGB")
    if geometry in ("distort", "square_m00", "square_m10", "native"):
        return img
    w, h = img.size
    s = max(w, h)
    fill = tuple(int(round(255 * m)) for m in mean)
    canvas = Image.new("RGB", (s, s), fill)
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def old_preprocess(img, geometry, size, mean, std):
    return old_to_tensor(old_geometry(img, geometry, mean), size, mean, std)


def old_naflex(img, geometry, budget, patch, mean, std):
    img = old_geometry(img, geometry, mean)
    w, h = img.size
    if geometry == "distort":
        h = w = max(h, w)
    th, tw = P.naflex_size(h, w, patch, budget)
    img = img.resize((tw, th), Image.BICUBIC, reducing_gap=None)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    a = torch.from_numpy(a.transpose(2, 0, 1).copy())
    c, H, W = a.shape
    gh, gw = H // patch, W // patch
    p = a.reshape(c, gh, patch, gw, patch).permute(1, 3, 2, 4, 0)
    p = p.reshape(gh * gw, patch * patch * c)
    n = p.shape[0]
    patches = torch.zeros(budget, p.shape[1], dtype=p.dtype)
    patches[:n] = p
    mask = torch.zeros(budget, dtype=torch.int32)
    mask[:n] = 1
    return patches, mask, torch.tensor([gh, gw], dtype=torch.long)


# ------------------------------------------------------------- helpers
def synthetic(w, h, seed):
    """Smooth texture with edges and a blue-green cast, uint8 RGB."""
    rng = np.random.default_rng(seed)
    lo = rng.random((max(2, h // 12), max(2, w // 12), 3)).astype(np.float32)
    base = np.asarray(Image.fromarray((lo * 255).astype(np.uint8)).resize(
        (w, h), Image.BICUBIC), dtype=np.float32) / 255
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 0.15 * np.sin(xx / max(3, w / 9) + yy / max(3, h / 5))[..., None]
    f = 0.35 + 0.4 * base + stripes
    f = np.clip(f * np.array([0.45, 0.85, 0.95]), 0, 1)
    return Image.fromarray((f * 255).round().astype(np.uint8))


# (w, h): odd and even padding, wide and tall, tiny and large, square
SHAPES = [(300, 121), (67, 40), (1024, 500), (121, 90), (80, 201), (150, 150),
          (64, 64), (333, 1000)]
IMAGES = [synthetic(w, h, i) for i, (w, h) in enumerate(SHAPES)]


def real_images(tar_path, n):
    """n evenly spaced records of a shard tar, read by offset."""
    from extract.tar_dataset import IMAGE_EXTS, index_tar
    keys, members, _ = index_tar(tar_path)
    step = max(1, len(keys) // n)
    out = []
    with open(tar_path, "rb") as fh:
        for k in keys[::step][:n]:
            ext = next(e for e in members[k] if e in IMAGE_EXTS)
            off, size = members[k][ext]
            fh.seek(off)
            out.append(Image.open(io.BytesIO(fh.read(size))).convert("RGB"))
    return out


def unpatch(patches, mask, spatial, patch=PATCH):
    gh, gw = (int(v) for v in spatial)
    n = int(mask.sum())
    p = patches[:n].reshape(gh, gw, patch, patch, 3).permute(4, 0, 2, 1, 3)
    return p.reshape(3, gh * patch, gw * patch)


def to_uint8(x, mean=MEAN, std=STD):
    """Normalised [C,H,W] tensor back to uint8 RGB (exact for our inputs)."""
    a = x.numpy().transpose(1, 2, 0) * np.asarray(std, np.float32) + \
        np.asarray(mean, np.float32)
    return np.round(a * 255).astype(np.uint8)


# ----------------------------------------------------------------- tests
def test_unchanged():
    print("1. defaults reproduce the pre-v3 code bit for bit")
    ok = all(torch.equal(P.preprocess(im, g, s, MEAN, STD),
                         old_preprocess(im, g, s, MEAN, STD))
             for im in IMAGES for g in GEOMS for s in FIXED_SIZES)
    check("fixed-size, every geometry and size", ok,
          f"{len(IMAGES) * len(GEOMS) * len(FIXED_SIZES)} inputs")
    ok = all(all(torch.equal(a, b) for a, b in zip(
        P.naflex_inputs(im, g, BUDGET, PATCH, MEAN, STD),
        old_naflex(im, g, BUDGET, PATCH, MEAN, STD)))
        for im in IMAGES for g in NAFLEX_GEOMS)
    check("NaFlex, every geometry", ok)
    ok = all(torch.equal(P.to_tensor(im, 224, MEAN, STD),
                         old_to_tensor(im, 224, MEAN, STD)) for im in IMAGES)
    check("to_tensor unchanged", ok)
    control("CLAHE input equals the pre-v3 input",
            any(torch.equal(P.preprocess(im, "distort", 224, MEAN, STD,
                                         enhancement="clahe", clahe=CLAHE),
                            old_preprocess(im, "distort", 224, MEAN, STD))
                for im in IMAGES))


def test_mirror():
    print("2. mirror = exact left-right flip of the final input")
    ok, n = True, 0
    for im in IMAGES:
        for g in GEOMS:
            for s in FIXED_SIZES:
                for e in P.ENHANCEMENTS:
                    kw = dict(enhancement=e, clahe=CLAHE)
                    a = P.preprocess(im, g, s, MEAN, STD, **kw)
                    b = P.preprocess(im, g, s, MEAN, STD, mirror=True, **kw)
                    ok &= torch.equal(b, torch.flip(a, dims=[-1]))
                    n += 1
    check("fixed-size, every geometry, enhancement and size", ok, f"{n} pairs")
    ok, n = True, 0
    for im in IMAGES:
        for g in NAFLEX_GEOMS:
            for e in P.ENHANCEMENTS:
                kw = dict(enhancement=e, clahe=CLAHE)
                a = P.naflex_inputs(im, g, BUDGET, PATCH, MEAN, STD, **kw)
                b = P.naflex_inputs(im, g, BUDGET, PATCH, MEAN, STD,
                                    mirror=True, **kw)
                ok &= torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
                ok &= torch.equal(unpatch(*b), torch.flip(unpatch(*a), [-1]))
                n += 1
    check("NaFlex (un-patched), every geometry and enhancement", ok,
          f"{n} pairs")
    im = IMAGES[0]
    a = P.preprocess(im, "letterbox", 224, MEAN, STD)
    b = P.preprocess(im, "letterbox", 224, MEAN, STD, mirror=True)
    control("vertical flip accepted as the mirror",
            torch.equal(b, torch.flip(a, dims=[-2])))
    a = P.preprocess(im, "letterbox", 224, MEAN, STD, enhancement="clahe",
                     clahe=CLAHE)
    control("CLAHE on one view only accepted as the mirror",
            torch.equal(b, torch.flip(a, dims=[-1])))
    a = P.naflex_inputs(im, "native", BUDGET, PATCH, MEAN, STD)
    b = P.naflex_inputs(im, "native", BUDGET, PATCH, MEAN, STD, mirror=True)
    control("NaFlex patches equal without un-patching (flip not applied)",
            torch.equal(a[0], b[0]))
    # Why flip last: flipping the crop first is NOT the same input.
    differs = 0
    for im in IMAGES:
        flipped = im.transpose(Image.FLIP_LEFT_RIGHT)
        a = P.preprocess(flipped, "letterbox", 252, MEAN, STD,
                         enhancement="clahe", clahe=CLAHE)
        b = P.preprocess(im, "letterbox", 252, MEAN, STD, mirror=True,
                         enhancement="clahe", clahe=CLAHE)
        differs += not torch.equal(a, b)
    check("flipping the crop first differs from flipping last (why last)",
          differs > 0, f"{differs} of {len(IMAGES)} images differ")


def test_padding():
    print("3. letterbox padding identical with and without CLAHE")
    ok, mixed, padded, n = True, [], 0, 0
    for im in IMAGES:
        w, h = im.size
        for s in FIXED_SIZES:
            pad = P.letterbox_padding(w, h, s, s)
            a = P.preprocess(im, "letterbox", s, MEAN, STD)
            b = P.preprocess(im, "letterbox", s, MEAN, STD,
                             enhancement="clahe", clahe=CLAHE)
            ok &= torch.equal(a[:, pad], b[:, pad])
            if pad.any():
                padded += 1
                fill = np.array([int(round(255 * m)) for m in MEAN])
                ok &= bool((to_uint8(a)[pad] == fill).all())
            n += 1
    check("padding pixels identical, and exactly the fill colour", ok,
          f"{n} inputs, {padded} with padding")
    # The mask itself, against geometry: the padding share must lie between
    # (1 - short/long) minus a thin boundary band and (1 - short/long).
    ok, worst = True, ""
    for im in IMAGES:
        w, h = im.size
        for s in FIXED_SIZES:
            share = P.letterbox_padding(w, h, s, s).mean()
            top = 1 - min(w, h) / max(w, h)
            band = 2 * 8 / s                  # <= 8 px each side lost to mixing
            good = (top - band - 1e-9) <= share <= top + 1e-9
            ok &= good
            if not good:
                worst = f"{w}x{h}@{s}: share {share:.3f}, expected {top - band:.3f}-{top:.3f}"
    check("padding mask matches the geometry (no padding missed, none invented)",
          ok, worst)
    # Exact behaviour: outside pure padding (including pixels that mix crop
    # and padding) the input equals CLAHE with no restore at all; inside it,
    # the input without CLAHE. Observed mixing band: up to 5.8 px a side.
    ok, n_mixed = True, 0
    for im in IMAGES:
        w, h = im.size
        if w == h:
            continue
        for sz in FIXED_SIZES:
            s = max(w, h)
            m = Image.new("F", (s, s), 0.0)
            m.paste(Image.new("F", (w, h), 1.0), ((s - w) // 2, (s - h) // 2))
            mres = np.asarray(m.resize((sz, sz), Image.BICUBIC,
                                       reducing_gap=None))
            pure = mres == 0.0
            n_mixed += int(((mres != 0.0) & (mres < 0.999)).sum())
            canvas = P.apply_geometry(im, "letterbox", MEAN).resize(
                (sz, sz), Image.BICUBIC, reducing_gap=None)
            raw = P.apply_clahe(canvas, CLAHE["clip_limit"],
                                CLAHE["tile_grid"], padding=None)
            raw_t = torch.from_numpy(P._normalise(raw, MEAN, STD)
                                     .transpose(2, 0, 1).copy())
            a = P.preprocess(im, "letterbox", sz, MEAN, STD)
            b = P.preprocess(im, "letterbox", sz, MEAN, STD,
                             enhancement="clahe", clahe=CLAHE)
            ok &= torch.equal(b[:, ~pure], raw_t[:, ~pure])
            ok &= torch.equal(b[:, pure], a[:, pure])
    check("only pure padding is restored; mixed pixels keep CLAHE", ok,
          f"{n_mixed} mixed pixels checked")
    # negative control: CLAHE without the restore changes the padding
    changed = 0
    for im in IMAGES:
        w, h = im.size
        if w == h:
            continue
        pad = P.letterbox_padding(w, h, 224, 224)
        canvas = P.apply_geometry(im, "letterbox", MEAN).resize(
            (224, 224), Image.BICUBIC, reducing_gap=None)
        raw = np.asarray(P.apply_clahe(canvas, CLAHE["clip_limit"],
                                       CLAHE["tile_grid"], padding=None))
        changed += bool((raw[pad] != np.asarray(canvas)[pad]).any())
    control("CLAHE without the restore leaves padding unchanged", changed == 0)
    control("wrong-sized padding mask accepted",
            _raises(lambda: P.apply_clahe(canvas, 2.0, (8, 8),
                                          padding=np.zeros((10, 10), bool))) is False)


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def test_clahe():
    print("4. CLAHE settings honoured; only L* changes")

    def reference(rgb, clip, grid):
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[..., 0] = cv2.createCLAHE(clip, tuple(grid)).apply(
            np.ascontiguousarray(lab[..., 0]))
        return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    ok = True
    for im in IMAGES:
        for s in FIXED_SIZES:
            r = np.asarray(im.convert("RGB").resize((s, s), Image.BICUBIC,
                                                    reducing_gap=None))
            want = reference(r, 2.0, (8, 8))
            got = to_uint8(P.preprocess(im, "distort", s, MEAN, STD,
                                        enhancement="clahe", clahe=CLAHE))
            ok &= np.array_equal(got, want)
    check("equals a direct OpenCV call (clip 2.0, 8 x 8, L* of 8-bit Lab)", ok)
    r = np.asarray(IMAGES[0].convert("RGB").resize((224, 224), Image.BICUBIC,
                                                   reducing_gap=None))
    got = to_uint8(P.preprocess(IMAGES[0], "distort", 224, MEAN, STD,
                                enhancement="clahe", clahe=CLAHE))
    control("clip 4.0 gives the same output as clip 2.0",
            np.array_equal(got, reference(r, 4.0, (8, 8))))
    control("4 x 4 tiles give the same output as 8 x 8",
            np.array_equal(got, reference(r, 2.0, (4, 4))))

    def lab_change(before, after):
        la = cv2.cvtColor(before, cv2.COLOR_RGB2LAB).astype(float)
        lb = cv2.cvtColor(after, cv2.COLOR_RGB2LAB).astype(float)
        return [float(np.abs(la[..., c] - lb[..., c]).mean()) for c in range(3)]

    dl, da, db = lab_change(r, got)
    check("L* changes; a* and b* only by the Lab round trip",
          dl > 2.0 and da < 1.0 and db < 1.0,
          f"mean |dL*| {dl:.2f}, |da*| {da:.2f}, |db*| {db:.2f}")
    rgb_clahe = np.stack([cv2.createCLAHE(2.0, (8, 8)).apply(
        np.ascontiguousarray(r[..., c])) for c in range(3)], -1)
    _, da2, db2 = lab_change(r, rgb_clahe)
    control("per-channel RGB CLAHE passes the colour check",
            da2 < 1.0 and db2 < 1.0)
    check("CLAHE without its settings raises",
          _raises(lambda: P.preprocess(IMAGES[0], "distort", 224, MEAN, STD,
                                       enhancement="clahe")))
    check("unknown enhancement raises",
          _raises(lambda: P.preprocess(IMAGES[0], "distort", 224, MEAN, STD,
                                       enhancement="clahe2", clahe=CLAHE)))
    check("native rejected for fixed-size models",
          _raises(lambda: P.preprocess(IMAGES[0], "native", 224, MEAN, STD,
                                       enhancement="clahe", clahe=CLAHE)))
    # NaFlex letterbox: the padding mask is built at the NaFlex size
    im = IMAGES[0]
    a = P.naflex_inputs(im, "letterbox", BUDGET, PATCH, MEAN, STD)
    b = P.naflex_inputs(im, "letterbox", BUDGET, PATCH, MEAN, STD,
                        enhancement="clahe", clahe=CLAHE)
    ua, ub = unpatch(*a), unpatch(*b)
    pad = P.letterbox_padding(*im.size, ua.shape[2], ua.shape[1])
    check("NaFlex letterbox: padding identical with and without CLAHE",
          torch.equal(ua[:, pad], ub[:, pad]) and not torch.equal(ua, ub))


def test_determinism():
    print("5. determinism")
    ok = all(torch.equal(P.preprocess(im, g, 252, MEAN, STD, mirror=True,
                                      enhancement="clahe", clahe=CLAHE),
                         P.preprocess(im, g, 252, MEAN, STD, mirror=True,
                                      enhancement="clahe", clahe=CLAHE))
             for im in IMAGES for g in GEOMS)
    check("repeated calls identical", ok)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", help="a shard tar; adds real crops to the checks")
    ap.add_argument("--n", type=int, default=100, help="records from --tar")
    args = ap.parse_args()
    print(f"OpenCV {cv2.__version__}, numpy {np.__version__}, torch "
          f"{torch.__version__}, Pillow {Image.__version__}")
    if args.tar:
        real = real_images(args.tar, args.n)
        IMAGES.extend(real)
        print(f"{len(real)} real crops from {os.path.basename(args.tar)} "
              f"added to {len(SHAPES)} synthetic images")
    test_unchanged()
    test_mirror()
    test_padding()
    test_clahe()
    test_determinism()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
