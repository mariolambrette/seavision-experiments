"""Geometry, resize and colour normalisation -- shared by every backbone.

The order is fixed and is the lesson of the first embedding experiment:
our geometry first, then a direct resize to the model's input size, then the
model's own colour statistics. The models' bundled preprocessing is never
used: it centre-crops, which would cut letterbox padding off and quietly turn
letterbox into something close to square expansion.

Geometries (a geometry names a shard set plus what is done to its image):
  letterbox   crops set; pad the short side to a square with the model's own
              mean colour, so the padding normalises to zero and carries no
              signal
  distort     crops set; stretch to a square (keeps everything, distorts shape)
  square_m00  square-m00 set; already square, resize only
  square_m10  square-m10 set; already square, resize only
  native      crops set; the crop exactly as cut, aspect ratio kept. Only for
              NaFlex models (SigLIP 2), which take each image at its own
              aspect ratio; a fixed-size model cannot accept it.

NaFlex inputs (SigLIP 2): instead of one square size, the model takes a patch
budget. Each image is resized, keeping its aspect ratio, to the largest
multiple-of-16 size whose patch count fits the budget, cut into patches, and
padded to the budget with a mask. The sizing rule is a frozen copy of the
transformers implementation (below), and the resize is our own, the same
antialiased bicubic every backbone gets -- so the pixels cannot change with a
library upgrade between the WP8 sweep and WP9.

v3 image options (WP24; experiments/v3_extract/spec.yaml, committed ef3dbc9
before this code). The full order is

    geometry -> resize -> CLAHE -> colour statistics -> mirror
                          (option)                     (option)

  enhancement "none" | "clahe"   CLAHE on the L* channel of 8-bit Lab
              (OpenCV), on the image as RESIZED for the model, so every crop
              gets the same tiles and the same effective clip limit whatever
              its own size. Its parameters come from the spec and must be
              passed explicitly: there are no defaults here. For letterbox,
              pure padding pixels are restored to their pre-CLAHE values
              afterwards (see letterbox_padding), so padding still normalises
              to zero.
  mirror      False | True   an exact left-right flip of the final model
              input (after normalisation; for NaFlex, before the image is cut
              into patches). Flipping last means the two views differ only by
              the flip: OpenCV's CLAHE is not mirror-symmetric, and letterbox
              centring puts an odd padding pixel on the right in both views.

With the defaults (enhancement "none", mirror False) every function returns
exactly what it returned before v3 (tests/test_preprocess_v3.py checks this
bit for bit against a frozen copy of the previous code).
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

SHARD_SET = {"letterbox": "crops", "distort": "crops",
             "square_m00": "square-m00", "square_m10": "square-m10",
             "native": "crops"}
RESAMPLE = Image.BICUBIC
ENHANCEMENTS = ("none", "clahe")


def apply_geometry(img: Image.Image, geometry: str, mean) -> Image.Image:
    img = img.convert("RGB")
    if geometry in ("distort", "square_m00", "square_m10", "native"):
        return img
    if geometry == "letterbox":
        w, h = img.size
        s = max(w, h)
        fill = tuple(int(round(255 * m)) for m in mean)
        canvas = Image.new("RGB", (s, s), fill)
        canvas.paste(img, ((s - w) // 2, (s - h) // 2))
        return canvas
    raise ValueError(f"unknown geometry {geometry!r}")


def _normalise(img, mean, std):
    a = np.asarray(img, dtype=np.float32) / 255.0
    return (a - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)


def to_tensor(img: Image.Image, size: int, mean, std) -> torch.Tensor:
    """Direct resize to size x size (antialiased bicubic), then normalise."""
    img = img.resize((size, size), RESAMPLE, reducing_gap=None)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return torch.from_numpy(a.transpose(2, 0, 1).copy())


# ------------------------------------------------------------ v3 options
_CLAHE = {}


def _clahe(clip_limit: float, tile_grid) -> "cv2.CLAHE": # type: ignore
    """One OpenCV CLAHE object per parameter set and process (DataLoader
    workers are processes). OpenCV's own threads are turned off: the workers
    already use every core, and CLAHE's output does not depend on them."""
    import cv2
    key = (float(clip_limit), tuple(int(t) for t in tile_grid))
    if key not in _CLAHE:
        cv2.setNumThreads(1)
        # tileGridSize is (columns, rows); the spec's grid is square
        _CLAHE[key] = cv2.createCLAHE(clipLimit=key[0], tileGridSize=key[1])
    return _CLAHE[key]


def letterbox_padding(w: int, h: int, out_w: int, out_h: int) -> np.ndarray:
    """Which pixels of a resized letterbox canvas are pure padding.

    The crop (w x h) sits on an s x s canvas, s = max(w, h), exactly as in
    apply_geometry. A 0/1 float mask of that canvas (1 = crop) is resized
    with the same resampler to (out_w, out_h); a pixel is padding only where
    the result is exactly 0, i.e. no crop pixel contributed to it. Pixels that
    mix crop and padding (including where bicubic overshoot takes the mask
    slightly below 0) are not padding. Returns a bool array [out_h, out_w].
    """
    s = max(w, h)
    m = Image.new("F", (s, s), 0.0)
    m.paste(Image.new("F", (w, h), 1.0), ((s - w) // 2, (s - h) // 2))
    m = m.resize((out_w, out_h), RESAMPLE, reducing_gap=None)
    return np.asarray(m) == 0.0


def apply_clahe(img: Image.Image, clip_limit: float, tile_grid,
                padding: np.ndarray | None = None) -> Image.Image:
    """CLAHE on the L* channel of 8-bit Lab; a* and b* untouched.

    `img` is the RESIZED model input (RGB). Where `padding` is True the
    pre-CLAHE pixel is put back, so letterbox padding is identical with and
    without CLAHE."""
    import cv2
    a = np.asarray(img.convert("RGB"))
    lab = cv2.cvtColor(a, cv2.COLOR_RGB2LAB)           # PIL images are RGB
    lab[..., 0] = _clahe(clip_limit, tile_grid).apply(
        np.ascontiguousarray(lab[..., 0]))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if padding is not None:
        if padding.shape != out.shape[:2]:
            raise ValueError(f"padding mask {padding.shape} does not match "
                             f"image {out.shape[:2]}")
        out[padding] = a[padding]
    return Image.fromarray(out)


def _enhance(img: Image.Image, enhancement: str, clahe, geometry: str,
             crop_wh) -> Image.Image:
    """Apply the enhancement option to the resized image."""
    if enhancement == "none":
        return img
    if enhancement != "clahe":
        raise ValueError(f"unknown enhancement {enhancement!r}; "
                         f"expected one of {ENHANCEMENTS}")
    if not clahe or "clip_limit" not in clahe or "tile_grid" not in clahe:
        raise ValueError("enhancement 'clahe' needs clahe={'clip_limit': ..., "
                         "'tile_grid': ...} from the spec; there are no "
                         "defaults")
    pad = None
    if geometry == "letterbox":
        pad = letterbox_padding(*crop_wh, *img.size)
    return apply_clahe(img, clahe["clip_limit"], clahe["tile_grid"], pad)


def _mirror(x: torch.Tensor, mirror: bool) -> torch.Tensor:
    """Left-right flip of a [C, H, W] tensor (the last axis is width)."""
    return torch.flip(x, dims=[-1]) if mirror else x


def preprocess(img: Image.Image, geometry: str, size: int, mean, std,
               enhancement: str = "none", mirror: bool = False,
               clahe: dict | None = None):
    if geometry == "native":
        raise ValueError("geometry 'native' is for NaFlex models only")
    if enhancement == "none" and not mirror:
        # The pre-v3 path, unchanged.
        return to_tensor(apply_geometry(img, geometry, mean), size, mean, std)
    crop_wh = img.size
    img = apply_geometry(img, geometry, mean)
    img = img.resize((size, size), RESAMPLE, reducing_gap=None)
    img = _enhance(img, enhancement, clahe, geometry, crop_wh)
    x = torch.from_numpy(_normalise(img, mean, std).transpose(2, 0, 1).copy())
    return _mirror(x, mirror)


# ---------------------------------------------------------------- NaFlex
def naflex_size(h: int, w: int, patch: int, budget: int,
                eps: float = 1e-5) -> tuple[int, int]:
    """Frozen copy of transformers' get_image_size_for_max_num_patches
    (transformers 5.x, models/siglip2/image_processing_siglip2.py): the
    largest aspect-preserving size, each side a multiple of `patch` and at
    least one patch, whose patch count fits `budget`."""
    import math

    def scaled(scale, size):
        s = math.ceil(size * scale / patch) * patch
        return int(max(patch, s))

    lo, hi = eps / 10, 100.0
    while hi - lo >= eps:
        mid = (lo + hi) / 2
        if (scaled(mid, h) / patch) * (scaled(mid, w) / patch) <= budget:
            lo = mid
        else:
            hi = mid
    return scaled(lo, h), scaled(lo, w)


def naflex_inputs(img: Image.Image, geometry: str, budget: int, patch: int,
                  mean, std, enhancement: str = "none", mirror: bool = False,
                  clahe: dict | None = None):
    """-> (patches [budget, patch*patch*3], mask [budget], spatial [2]).
    Patch vector order matches transformers' convert_image_to_patches:
    (row-in-patch, col-in-patch, channel). The v3 options sit after the
    resize (CLAHE) and before the patching (mirror)."""
    crop_wh = img.size
    img = apply_geometry(img, geometry, mean)
    w, h = img.size
    if geometry == "distort":
        # For fixed-size models the stretch happens in the final square
        # resize; NaFlex never resizes to a square, so without this
        # "distort" would silently equal "native". Size it as a square
        # instead, and the single resize below does the stretch.
        h = w = max(h, w)
    th, tw = naflex_size(h, w, patch, budget)
    img = img.resize((tw, th), RESAMPLE, reducing_gap=None)
    img = _enhance(img, enhancement, clahe, geometry, crop_wh)
    a = torch.from_numpy(_normalise(img, mean, std).transpose(2, 0, 1).copy())
    a = _mirror(a, mirror)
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
