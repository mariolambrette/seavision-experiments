"""Extract one shard tar, for one image option, into one folder.

Core function for v3 onwards (schedule WP24). It follows the WP9 pattern
(extract/run_wp9.py, unchanged at the `wp10-complete` tag) so the proven
behaviour carries over:

  * the output is written to `<out_dir>.part` and renamed to `<out_dir>`
    only after done.json is written, so a folder exists under its final name
    only when it is complete;
  * the adapter's self-check runs on the first batch of EVERY tar and stops
    the run if it fails;
  * rows follow the tar's sorted key order, written to keys.txt;
  * arrays are stored float16, unnormalised, with the sha256 of every file in
    done.json;
  * any non-finite value, all-zero row or missing row stops the run.

What is new: the image option (enhancement, mirror, CLAHE settings) is passed
to the dataset, and which arrays are kept is a `select` callable, so the
caller decides the naming (v3: `cls@15`, ..., `final`).
"""
from __future__ import annotations

import datetime
import json
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .provenance import sha256_file
from .tar_dataset import TarDataset, index_tar


def extract_tar(adapter, tar_path, out_dir, *, geometry, size, select,
                batch_size, num_workers, dev, git, options=None,
                only_keys=None, extra=None):
    """Extract `tar_path` into `out_dir` (which must not exist). Returns the
    done.json record. `select(readout) -> {name: tensor [B, d]}`.
    `options` are the v3 image options; `only_keys` is for tests."""
    if os.path.exists(out_dir):
        raise FileExistsError(out_dir)
    t0 = time.time()
    keys, members, no_image = index_tar(tar_path)
    if only_keys is not None:
        want = set(only_keys)
        keys = [k for k in keys if k in want]
    if not keys:
        raise RuntimeError(f"{tar_path}: no records")
    part = out_dir + ".part"
    os.makedirs(part)
    ds = TarDataset(tar_path, keys, members, geometry, size, adapter.mean,
                    adapter.std, input_mode=adapter.input_mode,
                    patch_size=adapter.patch_size, options=options)
    dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers,
                    shuffle=False, pin_memory=dev.type == "cuda",
                    persistent_workers=False)
    amp = torch.autocast(dev.type, dtype=torch.float16) \
        if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    arrs, check, nonfinite, done = {}, None, 0, 0
    for idx, *x in dl:
        x = [t.to(dev, non_blocking=True) for t in x]
        with amp:
            if check is None:
                check = adapter.self_check(*x)
                if not check.get("ok", True):
                    raise RuntimeError(f"{tar_path}: self-check failed {check}")
            r = adapter.forward(*x)
        lo, hi = int(idx[0]), int(idx[-1]) + 1
        if hi - lo != len(idx) or lo != done:
            raise RuntimeError("batch indices not contiguous")
        for n, t in select(r).items():
            a = t.float().cpu().numpy()
            nonfinite += int((~np.isfinite(a)).sum())
            if n not in arrs:
                arrs[n] = np.empty((len(keys), a.shape[1]), np.float16)
            arrs[n][lo:hi] = a
        done = hi
    if done != len(keys):
        raise RuntimeError(f"{tar_path}: wrote {done} of {len(keys)} rows")
    if nonfinite:
        raise RuntimeError(f"{tar_path}: {nonfinite} non-finite values")
    zero = {n: int((~a.any(axis=1)).sum()) for n, a in arrs.items()}
    if any(zero.values()):
        raise RuntimeError(f"{tar_path}: all-zero rows {zero}")
    for n, a in arrs.items():
        np.save(os.path.join(part, f"{n}.npy"), a)
    with open(os.path.join(part, "keys.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(keys) + "\n")
    st = os.stat(tar_path)
    secs = time.time() - t0
    rec = {"tar": os.path.basename(tar_path), "tar_bytes": st.st_size,
           "tar_mtime": st.st_mtime, "subset": only_keys is not None,
           "rows": len(keys), "keys_without_image": no_image,
           "geometry": geometry, "size": size,
           "options": dict(options or {}),
           "arrays": {n: list(a.shape) for n, a in arrs.items()},
           "sha256": {f"{n}.npy": sha256_file(os.path.join(part, f"{n}.npy"))
                      for n in arrs} | {"keys.txt": sha256_file(
                          os.path.join(part, "keys.txt"))},
           "dtype": "float16", "normalised": False,
           "self_check": check, "nonfinite": nonfinite,
           "seconds": round(secs, 1),
           "images_per_s": round(len(keys) / max(secs, 1e-9), 1),
           "git_commit": git["commit"], "git_dirty": git["dirty"],
           "finished": datetime.datetime.now().isoformat(timespec="seconds")}
    rec.update(extra or {})
    with open(os.path.join(part, "done.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(part, out_dir)                    # complete only from here
    return rec