#!/usr/bin/env python3
"""Test of the v3 verifier (experiments/v3_extract/verify.py and
extract/verify_extraction.py; schedule WP24).

Builds one output tree with the real entry script (fake OzFish shards,
random-weight Bio-DINO on the CPU, as tests/test_extract_v3.py), then:

  1  clean     the verifier passes it; refuses it as test output without
               --allow-test; the inputs check passes on the real code
  2  controls  21 corruptions, each on a fresh copy of the tree; the verifier
               must report each one, with the right message
  3  reembed   in-process with one random-weight model: whole batches
               re-embed identically; rows swapped inside a stored array, or the
               wrong option, are caught

    python tests/test_verify_v3.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import test_extract_v3 as E  # noqa: E402  (fake shards, configs, run helper)

VERIFY = os.path.join(ROOT, "experiments", "v3_extract", "verify.py")
FAILS = []
NAME = "bio_dino_252"


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def verify(rp, root, *extra, allow_test=True, backbone=True):
    cmd = [sys.executable, VERIFY, "--run-config", rp, "--root", root, *extra]
    if backbone:
        cmd += ["--backbone", NAME]
    if allow_test:
        cmd.append("--allow-test")
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def resha(folder, fname):
    """Update done.json's sha256 for `fname`, so a check other than the hash
    check has to find the fault."""
    from extract.provenance import sha256_file
    p = os.path.join(folder, "done.json")
    rec = json.load(open(p))
    rec["sha256"][fname] = sha256_file(os.path.join(folder, fname))
    json.dump(rec, open(p, "w"), indent=1)


def edit_json(path, fn):
    d = json.load(open(path))
    fn(d)
    json.dump(d, open(path, "w"), indent=1)


def main():
    tmp = tempfile.mkdtemp(prefix="v3_verify_test_")
    shards = os.path.join(tmp, "shards")
    E.make_shards(shards)
    spec, rp = E.make_config(tmp, shards)
    print("building one output tree (random-weight Bio-DINO, CPU) ...", flush=True)
    r = E.run(rp, "--backbone", NAME)
    if r.returncode:
        print(r.stderr[-1500:])
        sys.exit("could not build the test tree")
    tree = os.path.join(tmp, "embeddings", "v3_test")
    b = spec["backbones"][NAME]
    base_rel = os.path.join(NAME, b["size_label"])

    print("1. a clean tree")
    r = verify(rp, tree)
    check("verifier passes the clean tree", r.returncode == 0 and "ALL CLEAN" in r.stdout,
          r.stdout[-600:] if r.returncode else "")
    r = verify(rp, tree, allow_test=False)
    check("control: test output refused without --allow-test",
          r.returncode != 0 and "test run" in r.stdout)
    r = verify(rp, tree, "--inputs", "6")
    check("inputs check passes on real code (mirror, padding)",
          r.returncode == 0 and "ALL CLEAN" in r.stdout, r.stdout[-600:] if r.returncode else "")

    print("2. corruptions (each on a fresh copy; each must be reported)")
    tar1 = "crops-ozfish-000001"

    def F(g="letterbox", o="none-orig", s="crops", t=tar1):
        return os.path.join(base_rel, g, o, s, t)

    def M(g="letterbox", o="none-orig"):
        return os.path.join(base_rel, g, o, "run_manifest.json")

    def npy_edit(rel, arr, fn, update_sha=True):
        def go(root):
            d = os.path.join(root, rel)
            a = np.load(os.path.join(d, f"{arr}.npy"))
            a = fn(a)
            np.save(os.path.join(d, f"{arr}.npy"), a)
            if update_sha:
                resha(d, f"{arr}.npy")
        return go

    def keys_swap(root):
        d = os.path.join(root, F())
        k = open(os.path.join(d, "keys.txt")).read().split("\n")
        k[0], k[1] = k[1], k[0]
        open(os.path.join(d, "keys.txt"), "w").write("\n".join(k))
        resha(d, "keys.txt")

    def nan(a):
        a = a.copy(); a[0, 0] = np.nan; return a

    def zero_row(a):
        a = a.copy(); a[1] = 0; return a

    def copy_final(root):
        src = os.path.join(root, F(o="none-orig"), "final.npy")
        dst = os.path.join(root, F(o="clahe-orig"))
        shutil.copy(src, os.path.join(dst, "final.npy"))
        resha(dst, "final.npy")

    def other_spec(root):
        return None          # handled below (needs its own run config)

    tar_path = os.path.join(shards, "crops", f"{tar1}.tar")
    controls = [
        ("a tar folder missing", lambda R: shutil.rmtree(os.path.join(R, F())), "not extracted"),
        ("an interrupted .part left", lambda R: os.rename(os.path.join(R, F()),
                                                          os.path.join(R, F()) + ".part"),
         "interrupted folders"),
        ("a stray folder", lambda R: os.makedirs(os.path.join(R, F(t="crops-ozfish-000099"))),
         "unexpected folders"),
        ("keys reordered (hash updated)", keys_swap, "keys.txt differs from the tar"),
        ("an array missing", lambda R: os.remove(os.path.join(R, F(), "patch_mean@11.npy")),
         "arrays"),
        ("float32 instead of float16 (hash updated)",
         npy_edit(F(), "final", lambda a: a.astype(np.float32)), "float32"),
        ("an array changed (hash not updated)",
         npy_edit(F(), "cls@13", lambda a: a * 1.5, update_sha=False), "sha256 does not match"),
        ("a NaN (hash updated)", npy_edit(F(), "cls@14", nan), "non-finite"),
        ("an all-zero row (hash updated)", npy_edit(F(), "patch_mean@16", zero_row), "all-zero rows"),
        ("rows missing from one array (hash updated)",
         npy_edit(F(), "cls@16", lambda a: a[:-1]), "rows"),
        ("self-check failed", lambda R: edit_json(os.path.join(R, F(), "done.json"),
                                                  lambda d: d["self_check"].update(ok=False)),
         "self-check"),
        ("done.json option disagrees with its folder",
         lambda R: edit_json(os.path.join(R, F(o="clahe-orig"), "done.json"),
                             lambda d: d["options"].update(enhancement="none")),
         "options"),
        ("two option folders hold the same final array", copy_final, "identical final arrays"),
        ("manifest for another spec", lambda R: edit_json(os.path.join(R, M()),
                                                          lambda d: d.update(spec_sha256="0" * 64)),
         "spec sha256"),
        ("manifest blocks differ from the spec",
         lambda R: edit_json(os.path.join(R, M()),
                             lambda d: d["readouts"].update(blocks=[11, 13, 14, 15])), "readouts"),
        ("manifest pins differ from the spec",
         lambda R: edit_json(os.path.join(R, M()),
                             lambda d: d.update(pins={"weights_sha256": "0" * 64})),
         "weights sha256"),
        ("library versions differ between runs",
         lambda R: edit_json(os.path.join(R, M(g="distort", o="clahe-mirror")),
                             lambda d: d["versions"].update(torch="0.0")),
         "library versions differ"),
        ("manifest missing", lambda R: os.remove(os.path.join(R, M(g="square_m00"))),
         "run_manifest.json missing"),
        ("stray entry in the version folder (full check)",
         lambda R: os.makedirs(os.path.join(R, "mystery_backbone")), "unexpected entries"),
    ]
    for label, corrupt, needle in controls:
        R = os.path.join(tmp, "copy")
        shutil.rmtree(R, ignore_errors=True)
        shutil.copytree(tree, R)
        corrupt(R)
        full = label.endswith("(full check)")
        r = verify(rp, R, backbone=not full)
        ok = r.returncode != 0 and needle in r.stdout
        check(f"control: {label}", ok, "" if ok else r.stdout[-500:])

    # tar modified since extraction (shared shard: restore afterwards)
    st = os.stat(tar_path)
    os.utime(tar_path, (st.st_atime, st.st_mtime + 100))
    r = verify(rp, tree)
    os.utime(tar_path, (st.st_atime, st.st_mtime))
    check("control: a shard tar modified since extraction",
          r.returncode != 0 and "tar modified" in r.stdout)
    # the spec changed since extraction
    os.makedirs(os.path.join(tmp, "spec2"))
    _, rp2 = E.make_config(os.path.join(tmp, "spec2"), shards,
                           lambda s: s.update(decided="2026-12-02"))
    r = verify(rp2, tree)
    check("control: the spec changed since extraction",
          r.returncode != 0 and "is not the current spec's" in r.stdout)
    # the spec's record count disagrees with what was extracted
    os.makedirs(os.path.join(tmp, "spec3"))
    _, rp3 = E.make_config(os.path.join(tmp, "spec3"), shards,
                           lambda s: s["records"]["expected_records"].update({"crops": 999}))
    r = verify(rp3, tree)
    check("control: row totals differ from the spec's records",
          r.returncode != 0 and "spec expects 999" in r.stdout)
    check("clean tree still passes after the controls", verify(rp, tree).returncode == 0)

    print("3. re-embedding (in-process, one random-weight model)")
    import torch
    from extract.backbones import REGISTRY
    from extract.readout_spec import check_v3_backbone, select_v3
    from extract.tar_extract import extract_tar
    from extract.verify_extraction import option_dict, reembed_tar
    dev = torch.device("cpu")
    torch.manual_seed(0)
    ad = REGISTRY[NAME]().load(dev, b["size"], no_weights=True)
    ro = check_v3_backbone(ad, NAME, b, [tuple(f) for f in spec["readouts"]["fractions"]])
    select = lambda r: select_v3(r, ro["arrays"], ro["final_source"])  # noqa: E731
    git = {"commit": "test", "dirty": True}
    out = {}
    for o in ("none-orig", "clahe-mirror"):
        out[o] = os.path.join(tmp, "reembed", o)
        os.makedirs(os.path.dirname(out[o]), exist_ok=True)
        extract_tar(ad, tar_path, out[o], geometry="letterbox", size=b["size"],
                    select=select, batch_size=2, num_workers=0, dev=dev, git=git,
                    options=option_dict(spec, o))
    res = reembed_tar(ad, select, tar_path, out["none-orig"], "letterbox", b["size"],
                      option_dict(spec, "none-orig"), 2, [0, 1, 2], dev)
    check("every batch re-embeds identically", all(x["identical"] and x["ok"] for x in res),
          f"{len(res)} batches")
    res = reembed_tar(ad, select, tar_path, out["clahe-mirror"], "letterbox", b["size"],
                      option_dict(spec, "clahe-mirror"), 2, [1], dev)
    check("an option with CLAHE and mirror re-embeds identically", all(x["identical"] for x in res))
    res = reembed_tar(ad, select, tar_path, out["none-orig"], "letterbox", b["size"],
                      option_dict(spec, "clahe-mirror"), 2, [0], dev)
    check("control: the wrong option is caught", not any(x["ok"] for x in res))
    # Rows out of order move together in every array. (With random weights
    # and LayerScale, `final` barely depends on the image, so the patch means
    # are what tell rows apart here; real weights separate every array.)
    for fn in os.listdir(out["none-orig"]):
        if fn.endswith(".npy"):
            f = os.path.join(out["none-orig"], fn)
            a = np.load(f)
            a[[0, 1]] = a[[1, 0]]
            np.save(f, a)
    res = reembed_tar(ad, select, tar_path, out["none-orig"], "letterbox", b["size"],
                      option_dict(spec, "none-orig"), 2, [0, 1], dev)
    check("control: two rows swapped inside a batch are caught",
          not res[0]["ok"] and res[1]["ok"],
          f"batch 0 max rel {res[0]['max_rel_diff']:.1e}, batch 1 {res[1]['max_rel_diff']:.1e}")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())