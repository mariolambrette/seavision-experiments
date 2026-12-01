#!/usr/bin/env python3
"""End-to-end test of the v3 extraction (experiments/v3_extract/run.py).

Builds fake OzFish shards (crops in two tars, square-m00 and square-m10 in
one each, plus a FishWIO tar that must be ignored), a test spec pinned to
them and a test run config, then runs the real entry script with
random-init models on the CPU (--no-weights, so it writes to v3_test):
Bio-DINO 252 over every geometry and option, and SigLIP 2's NaFlex path on
two geometries. Checks:

  1  layout     every <geometry>/<enhancement>-<view>/<set>/<tar> folder,
                complete (done.json), no .part left; nothing in the real tree
  2  arrays     the spec's arrays, float16, right shape, hashes as recorded,
                keys identical across a geometry's four options; options
                change the embeddings; manifests record spec hash and blocks
  3  dataset    the dataset hands the model exactly preprocess(..., options)
  4  resume     a rerun skips everything and changes nothing; an interrupted
                tar (.part) is redone
  5  refusals   (negative controls) changed shards, a wrong tar count, a spec
                the code does not implement, a resumed run with a changed spec,
                a folder without done.json, the wrong working folder: each
                must stop the run, before any output is written

    python tests/test_extract_v3.py
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = os.path.join(ROOT, "experiments", "v3_extract", "run.py")
sys.path.insert(0, ROOT)
FAILS = []
N_CROPS = (7, 5)                       # records in crops tars 0 and 1


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def make_shards(d):
    rng = np.random.default_rng(3)
    keys = [f"ozfish_{i:05d}" for i in range(sum(N_CROPS))]

    def img(i):
        w, h = int(rng.integers(64, 400)), int(rng.integers(64, 400))
        a = (rng.random((h // 8 + 2, w // 8 + 2, 3)) * 255).astype(np.uint8)
        b = io.BytesIO()
        Image.fromarray(a).resize((w, h), Image.BICUBIC).save(b, "JPEG", quality=92)
        return b.getvalue()

    def write(path, ks):
        with tarfile.open(path, "w") as tf:
            for k in ks:
                for name, data in ((f"{k}.jpg", img(k)),
                                   (f"{k}.json", json.dumps({"key": k}).encode())):
                    ti = tarfile.TarInfo(name)
                    ti.size = len(data)
                    tf.addfile(ti, io.BytesIO(data))

    layout = {"crops": [keys[:N_CROPS[0]], keys[N_CROPS[0]:]],
              "square-m00": [keys], "square-m10": [keys]}
    for s, parts in layout.items():
        os.makedirs(os.path.join(d, s))
        for i, ks in enumerate(parts):
            write(os.path.join(d, s, f"{s}-ozfish-{i:06d}.tar"), ks)
        with open(os.path.join(d, s, "build_manifest.json"), "w") as fh:
            json.dump({"set": s, "fake": True}, fh)
    write(os.path.join(d, "crops", "crops-fishwio-000000.tar"), ["fishwio_x"])
    return keys


def make_config(tmp, shards, edit=None):
    with open(os.path.join(ROOT, "experiments", "v3_extract", "spec.yaml"),
              encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    n = sum(N_CROPS)
    spec["records"]["expected_records"] = {s: n for s in spec["records"]["sets"]}
    spec["records"]["expected_tars"] = {"crops": 2, "square-m00": 1, "square-m10": 1}
    spec["records"]["shard_build_manifest_sha256"] = {
        s: sha(os.path.join(shards, s, "build_manifest.json")).upper()
        for s in spec["records"]["sets"]}
    if edit:
        edit(spec)
    sp = os.path.join(tmp, "spec_test.yaml")
    with open(sp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(spec, fh, sort_keys=False)
    rp = os.path.join(tmp, "run_test.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump({"spec": sp, "shards": shards,
                        "embeddings": os.path.join(tmp, "embeddings"),
                        "birder_models_dir": "models", "hf_hub_offline": True,
                        "num_workers": 0, "concurrent_runs": 1,
                        "batch_size": 4, "device": "cpu"}, fh)
    return spec, rp


def run(rp, *extra, cwd=ROOT):
    cmd = [sys.executable, RUN, "--run-config", rp, "--device", "cpu",
           "--no-weights", "--allow-dirty", *extra]
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


def tree(base):
    out = {}
    for dp, _, fs in os.walk(base):
        for f in fs:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, base)] = (os.path.getmtime(p), sha(p))
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="v3_extract_test_")
    shards = os.path.join(tmp, "shards")
    keys = make_shards(shards)
    spec, rp = make_config(tmp, shards)
    test_root = os.path.join(tmp, "embeddings", "v3_test")
    real_root = os.path.join(tmp, "embeddings", "v3")

    print("1. Bio-DINO 252, every geometry and option (random weights, CPU)")
    r = run(rp, "--backbone", "bio_dino_252")
    check("run finishes", r.returncode == 0, (r.stderr or r.stdout)[-400:]
          if r.returncode else "")
    b = spec["backbones"]["bio_dino_252"]
    opts = [f"{e}-{v}" for e in ("none", "clahe") for v in ("orig", "mirror")]
    base = os.path.join(test_root, "bio_dino_252", b["size_label"])
    expect = []
    for g in b["geometries"]:
        s = spec["geometry_sets"][g]
        n_tars = spec["records"]["expected_tars"][s]
        for o in opts:
            for i in range(n_tars):
                expect.append(os.path.join(base, g, o, s, f"{s}-ozfish-{i:06d}"))
    missing = [e for e in expect if not os.path.exists(os.path.join(e, "done.json"))]
    check("every folder complete", not missing, f"{len(expect)} folders"
          + (f"; missing {missing[:2]}" if missing else ""))
    parts = [dp for dp, _, _ in os.walk(test_root) if dp.endswith(".part")]
    check("no .part left", not parts)
    check("nothing written to the real tree (test run)", not os.path.exists(real_root))
    fishwio = [dp for dp, _, _ in os.walk(test_root) if "fishwio" in dp]
    check("FishWIO tar ignored", not fishwio)

    print("2. arrays, keys, manifests")
    ok_arr, ok_hash, ok_keys = True, True, True
    for g in b["geometries"]:
        s = spec["geometry_sets"][g]
        for i in range(spec["records"]["expected_tars"][s]):
            kk = None
            for o in opts:
                d = os.path.join(base, g, o, s, f"{s}-ozfish-{i:06d}")
                rec = json.load(open(os.path.join(d, "done.json")))
                ks = open(os.path.join(d, "keys.txt")).read().split()
                kk = ks if kk is None else kk
                ok_keys &= ks == kk
                files = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy"))
                ok_arr &= files == sorted(b["arrays"])
                for a in b["arrays"]:
                    x = np.load(os.path.join(d, f"{a}.npy"))
                    ok_arr &= x.dtype == np.float16 and x.shape == (len(ks), 896)
                ok_hash &= all(sha(os.path.join(d, f)) == h
                               for f, h in rec["sha256"].items())
                ok_arr &= rec["options"]["enhancement"] == o.split("-")[0]
                ok_arr &= bool(rec["self_check"]) and rec["self_check"].get("ok") is True
    check("arrays are the spec's, float16, rows x 896; self-check passed on every tar", ok_arr)
    check("file hashes match done.json", ok_hash)
    check("keys identical across the four options", ok_keys)
    allk = []
    for i in range(2):
        allk += open(os.path.join(base, "letterbox", "none-orig", "crops",
                                  f"crops-ozfish-{i:06d}", "keys.txt")).read().split()
    sq = open(os.path.join(base, "square_m10", "none-orig", "square-m10",
                           "square-m10-ozfish-000000", "keys.txt")).read().split()
    check("same keys in every geometry", sorted(allk) == sorted(sq) == sorted(keys))
    d0 = os.path.join(base, "distort", "{}", "crops", "crops-ozfish-000000", "final.npy")
    f = {o: np.load(d0.format(o)) for o in opts}
    check("CLAHE changes the embeddings", not np.array_equal(f["none-orig"], f["clahe-orig"]))
    check("mirror changes the embeddings", not np.array_equal(f["none-orig"], f["none-mirror"]))
    m = json.load(open(os.path.join(base, "letterbox", "clahe-mirror", "run_manifest.json")))
    check("manifest: spec hash, blocks, option, CLAHE settings",
          m["spec_sha256"] == sha(os.path.join(tmp, "spec_test.yaml")).upper()
          and m["readouts"]["blocks"] == b["blocks"] and m["option"] == "clahe-mirror"
          and m["options"]["clahe"] == {"clip_limit": 2.0, "tile_grid": [8, 8]}
          and m["test"] is True)

    print("3. the dataset passes the options through")
    import torch
    from extract import preprocess as P
    from extract.tar_dataset import TarDataset, index_tar
    t = os.path.join(shards, "crops", "crops-ozfish-000001.tar")
    ks, mem, _ = index_tar(t)
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    clahe = {"clip_limit": 2.0, "tile_grid": [8, 8]}
    ok = True
    for e in ("none", "clahe"):
        for mir in (False, True):
            o = {"enhancement": e, "mirror": mir, "clahe": clahe if e == "clahe" else None}
            ds = TarDataset(t, ks, mem, "letterbox", 252, mean, std, options=o)
            for i in range(len(ks)):
                _, x = ds[i]
                ext = next(iter(mem[ks[i]]))
                off, size = mem[ks[i]][ext]
                with open(t, "rb") as fh:
                    fh.seek(off)
                    im = Image.open(io.BytesIO(fh.read(size)))
                    ok &= torch.equal(x, P.preprocess(im, "letterbox", 252, mean, std, **o))
    check("TarDataset(options) == preprocess(..., options) for every option", ok)
    ds = TarDataset(t, ks, mem, "letterbox", 252, mean, std)
    _, x = ds[0]
    off, size = mem[ks[0]][next(iter(mem[ks[0]]))]
    with open(t, "rb") as fh:
        fh.seek(off)
        im = Image.open(io.BytesIO(fh.read(size)))
    check("no options = the pre-v3 call", torch.equal(x, P.preprocess(im, "letterbox", 252, mean, std)))

    print("4. resume")
    before = tree(test_root)
    r = run(rp, "--backbone", "bio_dino_252")
    after = tree(test_root)
    check("rerun skips everything", r.returncode == 0 and r.stdout.count("skip") == len(expect)
          and "removing" not in r.stdout)
    check("rerun changes no file", before == after)
    victim = expect[0]
    shutil.move(victim, victim + ".part")
    os.remove(os.path.join(victim + ".part", "done.json"))
    r = run(rp, "--backbone", "bio_dino_252", "--geometry", "letterbox")
    check("interrupted tar (.part) is redone", r.returncode == 0
          and "removing interrupted" in r.stdout
          and os.path.exists(os.path.join(victim, "done.json"))
          and not os.path.exists(victim + ".part"))

    print("5. refusals (negative controls): each must stop before writing")

    def refused(label, result, needle, root=test_root, snapshot=None):
        snap = snapshot if snapshot is not None else tree(root) if os.path.exists(root) else {}
        ok = result.returncode != 0 and needle in (result.stderr + result.stdout)
        unchanged = (tree(root) if os.path.exists(root) else {}) == snap
        check(f"control: {label}", ok and unchanged,
              "" if ok else (result.stderr or result.stdout)[-300:])

    snap = tree(test_root)
    mp = os.path.join(shards, "square-m00", "build_manifest.json")
    keep = open(mp).read()
    open(mp, "w").write(keep.replace("true", "false"))
    refused("shards changed (build manifest hash)",
            run(rp, "--backbone", "bio_dino_252"), "shards changed", snapshot=snap)
    open(mp, "w").write(keep)

    extra = os.path.join(shards, "crops", "crops-ozfish-000002.tar")
    shutil.copy(os.path.join(shards, "crops", "crops-ozfish-000001.tar"), extra)
    refused("an extra OzFish tar", run(rp, "--backbone", "bio_dino_252"),
            "spec expects", snapshot=snap)
    os.remove(extra)

    def bad_channel(s):
        s["preprocessing"]["clahe"]["channel"] = "a"
    _, rp_bad = make_config(os.path.join(tmp, "bad"), shards, bad_channel) \
        if os.makedirs(os.path.join(tmp, "bad")) is None else (None, None)
    refused("spec the code does not implement (CLAHE on a*)",
            run(rp_bad, "--backbone", "bio_dino_252"), "does not match", snapshot=snap)

    def clip3(s):
        s["preprocessing"]["clahe"]["clip_limit"] = 3.0
    os.makedirs(os.path.join(tmp, "clip3"))
    _, rp_c3 = make_config(os.path.join(tmp, "clip3"), shards, clip3)
    # same output folder as the first run, so the resume check must refuse
    cfg = yaml.safe_load(open(rp_c3))
    cfg["embeddings"] = os.path.join(tmp, "embeddings")
    yaml.safe_dump(cfg, open(rp_c3, "w"))
    # The first folder has no manifest (so no conflict there); only later
    # folders conflict. Nothing may be written anywhere, not even that
    # first folder's manifest: the check covers every folder before writing.
    first = os.path.join(base, b["geometries"][0], "none-orig", "run_manifest.json")
    saved = open(first, encoding="utf-8").read()
    os.remove(first)
    snap_c3 = tree(test_root)
    refused("resumed run with a changed spec (checked before any write)",
            run(rp_c3, "--backbone", "bio_dino_252"), "resumed run differs",
            snapshot=snap_c3)
    open(first, "w", encoding="utf-8").write(saved)

    victim = expect[1]
    os.remove(os.path.join(victim, "done.json"))
    snap2 = tree(test_root)
    refused("folder without done.json", run(rp, "--backbone", "bio_dino_252"),
            "exists without done.json", snapshot=snap2)

    refused("wrong working folder", run(rp, "--backbone", "bio_dino_252", cwd=tmp),
            "run from the repo root", snapshot=snap2)
    refused("unknown option name", run(rp, "--backbone", "bio_dino_252", "--option", "clahe-flip"),
            "unknown options", snapshot=snap2)
    refused("native geometry for a fixed-size model",
            run(rp, "--backbone", "bio_dino_252", "--geometry", "native"),
            "geometries not in the spec", snapshot=snap2)

    print("6. SigLIP 2 NaFlex path (native and letterbox, two options)")
    r = run(rp, "--backbone", "siglip2_naflex", "--geometry", "native", "letterbox",
            "--option", "none-orig", "clahe-mirror")
    sb = spec["backbones"]["siglip2_naflex"]
    sbase = os.path.join(test_root, "siglip2_naflex", sb["size_label"])
    ok = r.returncode == 0
    for g in ("native", "letterbox"):
        for o in ("none-orig", "clahe-mirror"):
            for i in range(2):
                d = os.path.join(sbase, g, o, "crops", f"crops-ozfish-{i:06d}")
                ok &= os.path.exists(os.path.join(d, "done.json"))
                ok &= ok and sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy")) \
                    == sorted(sb["arrays"])
    check("SigLIP 2: 5 arrays per folder, folder named 256patch", ok and
          sb["size_label"] == "256patch", (r.stderr or "")[-300:] if r.returncode else "")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())