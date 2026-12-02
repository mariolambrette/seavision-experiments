"""Verify extracted embeddings against things outside the run's bookkeeping.

Core module for v3 onwards (schedule WP24; successor to extract/verify_wp9.py,
which stays as it was at the `wp10-complete` tag). Three levels:

  tree      (no GPU) every expected folder complete and nothing else; keys
            equal the keys read afresh from each tar, which is unchanged since
            extraction; exactly the spec's arrays, float16, right rows, one
            width per array; file hashes, no non-finite values, no all-zero
            rows; self-check passed on every tar; manifests and done.json carry
            the current spec's hash, the spec's pins, blocks and option; one
            set of library versions across every run; the four options of a
            tar never identical; totals equal the spec's records
  inputs    (CPU) on a sample of real crops, with each backbone's own colour
            statistics and size: the mirror input is the original flipped,
            bit for bit; letterbox padding is identical with and without CLAHE
  reembed   (GPU, one backbone) whole original batches at random positions
            are rebuilt and embedded again; the stored rows must match. This
            is the check bookkeeping cannot do: it catches rows out of order
            and folders holding another option's embeddings

Every function appends human-readable problems to a list; nothing raises on a
finding, so one run reports everything.
"""
from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict

import numpy as np

from .provenance import sha256_file
from .tar_dataset import index_tar

CHUNK = 65_536


def option_names(spec):
    pp = spec["preprocessing"]
    return [f"{e}-{v}" for e in pp["enhancements"] for v in pp["views"]]


def option_dict(spec, option):
    e, v = option.split("-")
    cl = spec["preprocessing"]["clahe"]
    return {"enhancement": e, "mirror": v == "mirror",
            "clahe": ({"clip_limit": cl["clip_limit"],
                       "tile_grid": list(cl["tile_grid"])} if e == "clahe" else None)}


def expected_tars(spec, shards, set_name, problems):
    rec = spec["records"]
    d = os.path.join(shards, set_name)
    pat = re.compile(rf"^{re.escape(set_name)}-{re.escape(rec['source'])}-\d{{6}}\.tar$")
    tars = sorted(f for f in os.listdir(d) if pat.match(f)) if os.path.isdir(d) else []
    if len(tars) != rec["expected_tars"][set_name]:
        problems.append(f"{d}: {len(tars)} {rec['source']} tars, spec expects "
                        f"{rec['expected_tars'][set_name]}")
    return {os.path.splitext(t)[0]: os.path.join(d, t) for t in tars}


def scan_array(path, rows):
    """-> (n non-finite values, n all-zero rows), read in chunks."""
    a = np.load(path, mmap_mode="r")
    nonfinite = zero = 0
    for lo in range(0, rows, CHUNK):
        x = np.asarray(a[lo:lo + CHUNK], dtype=np.float32)
        nonfinite += int((~np.isfinite(x)).sum())
        zero += int((np.abs(x).max(axis=1) == 0).sum())
    return nonfinite, zero


def _load_json(path, problems):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as e:                              # noqa: BLE001
        problems.append(f"{path}: unreadable ({type(e).__name__})")
        return None


def verify_tar_folder(d, tar, tar_keys, b, name, option, spec, spec_sha,
                      quick, allow_test, widths, problems):
    """One finished tar folder. -> rows (0 if unusable)."""
    def bad(msg):
        problems.append(f"{d}: {msg}")

    rec = _load_json(os.path.join(d, "done.json"), problems)
    if rec is None:
        return 0
    try:
        with open(os.path.join(d, "keys.txt"), encoding="utf-8") as fh:
            keys = fh.read().splitlines()
    except OSError:
        bad("keys.txt missing")
        return 0
    if keys != tar_keys:
        bad(f"keys.txt differs from the tar ({len(keys)} vs {len(tar_keys)} keys, "
            f"{len(set(keys) & set(tar_keys))} in common)")
    if rec.get("rows") != len(keys):
        bad(f"done.json rows {rec.get('rows')} != keys.txt {len(keys)}")
    st = os.stat(tar)
    if rec.get("tar_bytes") != st.st_size:
        bad(f"tar size changed since extraction ({rec.get('tar_bytes')} -> {st.st_size})")
    if rec.get("tar_mtime") is not None and abs(float(rec["tar_mtime"]) - st.st_mtime) > 2:
        bad("tar modified since extraction (mtime differs)")
    if not allow_test:
        if rec.get("subset"):
            bad("output of a subset (test) run")
        if rec.get("git_dirty"):
            bad("extracted from a dirty tree")
    sc = rec.get("self_check") or {}
    if not sc or sc.get("ok") is not True:
        bad(f"self-check missing or failed: {sc}")
    if rec.get("nonfinite", 1) != 0:
        bad(f"done.json records {rec.get('nonfinite')} non-finite values")
    if rec.get("spec_sha256") != spec_sha:
        bad(f"done.json spec sha256 {str(rec.get('spec_sha256'))[:12]} is not the "
            f"current spec's {spec_sha[:12]}")
    if rec.get("backbone") != name or rec.get("option") != option:
        bad(f"done.json says {rec.get('backbone')}/{rec.get('option')}")
    want_opts = json.loads(json.dumps(option_dict(spec, option)))
    if rec.get("options") != want_opts:
        bad(f"done.json options {rec.get('options')} are not {option}'s {want_opts}")
    present = sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npy"))
    if present != sorted(b["arrays"]):
        bad(f"arrays {present}, spec asks for {sorted(b['arrays'])}")
    for n in b["arrays"]:
        p = os.path.join(d, f"{n}.npy")
        if not os.path.exists(p):
            continue
        try:
            a = np.load(p, mmap_mode="r")
        except Exception as e:                          # noqa: BLE001
            bad(f"{n}.npy does not load ({type(e).__name__})")
            continue
        if a.dtype != np.float16 or a.ndim != 2:
            bad(f"{n}.npy is {a.dtype} with {a.ndim} dims")
            continue
        if a.shape[0] != len(keys):
            bad(f"{n}.npy has {a.shape[0]} rows, keys.txt {len(keys)}")
        widths[n].add(int(a.shape[1]))
        if list(a.shape) != rec.get("arrays", {}).get(n):
            bad(f"{n}.npy shape {list(a.shape)} != done.json {rec.get('arrays', {}).get(n)}")
        del a
        if not quick:
            if sha256_file(p) != rec.get("sha256", {}).get(f"{n}.npy"):
                bad(f"{n}.npy sha256 does not match done.json")
            nf, zero = scan_array(p, len(keys))
            if nf:
                bad(f"{n}.npy holds {nf} non-finite values")
            if zero:
                bad(f"{n}.npy holds {zero} all-zero rows")
    if not quick and sha256_file(os.path.join(d, "keys.txt")) != rec.get("sha256", {}).get("keys.txt"):
        bad("keys.txt sha256 does not match done.json")
    return len(keys)


def check_manifest(path, b, name, geometry, option, set_name, spec, spec_sha,
                   allow_test, versions_seen, problems):
    m = _load_json(path, problems)
    if m is None:
        return
    def bad(msg):
        problems.append(f"{path}: {msg}")
    if m.get("spec_sha256") != spec_sha:
        bad(f"spec sha256 {str(m.get('spec_sha256'))[:12]} is not the current spec's {spec_sha[:12]}")
    if (m.get("geometry"), m.get("option"), m.get("set")) != (geometry, option, set_name):
        bad(f"says {m.get('geometry')}/{m.get('option')}/{m.get('set')}")
    r = m.get("readouts") or {}
    if r.get("blocks") != b["blocks"] or r.get("arrays") != b["arrays"] \
            or r.get("final_source") != b["final"]:
        bad(f"readouts {r.get('blocks')} / {r.get('final_source')} differ from the spec")
    if (m.get("backbone") or {}).get("name") != name:
        bad(f"backbone {(m.get('backbone') or {}).get('name')}")
    pins = m.get("pins")
    if isinstance(pins, dict):
        if "revision" in b and pins.get("revision") != b["revision"]:
            bad(f"pinned revision {pins.get('revision')} != spec {b['revision']}")
        if "weights_sha256" in b and str(pins.get("weights_sha256", "")).upper() != b["weights_sha256"].upper():
            bad(f"weights sha256 {pins.get('weights_sha256')} != spec")
    elif not (allow_test and str(pins).startswith("skipped")):
        bad(f"no checkpoint pins recorded ({pins})")
    if not allow_test:
        if m.get("test"):
            bad("test run")
        if (m.get("git_at_start") or {}).get("dirty"):
            bad("started from a dirty tree")
    versions_seen[json.dumps(m.get("versions"), sort_keys=True)].append(path)


def verify_backbone(spec, spec_sha, shards, root, name, quick, allow_test,
                    tar_cache, versions_seen, problems):
    """Everything for one backbone under <root>. -> summary dict."""
    b = spec["backbones"][name]
    base = os.path.join(root, name, b["size_label"])
    summary = {"geometries": {}, "widths": {}, "commits": []}
    if not os.path.isdir(base):
        problems.append(f"{base}: missing")
        return summary
    stray = sorted(set(os.listdir(base)) - set(b["geometries"]))
    if stray:
        problems.append(f"{base}: unexpected folders {stray}")
    widths, commits = defaultdict(set), set()
    opts = option_names(spec)
    keys_by_geom = {}
    for g in b["geometries"]:
        s = spec["geometry_sets"][g]
        stems = expected_tars(spec, shards, s, problems)
        gdir = os.path.join(base, g)
        found = set(os.listdir(gdir)) if os.path.isdir(gdir) else set()
        if found - set(opts):
            problems.append(f"{gdir}: unexpected folders {sorted(found - set(opts))}")
        gkeys = set()
        for o in opts:
            odir = os.path.join(gdir, o)
            man = os.path.join(odir, "run_manifest.json")
            if not os.path.exists(man):
                problems.append(f"{odir}: run_manifest.json missing")
            else:
                check_manifest(man, b, name, g, o, s, spec, spec_sha, allow_test,
                               versions_seen, problems)
            sdir = os.path.join(odir, s)
            if os.path.isdir(odir) and set(os.listdir(odir)) - {"run_manifest.json", s}:
                problems.append(f"{odir}: unexpected entries "
                                f"{sorted(set(os.listdir(odir)) - {'run_manifest.json', s})}")
            inside = set(os.listdir(sdir)) if os.path.isdir(sdir) else set()
            parts = sorted(f for f in inside if f.endswith(".part"))
            if parts:
                problems.append(f"{sdir}: interrupted folders {parts}")
            if inside - set(stems) - set(parts):
                problems.append(f"{sdir}: unexpected folders {sorted(inside - set(stems) - set(parts))}")
            rows = clean = 0
            for stem, t in stems.items():
                d = os.path.join(sdir, stem)
                if not os.path.exists(os.path.join(d, "done.json")):
                    problems.append(f"{d}: not extracted")
                    continue
                if t not in tar_cache:
                    tar_cache[t] = index_tar(t)[0]
                before = len(problems)
                rows += verify_tar_folder(d, t, tar_cache[t], b, name, o, spec, spec_sha,
                                          quick, allow_test, widths, problems)
                clean += len(problems) == before
                gkeys.update(tar_cache[t])
                rec = _load_json(os.path.join(d, "done.json"), [])
                if rec:
                    commits.add(rec.get("git_commit"))
            exp = spec["records"]["expected_records"][s]
            if rows != exp:
                problems.append(f"{name}/{g}/{o}/{s}: {rows:,} rows, spec expects {exp:,}")
            summary["geometries"].setdefault(g, {})[o] = {
                "set": s, "tars": len(stems), "clean": clean, "rows": rows}
        keys_by_geom[g] = gkeys
        if not quick:
            for stem in stems:
                finals = {}
                for o in opts:
                    p = os.path.join(gdir, o, s, stem, "final.npy")
                    if os.path.exists(p):
                        finals[o] = np.load(p, mmap_mode="r")
                for i, o1 in enumerate(opts):
                    for o2 in opts[i + 1:]:
                        if o1 in finals and o2 in finals and \
                                finals[o1].shape == finals[o2].shape and \
                                np.array_equal(finals[o1], finals[o2]):
                            problems.append(f"{gdir}/{{{o1},{o2}}}/{s}/{stem}: identical "
                                            f"final arrays (an option was not applied, or "
                                            f"a folder was copied)")
                del finals
    if keys_by_geom:
        common = set.intersection(*keys_by_geom.values())
        summary["keys_in_every_geometry"] = len(common)
        for g, k in keys_by_geom.items():
            if k != common:
                problems.append(f"{name}/{g}: {len(k - common)} keys not in every geometry")
    for n, w in widths.items():
        if len(w) != 1:
            problems.append(f"{name}: {n} has several widths {sorted(w)}")
    summary["widths"] = {n: sorted(w) for n, w in widths.items()}
    summary["commits"] = sorted(c or "?" for c in commits)
    return summary


def check_versions(versions_seen, problems):
    """One set of library versions across every run of the extraction."""
    if len(versions_seen) > 1:
        lines = [f"{json.loads(v)} in {len(p)} folders, e.g. {p[0]}"
                 for v, p in versions_seen.items()]
        problems.append("library versions differ between runs:\n    " + "\n    ".join(lines))


# ------------------------------------------------------------------ inputs
def check_inputs_sample(spec, shards, backbone_stats, n, seed, problems):
    """Preprocessing on real crops, with each backbone's own statistics.
    `backbone_stats[name] = (mean, std, input_mode, patch_size)`."""
    import io
    import torch
    from PIL import Image
    from . import preprocess as P

    rng = random.Random(seed)
    clahe = option_dict(spec, "clahe-orig")["clahe"]
    checked = 0
    for s in spec["records"]["sets"]:
        stems = expected_tars(spec, shards, s, problems)
        if not stems:
            continue
        tar = stems[sorted(stems)[0]]
        keys, members, _ = index_tar(tar)
        pick = rng.sample(keys, min(n, len(keys)))
        imgs = []
        with open(tar, "rb") as fh:
            for k in pick:
                off, size = next(iter(members[k].values()))
                fh.seek(off)
                imgs.append((k, Image.open(io.BytesIO(fh.read(size))).convert("RGB")))
        for name, b in spec["backbones"].items():
            if name not in backbone_stats:
                continue
            mean, std, mode, patch = backbone_stats[name]
            geoms = [g for g in b["geometries"] if spec["geometry_sets"][g] == s]
            for g in geoms:
                for k, im in imgs:
                    for e in ("none", "clahe"):
                        kw = {"enhancement": e, "clahe": clahe if e == "clahe" else None}
                        if mode == "naflex":
                            a = P.naflex_inputs(im, g, b["size"], patch, mean, std, **kw)
                            m = P.naflex_inputs(im, g, b["size"], patch, mean, std, mirror=True, **kw)
                            ua, um = _unpatch(*a, patch), _unpatch(*m, patch)
                            ok = torch.equal(um, torch.flip(ua, [-1]))
                        else:
                            ua = P.preprocess(im, g, b["size"], mean, std, **kw)
                            um = P.preprocess(im, g, b["size"], mean, std, mirror=True, **kw)
                            ok = torch.equal(um, torch.flip(ua, [-1]))
                        if not ok:
                            problems.append(f"inputs: {name} {g} {e} {k}: mirror is not the flipped original")
                        checked += 1
                    if g == "letterbox":
                        if mode == "naflex":
                            a = _unpatch(*P.naflex_inputs(im, g, b["size"], patch, mean, std), patch)
                            c = _unpatch(*P.naflex_inputs(im, g, b["size"], patch, mean, std,
                                                          enhancement="clahe", clahe=clahe), patch)
                        else:
                            a = P.preprocess(im, g, b["size"], mean, std)
                            c = P.preprocess(im, g, b["size"], mean, std,
                                             enhancement="clahe", clahe=clahe)
                        pad = P.letterbox_padding(*im.size, a.shape[2], a.shape[1])
                        if not torch.equal(a[:, pad], c[:, pad]):
                            problems.append(f"inputs: {name} letterbox {k}: padding changed by CLAHE")
    return checked


def _unpatch(patches, mask, spatial, patch):
    gh, gw = (int(v) for v in spatial)
    n = int(mask.sum())
    p = patches[:n].reshape(gh, gw, patch, patch, 3).permute(4, 0, 2, 1, 3)
    return p.reshape(3, gh * patch, gw * patch)


# ----------------------------------------------------------------- reembed
def reembed_tar(adapter, select, tar, folder, geometry, size, options,
                batch_size, batches, dev, tol=1e-3):
    """Rebuild whole ORIGINAL batches (same rows, same order, so the GPU sees
    what it saw during extraction) and embed them again.
    `batches` are batch indices. -> list of per-batch results."""
    import torch
    from torch.utils.data import DataLoader
    from .tar_dataset import TarDataset

    with open(os.path.join(folder, "keys.txt"), encoding="utf-8") as fh:
        keys = fh.read().splitlines()
    _, members, _ = index_tar(tar)
    stored = {f[:-4]: np.load(os.path.join(folder, f), mmap_mode="r")
              for f in os.listdir(folder) if f.endswith(".npy")}
    amp = torch.autocast(dev.type, dtype=torch.float16) \
        if dev.type == "cuda" else torch.autocast("cpu", enabled=False)
    out = []
    for bi in batches:
        lo, hi = bi * batch_size, min((bi + 1) * batch_size, len(keys))
        ks = keys[lo:hi]
        ds = TarDataset(tar, ks, {k: members[k] for k in ks}, geometry, size,
                        adapter.mean, adapter.std, input_mode=adapter.input_mode,
                        patch_size=adapter.patch_size, options=options)
        (_, *x), = list(DataLoader(ds, batch_size=len(ks), shuffle=False))
        x = [t.to(dev) for t in x]
        with amp:
            r = adapter.forward(*x)
        worst, identical = 0.0, True
        for n, t in select(r).items():
            new = t.float().cpu().numpy().astype(np.float16).astype(np.float32)
            old = np.asarray(stored[n][lo:hi], dtype=np.float32)
            identical &= np.array_equal(new, old)
            worst = max(worst, float(np.abs(new - old).max() /
                                     max(float(np.abs(old).max()), 1e-6)))
        out.append({"batch": bi, "rows": [lo, hi], "identical": bool(identical),
                    "max_rel_diff": worst, "ok": worst <= tol})
    return out