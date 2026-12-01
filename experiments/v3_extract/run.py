#!/usr/bin/env python3
"""v3 extraction (schedule WP24): one backbone per command.

Reads `spec.yaml` (WHAT; committed before this code) and `run.yaml` (where,
how fast), and wires core functions together. Before any GPU work it stops
unless:

  * the spec describes exactly what the code does (order, CLAHE settings,
    views, geometries, storage) -- the spec is the authority, so a spec the
    code does not implement is refused rather than half-honoured;
  * each shard set's build manifest has the sha256 the spec pins, and the
    number of OzFish tars is the spec's;
  * the checkpoint is the pinned one (hub offline; birder weights hash), and
    the registry entry loads what the spec says;
  * the loaded model's depth gives exactly the spec's blocks and arrays;
  * the git tree is clean (or --allow-dirty, for test runs only).

Output (spec.yaml `storage`), one folder per tar, complete only when renamed
from `.part` after done.json is written:

  <embeddings>/v3/<backbone>/<size_label>/<geometry>/<enhancement>-<view>/
      run_manifest.json        what is being run, written once per folder
      <set>/<tar stem>/  keys.txt  cls@15.npy ... final.npy  done.json

Re-running the same command resumes: finished tars are skipped, an
interrupted `.part` is redone, and a run whose spec or settings differ from
the folder's manifest is refused. Test runs (--max-tars, --allow-dirty,
--no-weights) write to <embeddings>/v3_test, never the real tree.

Run from the repo root (birder keeps its weights in ./models):

    python experiments\\v3_extract\\run.py --backbone clip_laion2b --device cuda:0
    python experiments\\v3_extract\\run.py --backbone clip_laion2b --status
    python experiments\\v3_extract\\run.py --backbone bio_dino_252 --max-tars 1 --allow-dirty
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ORDER = ["geometry", "resize", "clahe", "normalise", "mirror"]


def sha256_upper(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def check_spec_matches_code(spec):
    """The spec is the authority; refuse one the code does not implement."""
    from extract import preprocess as P
    from extract.readout_spec import V3_LAYER_TOKENS
    pp, cl, st = spec["preprocessing"], spec["preprocessing"]["clahe"], spec["storage"]
    want = [
        ("spec_format", spec.get("spec_format"), 1),
        ("preprocessing.order", pp["order"], ORDER),
        ("resize", (pp["resize"]["library"], pp["resize"]["method"],
                    pp["resize"]["reducing_gap"]), ("Pillow", "bicubic", None)),
        ("enhancements", list(pp["enhancements"]), list(P.ENHANCEMENTS)),
        ("clahe library", (cl["library"], cl["function"]), ("opencv", "createCLAHE")),
        ("clahe colour space", (cl["colour_space"], cl["channel"]), ("lab_8bit", "L")),
        ("clahe padding rule", cl["letterbox_padding"]["rule"], "restore"),
        ("views", list(pp["views"]), ["orig", "mirror"]),
        ("mirror", pp["mirror"]["flip"], "horizontal"),
        ("geometry_sets", dict(spec["geometry_sets"]), dict(P.SHARD_SET)),
        ("layer tokens", sorted(spec["readouts"]["layer_tokens"]),
         sorted(V3_LAYER_TOKENS)),
        ("storage", (st["dtype"], st["normalised"]), ("float16", False)),
    ]
    bad = [f"{k}: spec {g!r}, code {w!r}" for k, g, w in want if g != w]
    if not (isinstance(cl["clip_limit"], (int, float)) and cl["clip_limit"] > 0
            and len(cl["tile_grid"]) == 2 and all(int(t) > 0 for t in cl["tile_grid"])):
        bad.append(f"clahe clip_limit/tile_grid invalid: {cl['clip_limit']}, {cl['tile_grid']}")
    for name, b in spec["backbones"].items():
        unit = "patch" if b["adapter"] == "siglip2" else "px"
        if b["size_label"] != f"{b['size']}{unit}":
            bad.append(f"{name}: size_label {b['size_label']!r}")
    if bad:
        sys.exit("spec.yaml does not match what the code implements:\n  " +
                 "\n  ".join(bad))


def tars_for(shards, set_name, source, expected):
    d = os.path.join(shards, set_name)
    pat = re.compile(rf"^{re.escape(set_name)}-{re.escape(source)}-\d{{6}}\.tar$")
    tars = sorted(f for f in os.listdir(d) if pat.match(f)) if os.path.isdir(d) else []
    if len(tars) != expected:
        sys.exit(f"{d}: {len(tars)} {source} tars, spec expects {expected}")
    return [os.path.join(d, f) for f in tars]


def option_list(spec):
    pp = spec["preprocessing"]
    return [(e, v) for e in pp["enhancements"] for v in pp["views"]]


RESUME_KEYS = ("spec_sha256", "backbone", "readouts", "geometry", "option",
               "set", "preprocessing")


def manifest_conflict(path, want):
    """None if `path` is absent or matches `want` on RESUME_KEYS; else why."""
    if not os.path.exists(path):
        return None
    want = json.loads(json.dumps(want, default=str))
    with open(path, encoding="utf-8") as fh:
        have = json.load(fh)
    for k in RESUME_KEYS:
        if have.get(k) != want.get(k):
            return (f"{path}: resumed run differs in {k!r}:\n  was "
                    f"{have.get(k)}\n  now {want.get(k)}")
    return None


def write_manifest(path, want):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(want, fh, indent=1, default=str)


def status(args, spec, run, root):
    b = spec["backbones"][args.backbone]
    rec = spec["records"]
    print(f"{args.backbone} {b['size_label']}  ({root})")
    for g in b["geometries"]:
        s = spec["geometry_sets"][g]
        tars = tars_for(run["shards"], s, rec["source"], rec["expected_tars"][s])
        for e, v in option_list(spec):
            d = os.path.join(root, args.backbone, b["size_label"], g, f"{e}-{v}", s)
            rows = n_done = partial = 0
            commits = set()
            for t in tars:
                o = os.path.join(d, os.path.splitext(os.path.basename(t))[0])
                partial += os.path.exists(o + ".part")
                f = os.path.join(o, "done.json")
                if os.path.exists(f):
                    with open(f, encoding="utf-8") as fh:
                        r = json.load(fh)
                    n_done += 1
                    rows += r["rows"]
                    commits.add((r["git_commit"] or "?")[:8] +
                                ("-dirty" if r["git_dirty"] else ""))
            print(f"  {g:<11} {e}-{v:<7} {s:<11} {n_done}/{len(tars)} tars "
                  f"{rows:>8,}/{rec['expected_records'][s]:,} rows  partial "
                  f"{partial}  commits {sorted(commits) or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--run-config", default=os.path.join(HERE, "run.yaml"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--geometry", nargs="*", default=None,
                    help="only these geometries (default: all in the spec)")
    ap.add_argument("--option", nargs="*", default=None,
                    help="only these options, e.g. none-orig clahe-mirror")
    ap.add_argument("--max-tars", type=int, default=None,
                    help="test: at most N tars per set")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="test runs only; outputs are labelled dirty")
    ap.add_argument("--no-weights", action="store_true",
                    help="random-init model; plumbing tests only")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    with open(args.run_config, encoding="utf-8") as fh:
        run = yaml.safe_load(fh)
    # Offline before anything imports huggingface_hub (checkpoints.py).
    if run.get("hf_hub_offline", True):
        os.environ["HF_HUB_OFFLINE"] = "1"
    if os.path.normcase(os.path.abspath(os.getcwd())) != os.path.normcase(ROOT):
        sys.exit(f"run from the repo root ({ROOT}): birder keeps its weights "
                 f"in ./{run.get('birder_models_dir', 'models')} relative to it")
    sys.path.insert(0, ROOT)

    spec_path = os.path.join(ROOT, run["spec"])
    with open(spec_path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    spec_sha = sha256_upper(spec_path)
    check_spec_matches_code(spec)
    if args.backbone not in spec["backbones"]:
        sys.exit(f"{args.backbone} not in the spec; has {sorted(spec['backbones'])}")
    b = spec["backbones"][args.backbone]
    rec = spec["records"]

    test = args.allow_dirty or args.max_tars is not None or args.no_weights
    root = os.path.join(run["embeddings"], spec["version"] + ("_test" if test else ""))
    if args.status:
        status(args, spec, run, root)
        return 0

    geoms = args.geometry or b["geometries"]
    if set(geoms) - set(b["geometries"]):
        sys.exit(f"geometries not in the spec for {args.backbone}: "
                 f"{sorted(set(geoms) - set(b['geometries']))}")
    opts = option_list(spec)
    if args.option:
        names = {f"{e}-{v}" for e, v in opts}
        if set(args.option) - names:
            sys.exit(f"unknown options {sorted(set(args.option) - names)}; "
                     f"spec has {sorted(names)}")
        opts = [(e, v) for e, v in opts if f"{e}-{v}" in args.option]

    import torch
    from extract.backbones import REGISTRY
    from extract.checkpoints import PinError, check_pin, check_registry
    from extract.provenance import device_info, git_state, versions
    from extract.readout_spec import check_v3_backbone, select_v3
    from extract.tar_extract import extract_tar

    git = git_state(ROOT)
    if git["commit"] is None:
        sys.exit("not a git checkout: the run could not be tied to its code")
    if git["dirty"] and not args.allow_dirty:
        sys.exit("uncommitted changes (including untracked files):\n  " +
                 "\n  ".join(git["status"][:20]) + "\nCommit first, so every "
                 "embedding is tied to a commit (or --allow-dirty for a test run).")

    # Shards: the build manifests the spec pins, and the expected tars.
    shard_check, tars = {}, {}
    for s in sorted({spec["geometry_sets"][g] for g in geoms}):
        mpath = os.path.join(run["shards"], s, "build_manifest.json")
        got = sha256_upper(mpath)
        if got != rec["shard_build_manifest_sha256"][s].upper():
            sys.exit(f"{mpath}: sha256 {got}, spec pins "
                     f"{rec['shard_build_manifest_sha256'][s]} -- the shards "
                     "changed since the spec was written")
        shard_check[s] = got
        tars[s] = tars_for(run["shards"], s, rec["source"], rec["expected_tars"][s])

    # Checkpoint, registry, readouts.
    adapter = REGISTRY[args.backbone]()
    try:
        check_registry(args.backbone, b, adapter)
        pins = ("skipped: --no-weights" if args.no_weights else
                check_pin(args.backbone, b, ROOT, run["birder_models_dir"],
                          require_offline=run.get("hf_hub_offline", True)))
    except PinError as e:
        sys.exit(str(e))
    dev = torch.device(args.device or run.get("device", "cuda:0"))
    adapter = adapter.load(dev, b["size"], args.no_weights)
    fractions = [tuple(f) for f in spec["readouts"]["fractions"]]
    try:
        readouts = check_v3_backbone(adapter, args.backbone, b, fractions)
    except ValueError as e:
        sys.exit(str(e))
    select = lambda r: select_v3(r, readouts["arrays"], readouts["final_source"])  # noqa: E731
    batch = run.get("batch_size_overrides", {}).get(args.backbone,
                                                    run.get("batch_size", 128))
    w = run.get("num_workers", "auto")
    workers = max(1, ((os.cpu_count() or 2) - 1) // int(run.get(
        "concurrent_runs", 1))) if w == "auto" else int(w)
    clahe = {"clip_limit": spec["preprocessing"]["clahe"]["clip_limit"],
             "tile_grid": list(spec["preprocessing"]["clahe"]["tile_grid"])}
    vers, devinfo = versions(), device_info(dev)
    print(f"{args.backbone} {b['size_label']}  {len(readouts['arrays'])} arrays "
          f"(blocks {readouts['blocks']})  batch {batch}  workers {workers}  "
          f"{devinfo.get('name', dev)}\n  writing to {root}"
          f"{'  [TEST]' if test else ''}", flush=True)

    # Pre-flight over EVERY target folder, before anything is written: a
    # resumed folder must match this run, and no folder may exist without
    # done.json (folders are renamed into place complete).
    jobs, problems = [], []
    for g in geoms:
        s = spec["geometry_sets"][g]
        for e, v in opts:
            option = f"{e}-{v}"
            options = {"enhancement": e, "mirror": v == "mirror",
                       "clahe": clahe if e == "clahe" else None}
            odir = os.path.join(root, args.backbone, b["size_label"], g, option)
            want = {
                "spec_file": run["spec"], "spec_sha256": spec_sha,
                "version": spec["version"], "backbone": adapter.describe(),
                "pins": pins, "readouts": readouts, "geometry": g,
                "option": option, "options": options, "set": s,
                "preprocessing": {"order": ORDER, "clahe": clahe,
                                  "padding_rule": "restore pure padding"},
                "records": {"source": rec["source"],
                            "expected": rec["expected_records"][s],
                            "tars": [os.path.basename(t) for t in tars[s]]},
                "shard_build_manifest_sha256": shard_check[s],
                "run_config": run, "git_at_start": git, "versions": vers,
                "device": devinfo, "test": test,
                "started": datetime.datetime.now().isoformat(timespec="seconds")}
            why = manifest_conflict(os.path.join(odir, "run_manifest.json"), want)
            if why:
                problems.append(why)
            todo = tars[s][:args.max_tars]
            for t in todo:
                out_dir = os.path.join(odir, s, os.path.splitext(os.path.basename(t))[0])
                if os.path.exists(out_dir) and not os.path.exists(
                        os.path.join(out_dir, "done.json")):
                    problems.append(f"{out_dir} exists without done.json -- "
                                    "should be impossible (folders are renamed "
                                    "into place complete). Inspect it first.")
            jobs.append((g, s, option, options, odir, want, todo))
    if problems:
        sys.exit("refusing to start; nothing was written:\n  " + "\n  ".join(problems)
                 + "\nMove the old output aside rather than mixing the two.")

    for g, s, option, options, odir, want, todo in jobs:
        os.makedirs(odir, exist_ok=True)
        write_manifest(os.path.join(odir, "run_manifest.json"), want)
        for i, t in enumerate(todo, 1):
            stem = os.path.splitext(os.path.basename(t))[0]
            out_dir = os.path.join(odir, s, stem)
            if os.path.exists(os.path.join(out_dir, "done.json")):
                print(f"  skip {g}/{option}/{stem} (done)")
                continue
            if os.path.exists(out_dir + ".part"):
                print(f"  removing interrupted {stem}.part, redoing it")
                shutil.rmtree(out_dir + ".part")
            os.makedirs(os.path.dirname(out_dir), exist_ok=True)
            print(f"  {g}/{option}/{s}  [{i}/{len(todo)}] {stem} ...", flush=True)
            r = extract_tar(adapter, t, out_dir, geometry=g, size=b["size"],
                            select=select, batch_size=batch,
                            num_workers=workers, dev=dev, git=git,
                            options=options,
                            extra={"spec_sha256": spec_sha,
                                   "backbone": args.backbone,
                                   "option": option})
            print(f"    {r['rows']:,} rows, {r['images_per_s']} img/s, "
                  f"self-check {r['self_check']}", flush=True)
    del adapter
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())