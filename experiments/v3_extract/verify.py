#!/usr/bin/env python3
"""Verify the v3 extraction (schedule WP24). Nothing is used until this passes.

Read-only apart from its report. Three levels (extract/verify_extraction.py):

  tree     (default; no GPU) every backbone, every folder, against the spec
           and the shard tars; --quick skips file hashes, the content scan and
           the option comparison
  inputs   (--inputs N; CPU) mirror and padding rebuilt on N real crops per
           shard set, with each backbone's own statistics
  reembed  (--reembed K --backbone X --device cuda:N; one backbone per
           command) K whole original batches per geometry and option embedded
           again; stored rows must match (max relative difference <= 1e-3)

WP24 is verified when the tree check over every backbone (not --quick) and
the inputs check pass, and every backbone passes its reembed check.

Reports go next to the embeddings: verify_report.json (full tree check of every
backbone), verify_report_partial.json (a subset or --quick),
verify_inputs.json, verify_reembed_<backbone>.json.

    python experiments\\v3_extract\\verify.py --inputs 50
    python experiments\\v3_extract\\verify.py --backbone clip_laion2b --quick
    python experiments\\v3_extract\\verify.py --backbone clip_laion2b --reembed 2 --device cuda:0
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import random
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def sha256_upper(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def write_report(path, body):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(body, fh, indent=1, default=str)
    print(f"\nreport: {path}")


def finish(problems, what):
    if problems:
        print(f"\n{len(problems)} PROBLEM(S):")
        for p in problems[:60]:
            print("  " + p)
        if len(problems) > 60:
            print(f"  ... and {len(problems) - 60} more (see the report)")
        return 1
    print(f"\nALL CLEAN: {what}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-config", default=os.path.join(HERE, "run.yaml"))
    ap.add_argument("--backbone", nargs="*", default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--inputs", type=int, default=None, metavar="N")
    ap.add_argument("--reembed", type=int, default=None, metavar="K")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--root", default=None, help="tests: verify another tree")
    ap.add_argument("--allow-test", action="store_true",
                    help="tests only: accept test, subset and dirty-tree output")
    args = ap.parse_args()

    with open(args.run_config, encoding="utf-8") as fh:
        run = yaml.safe_load(fh)
    if run.get("hf_hub_offline", True):
        os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, ROOT)
    spec_path = os.path.join(ROOT, run["spec"])
    with open(spec_path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    spec_sha = sha256_upper(spec_path)
    root = args.root or os.path.join(run["embeddings"], spec["version"])
    names = args.backbone or list(spec["backbones"])
    unknown = set(names) - set(spec["backbones"])
    if unknown:
        sys.exit(f"not in the spec: {sorted(unknown)}")
    stamp = datetime.datetime.now().isoformat(timespec="seconds")
    from extract import verify_extraction as V

    # ---------------------------------------------------------- reembed
    if args.reembed is not None:
        if len(names) != 1:
            sys.exit("--reembed takes exactly one --backbone (one backbone per command)")
        if os.path.normcase(os.path.abspath(os.getcwd())) != os.path.normcase(ROOT):
            sys.exit(f"run from the repo root ({ROOT})")
        import torch
        from extract.backbones import REGISTRY
        from extract.checkpoints import PinError, check_pin, check_registry
        from extract.readout_spec import check_v3_backbone, select_v3
        name = names[0]
        b = spec["backbones"][name]
        adapter = REGISTRY[name]()
        try:
            check_registry(name, b, adapter)
            check_pin(name, b, ROOT, run["birder_models_dir"],
                      require_offline=run.get("hf_hub_offline", True))
        except PinError as e:
            sys.exit(str(e))
        dev = torch.device(args.device or run.get("device", "cuda:0"))
        adapter = adapter.load(dev, b["size"])
        ro = check_v3_backbone(adapter, name, b, [tuple(f) for f in spec["readouts"]["fractions"]])
        select = lambda r: select_v3(r, ro["arrays"], ro["final_source"])  # noqa: E731
        bs = run.get("batch_size_overrides", {}).get(name, run.get("batch_size", 128))
        rng = random.Random(f"{args.seed}-{name}")
        problems, results = [], []
        base = os.path.join(root, name, b["size_label"])
        for g in b["geometries"]:
            s = spec["geometry_sets"][g]
            stems = V.expected_tars(spec, run["shards"], s, problems)
            stem = rng.choice(sorted(stems))
            for o in V.option_names(spec):
                folder = os.path.join(base, g, o, s, stem)
                if not os.path.exists(os.path.join(folder, "done.json")):
                    problems.append(f"{folder}: not extracted")
                    continue
                with open(os.path.join(folder, "done.json"), encoding="utf-8") as fh:
                    done = json.load(fh)
                n_batches = -(-done["rows"] // bs)
                pick = sorted(rng.sample(range(n_batches), min(args.reembed, n_batches)))
                res = V.reembed_tar(adapter, select, stems[stem], folder, g, b["size"],
                                    V.option_dict(spec, o), bs, pick, dev)
                for r in res:
                    r.update(geometry=g, option=o, tar=stem)
                    print(f"  {g:<11} {o:<13} {stem}  batch {r['batch']:>4}  "
                          f"identical {r['identical']}  max rel {r['max_rel_diff']:.1e}  "
                          f"{'ok' if r['ok'] else 'FAIL'}", flush=True)
                    if not r["ok"]:
                        problems.append(f"{folder}: batch {r['batch']} re-embeds with "
                                        f"max relative difference {r['max_rel_diff']:.2e}")
                results += res
        write_report(os.path.join(root, f"verify_reembed_{name}.json"),
                     {"checked": stamp, "spec_sha256": spec_sha, "backbone": name,
                      "batch_size": bs, "seed": args.seed, "results": results,
                      "problems": problems})
        return finish(problems, f"{name}: {len(results)} batches re-embed as stored")

    # ----------------------------------------------------------- inputs
    if args.inputs is not None:
        stats, problems = {}, []
        for name in names:
            b = spec["backbones"][name]
            man = os.path.join(root, name, b["size_label"], b["geometries"][0],
                               "none-orig", "run_manifest.json")
            if not os.path.exists(man):
                problems.append(f"{man}: missing (needed for {name}'s statistics)")
                continue
            with open(man, encoding="utf-8") as fh:
                d = json.load(fh)["backbone"]
            stats[name] = (tuple(d["mean"]), tuple(d["std"]), d["input_mode"], d["patch_size"])
        n = V.check_inputs_sample(spec, run["shards"], stats, args.inputs, args.seed, problems)
        write_report(os.path.join(root, "verify_inputs.json"),
                     {"checked": stamp, "spec_sha256": spec_sha, "per_set": args.inputs,
                      "backbones": sorted(stats), "checks": n, "problems": problems})
        return finish(problems, f"{n} input pairs, {len(stats)} backbone(s)")

    # ------------------------------------------------------------- tree
    problems, summary, tar_cache = [], {}, {}
    from collections import defaultdict
    versions_seen = defaultdict(list)
    if not args.backbone and os.path.isdir(root):
        stray = sorted(set(os.listdir(root)) - set(spec["backbones"])
                       - {f for f in os.listdir(root) if f.startswith("verify_")})
        if stray:
            problems.append(f"{root}: unexpected entries {stray}")
    for name in names:
        print(f"{name} {spec['backbones'][name]['size_label']}", flush=True)
        summary[name] = V.verify_backbone(spec, spec_sha, run["shards"], root, name,
                                          args.quick, args.allow_test, tar_cache,
                                          versions_seen, problems)
        for g, opts in summary[name]["geometries"].items():
            for o, r in opts.items():
                print(f"  {g:<11} {o:<13} {r['set']:<11} {r['clean']}/{r['tars']} tars clean"
                      f"  {r['rows']:>8,} rows", flush=True)
        print(f"  widths {summary[name]['widths']}  commits "
              f"{[c[:8] for c in summary[name]['commits']]}  keys in every geometry "
              f"{summary[name].get('keys_in_every_geometry')}", flush=True)
    V.check_versions(versions_seen, problems)
    full = not args.quick and not args.backbone
    write_report(os.path.join(root, "verify_report.json" if full else
                              "verify_report_partial.json"),
                 {"checked": stamp, "spec_sha256": spec_sha, "quick": args.quick,
                  "backbones": names, "allow_test": args.allow_test,
                  "versions": [json.loads(v) for v in versions_seen],
                  "problems": problems, "summary": summary})
    return finish(problems, f"{len(names)} backbone(s)"
                  f"{' (quick: no hashes, content scan or option comparison)' if args.quick else ''}")


if __name__ == "__main__":
    sys.exit(main())