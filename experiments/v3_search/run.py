#!/usr/bin/env python3
"""Score configurations for the v3 search (schedule WP25; project doc "WP25
config decisions"). Thin: the work is in evaluate/search.py.

    python experiments/v3_search/run.py --backbone clip_laion2b --step1
    python experiments/v3_search/run.py --config cfg.json --step search
    python experiments/v3_search/run.py --backbone clip_laion2b --search

One backbone per command. Each configuration is scored on the spec's job
(main-validation) and written as the backbone's next trial in
<out>/<backbone>/ (run.yaml); one already scored is reported, not rescored.
trials_index.csv is rewritten from the trial files after every trial.

--search (WP25b code part 3) runs the TPE search over step 2's readouts to
the spec's 500 asks; killed, it resumes from its records when the same
command is run again (evaluate.search.run_search). Step 2's choice comes
from code part 4: until then --search refuses.

Refuses uncommitted changes, inputs whose sha256 differs from the spec
(the tree manifest among them), a spec value the code does not implement,
a malformed configuration, text rules (until the text extraction exists),
and a backbone whose search is complete. A tree-route configuration reads
WP16's tree through evaluate.taxonomy.load().
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import classify, search  # noqa: E402
from evaluate.draws import sha256_file  # noqa: E402
from extract.provenance import device_info, git_state, versions  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def provenance(gs, spec, run_path, pins, dev):
    import optuna
    import scipy
    import sklearn
    v = versions()
    v.update({"python": platform.python_version(),
              "scikit-learn": sklearn.__version__, "scipy": scipy.__version__,
              "optuna": optuna.__version__})
    return {"commit": gs["commit"], "dirty": gs["dirty"],
            "spec_sha256": spec.sha256,
            "run_yaml_sha256": sha256_file(run_path),
            "inputs_sha256": pins, "versions": v, "device": device_info(dev)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_search", "run.yaml"))
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--step1", action="store_true",
                      help="the spec's default configuration "
                      "(with --backbone)")
    what.add_argument("--config", help="a JSON file holding one configuration")
    what.add_argument("--search", action="store_true",
                      help="the TPE search, or its resumption (with "
                      "--backbone)")
    ap.add_argument("--backbone")
    ap.add_argument("--step", default="search", choices=search.STEPS)
    ap.add_argument("--device", help="overrides run.yaml's device")
    args = ap.parse_args(argv)

    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    run = load_yaml_strict(args.run)
    try:
        spec_path = os.path.join(ROOT, run["spec"])
        # the spec's own paths are relative to the repository it sits in
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(spec_path))))
        spec = search.Spec(spec_path, repo)
        if args.search:
            return run_search(args, run, spec, gs)
        if args.step1:
            if not args.backbone:
                sys.exit("--step1 needs --backbone")
            cfg, step = spec.default(args.backbone), "step1"
        else:
            with open(args.config, encoding="utf-8") as fh:
                cfg = json.load(fh)
            step = args.step
            if args.backbone and args.backbone != cfg.get("backbone"):
                sys.exit("--backbone differs from the configuration's")
        search.check_config(cfg, spec)
        pins = search.check_pins(spec, run)
        classify.deterministic()            # before any CUDA work
        import torch
        dev = torch.device(args.device or run["device"])
        job = search.Job(spec, run, spec.job)
        route = (search.job_route(spec, run, job) if cfg["route"] == "tree"
                 else None)
        folder = os.path.join(run["out"], cfg["backbone"])
        rec, reused = search.run_trial(
            cfg, step, spec, job, search.Vectors(spec, run), folder,
            provenance(gs, spec, args.run, pins, dev), str(dev), route)
        search.write_index(folder)
    except search.SearchError as e:
        sys.exit(f"\nNOT SCORED: {e}")
    s = rec["scores"]
    print(f"{'already scored, trial' if reused else 'trial'} {rec['trial']} "
          f"({rec['step']}): {search.canonical(rec['config'])}")
    print(f"  balanced area {s['mean_balanced']:.4f} "
          f"(SD {s['sd_balanced']:.4f}); per crop {s['mean_crop']:.4f} "
          f"(SD {s['sd_crop']:.4f})")
    if not reused:
        t = rec["timings"]
        print(f"  {t['vectors_s']:.1f} s reading and processing, "
              f"{t['rule_and_score_s']:.1f} s rule and scoring")
    print(f"  {search.trial_path(folder, rec['trial'], rec['config_id'])}")


def run_search(args, run, spec, gs):
    """--search: the driver, wired (the work is in evaluate/search.py)."""
    if not args.backbone:
        sys.exit("--search needs --backbone")
    folder = os.path.join(run["out"], args.backbone)
    readouts = search.step2_choice(folder, spec)      # code part 4
    pins = search.check_pins(spec, run)
    classify.deterministic()                # before any CUDA work
    import torch
    dev = torch.device(args.device or run["device"])
    job = search.Job(spec, run, spec.job)
    route = search.job_route(spec, run, job)        # both routes are searched
    prov = provenance(gs, spec, args.run, pins, dev)
    done = search.run_search(
        spec, args.backbone, readouts, folder, prov,
        search.trial_scorer(spec, job, search.Vectors(spec, run), folder,
                            prov, str(dev), route), log=print)
    print(f"{done['asks']} asks this run ({done['scored']} scored, "
          f"{done['repeats']} repeats); {len(done['discarded'])} .part "
          f"files discarded; all {spec.search['trials']} asks recorded")


if __name__ == "__main__":
    main()
