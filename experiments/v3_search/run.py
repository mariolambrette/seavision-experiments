#!/usr/bin/env python3
"""Score configurations for the v3 search (schedule WP25; project doc "WP25
config decisions"). Thin: the work is in evaluate/search.py.

    python experiments/v3_search/run.py --backbone dinov2_vitl14_reg --step1
    python experiments/v3_search/run.py --backbone dinov2_vitl14_reg --step2
    python experiments/v3_search/run.py --backbone dinov2_vitl14_reg --search
    python experiments/v3_search/run.py --backbone dinov2_vitl14_reg --rerun 57
    python experiments/v3_search/run.py --backbone bioclip2 --text

One backbone per command; only the procedure's own steps are scored (code
part 4: --config removed, so no configuration chosen by hand can enter a
backbone's ties). Each configuration is scored on the spec's job
(main-validation) and written as the backbone's next trial in
<out>/<backbone>/ (run.yaml); one already scored is reported, not rescored.
trials_index.csv is rewritten from the trial files after every trial.

--step1 scores the default configuration; --step2 (after step 1) every
readout at step 1's defaults under the four processing options (decision
12a); --search runs the TPE search over step 2's three readouts to the
spec's 500 asks, then the reruns, the winner's record and the search
manifest (decision 12b): search_manifest.json if checks M1-M6 pass, which
closes the folder, else search_manifest.failed.json. Killed at any point,
the same command resumes. --rerun rescores one recorded trial into
<backbone>/reruns/ and compares it exactly with its record (before the
manifest; M5 checks it too).

--text (a text backbone whose search is complete) runs the text step
(evaluate/text_step.py; spec procedure.text_step): every zero-shot
configuration and the 9 blends into the winner, then their reruns, full
records and manifest, into <out_text>/<backbone>/. It changes nothing in the
search's folder, and its results choose nothing. Resumed by the same command.

Refuses uncommitted changes, inputs whose sha256 differs from the spec
(the tree manifest among them), a spec value the code does not implement,
and a backbone whose search is complete or whose manifest failed. All eight
backbones run the same image-only search. A tree-route configuration reads
WP16's tree through evaluate.taxonomy.load().
"""
from __future__ import annotations

import argparse
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import classify, search, text_step  # noqa: E402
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
                      help="the spec's default configuration")
    what.add_argument("--step2", action="store_true",
                      help="every readout under the four processing options "
                      "(after step 1)")
    what.add_argument("--search", action="store_true",
                      help="the TPE search, then the manifest; or their "
                      "resumption")
    what.add_argument("--rerun", type=int, metavar="TRIAL",
                      help="rescore one recorded trial and compare it")
    what.add_argument("--text", action="store_true",
                      help="the text step, after a text backbone's search; "
                      "or its resumption")
    ap.add_argument("--backbone")
    ap.add_argument("--device", help="overrides run.yaml's device")
    args = ap.parse_args(argv)
    if not args.backbone:
        sys.exit("--step1, --step2, --search, --rerun and --text need "
                 "--backbone")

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
        folder = os.path.join(run["out"], args.backbone)
        if args.search:
            return run_search(args, run, spec, gs, folder)
        if args.text:
            return run_text(args, run, spec, gs, folder)
        pins = search.check_pins(spec, run)
        classify.deterministic()            # before any CUDA work
        import torch
        dev = torch.device(args.device or run["device"])
        job = search.Job(spec, run, spec.job)
        prov = provenance(gs, spec, args.run, pins, dev)
        vec = search.Vectors(spec, run)
        if args.rerun is not None:
            return rerun(args, spec, run, job, vec, folder, prov, dev)
        if args.step2:
            done = search.run_step2(
                spec, args.backbone, folder,
                search.step2_scorer(spec, job, vec, folder, prov, str(dev)),
                log=print)
            search.write_index(folder)
            res = search.step2_result(search.read_records(folder), spec,
                                      args.backbone)
            print(f"{done['scored']} scored, {done['reused']} already scored;"
                  f" step 2 complete ({res['configurations']} "
                  f"configurations): kept {res['kept']}, tied with the "
                  f"third {res['tied_with_third']}")
            return
        cfg = spec.default(args.backbone)
        rec, reused = search.run_trial(cfg, "step1", spec, job, vec, folder,
                                       prov, str(dev))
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


def rerun(args, spec, run, job, vec, folder, prov, dev):
    """--rerun: one recorded trial rescored into reruns/ and compared."""
    recs = {r["trial"]: r for r in search.read_records(folder)}
    if args.rerun not in recs:
        raise search.SearchError(f"no trial {args.rerun} in {folder}")
    rec = recs[args.rerun]
    route = (search.job_route(spec, run, job) if rec["config"]["route"] ==
             "tree" else None)
    rr, reused = search.rerun_trial(rec, folder, prov, search.trial_rescorer(
        spec, job, vec, str(dev), route))
    diff = search.rerun_differs(rec, rr)
    print(f"{'already rerun' if reused else 'rerun'}: trial {args.rerun}: "
          f"{'identical in every draw' if not diff else f'DIFFERS at {diff}'}")
    print(f"  {search.rerun_path(folder, args.rerun, rec['config_id'])}")


def run_search(args, run, spec, gs, folder):
    """--search: the driver, then the manifest (the work is in
    evaluate/search.py)."""
    readouts = search.step2_choice(folder, spec, args.backbone)
    pins = search.check_pins(spec, run)
    classify.deterministic()                # before any CUDA work
    import torch
    dev = torch.device(args.device or run["device"])
    job = search.Job(spec, run, spec.job)
    route = search.job_route(spec, run, job)        # both routes are searched
    prov = provenance(gs, spec, args.run, pins, dev)
    vec = search.Vectors(spec, run)
    done = search.run_search(
        spec, args.backbone, readouts, folder, prov,
        search.trial_scorer(spec, job, vec, folder, prov, str(dev), route),
        log=print)
    print(f"{done['asks']} asks this run ({done['scored']} scored, "
          f"{done['repeats']} repeats); {len(done['discarded'])} .part "
          f"files discarded; all {spec.search['trials']} asks recorded")
    out = search.close_search(
        spec, args.backbone, folder, prov,
        search.trial_rescorer(spec, job, vec, str(dev), route),
        search.trial_predictor(spec, job, vec, str(dev), route), log=print)
    if not out["passed"]:
        sys.exit(f"\nMANIFEST CHECKS FAILED: see {out['path']}")
    print(f"search complete: {out['path']}")


def run_text(args, run, spec, gs, folder):
    """--text: the text step, then its manifest (the work is in
    evaluate/text_step.py)."""
    text_step.require_text_backbone(spec, args.backbone)
    pins = text_step.check_pins(spec, run, args.backbone)
    classify.deterministic()                # before any CUDA work
    import torch
    dev = torch.device(args.device or run["device"])
    job = search.Job(spec, run, spec.job)
    step = text_step.Step(
        spec, args.backbone, os.path.join(run["out_text"], args.backbone),
        folder, provenance(gs, spec, args.run, pins, dev), job,
        search.Vectors(spec, run),
        text_step.Text(spec, run, args.backbone, job.species),
        search.job_route(spec, run, job), str(dev))
    print(f"{step.run(log=print)} configurations scored this run")
    out = step.close(log=print)
    if not out["passed"]:
        sys.exit(f"\nMANIFEST CHECKS FAILED: see {out['path']}")
    r = out["report"]
    for name, x in r["results"].items():
        by_k = ", ".join(f"k={k} {v:.3f}" for k, v in zip(r["ks"],
                                                          x["recall_by_k"]))
        print(f"  {name:10} balanced area {x['mean_balanced']:.4f} "
              f"(SD {x['sd_balanced']:.4f}); recall {by_k}")
    c = r["text_on_against_text_off"]
    print(f"  text on - text off: {c['mean_difference']:+.4f} "
          f"(SE {c['se']:.4f}){', tied' if c['tied'] else ''}")
    print(f"text step complete: {out['path']}")


if __name__ == "__main__":
    main()
