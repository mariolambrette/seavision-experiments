#!/usr/bin/env python3
"""The v3 winners (schedule WP27; project doc "WP27 config decisions"). Thin:
the work is in evaluate/winners.py.

    python experiments/v3_winners/run.py --choose
    python experiments/v3_winners/run.py --backbone bioclip2
    python experiments/v3_winners/run.py --summary

--choose, once all eight searches and the four text steps are finished: the
three backbones for retraining, written to chosen.json beside this script and,
with the scores, to choice.json in the results. Commit chosen.json before
anything else.

--backbone scores one backbone's results on the test set, once: first each is
scored again on validation, where every stored number must come out the same,
then on every test; then checks W1-W6 and the manifest, which closes the
folder. No score is printed before every check has passed. Killed at any
point, the same command carries on. One backbone per command.

--summary, once all eight are closed: validation and test side by side.

Refuses uncommitted changes (chosen.json among them), inputs whose sha256
differs from the search spec's, a spec value the code does not implement, a
choice other than the one the searches give, and a closed folder.
"""
from __future__ import annotations

import argparse
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import classify, search, text_step, winners  # noqa: E402
from evaluate.draws import sha256_file  # noqa: E402
from extract.provenance import device_info, git_state, versions  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def provenance(gs, spec, run_path, pins, dev=None):
    import scipy
    import sklearn
    v = versions()
    v.update({"python": platform.python_version(),
              "scikit-learn": sklearn.__version__, "scipy": scipy.__version__})
    return {"commit": gs["commit"], "dirty": gs["dirty"],
            "spec_sha256": spec.sha256,
            "search_spec_sha256": spec.search.sha256,
            "run_yaml_sha256": sha256_file(run_path), "inputs_sha256": pins,
            "versions": v, "device": device_info(dev) if dev else None}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_winners", "run.yaml"))
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--choose", action="store_true",
                      help="the three backbones for retraining")
    what.add_argument("--backbone", help="score its results on the test set")
    what.add_argument("--summary", action="store_true",
                      help="validation and test side by side")
    ap.add_argument("--device", help="overrides run.yaml's device")
    args = ap.parse_args(argv)
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    run = load_yaml_strict(args.run)
    try:
        path = os.path.join(ROOT, run["spec"])
        # the spec's own paths are relative to the repository it sits in
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(path))))
        spec = winners.Spec(path, repo)
        search_run = load_yaml_strict(os.path.join(repo, run["search_run"]))
        if args.summary:
            return summary(spec, run["out"])
        found = winners.all_finished(spec, search_run)
        if args.choose:
            return choose(args, spec, found, run["out"], gs)
        return score(args, spec, search_run, found, run, gs)
    except search.SearchError as e:
        sys.exit(f"\nNOT DONE: {e}")


def choose(args, spec, found, out, gs):
    pins = {b: f["sha256"] for b, f in found.items()}
    chosen, table = winners.write_choice(
        spec, found, out, provenance(gs, spec, args.run, pins))
    print("validation (mean balanced area, SD):")
    for i, b in enumerate(table["order"], 1):
        s = table["scores"][b]["text_off"]
        mark = "chosen" if b in chosen["chosen"] else \
            "tied with the third" if b in chosen["tied_with_third"] else ""
        print(f"  {i}  {b:18s} {s['mean_balanced']:.4f} "
              f"({s['sd_balanced']:.4f})  {mark}")
    same = table["per_crop"]["same_three"]
    print("weighted per crop, the three would be "
          + ("the same" if same else ", ".join(table["per_crop"]["chosen"])))
    print(f"written: {winners.chosen_path(spec)} (commit it before any test "
          f"scoring) and {os.path.join(out, winners.TABLE)}")


def score(args, spec, search_run, found, run, gs):
    b = args.backbone
    if b not in found:
        raise winners.WinnersError(f"backbone {b!r}, not one of {list(found)}")
    chosen, sha = winners.lock(spec, found)
    pins = search.check_pins(spec.search, search_run)
    if len(spec.results(b)) > 1:
        pins["text_manifest_sha256"] = text_step.text_pin(spec.search,
                                                          search_run)
    pins.update(found[b]["sha256"], chosen_sha256_normalised=sha)
    classify.deterministic()                # before any CUDA work
    import torch
    dev = torch.device(args.device or run["device"])
    step = winners.Backbone(
        spec, search_run, b, os.path.join(run["out"], b), found[b], chosen,
        provenance(gs, spec, args.run, pins, dev), str(dev))
    print(f"{step.run_tests()} scorings made this run")
    out = step.close()
    if not out["passed"]:
        sys.exit(f"\nCHECKS FAILED: see {out['path']}")
    for r, x in out["report"]["results"].items():
        v, t = x["validation"], x["tests"]["main"]
        print(f"  {r:10} area: validation {v['mean_balanced']:.4f} "
              f"(SD {v['sd_balanced']:.4f}), test {t['mean_balanced']:.4f} "
              f"(SD {t['sd_balanced']:.4f})")
        for name, tests in (("per k", [f"k{k}" for k in spec.ks]),
                            ("33 species" if spec.expected(winners.CURVE) == 33
                             else "k = 100 set", [winners.CURVE])):
            print(f"  {'':10} {name}: " + ", ".join(
                f"k={k} {m:.3f} ({x['tests'][n]['species']})" for n in tests
                for k, m in zip(x["tests"][n]["ks"],
                                x["tests"][n]["by_k"]["recall"]["mean"])))
    print(f"complete: {out['path']}")


def summary(spec, out):
    doc = winners.write_summary(spec, out)
    print(f"{'':18} {'':10} validation (SD)    test (SD)")
    for b in doc["order_on_validation"]:
        for r, x in doc["areas"][b].items():
            (v, vs), (t, ts) = x["validation"], x["test"]
            print(f"{b:18} {r:10} {v:.4f} ({vs:.4f})    {t:.4f} ({ts:.4f})"
                  + ("  chosen" if b in doc["chosen"] and r == "text_off"
                     else ""))
    print("order on test: " + ", ".join(doc["order_on_test"]))
    print("written: " + ", ".join(os.path.join(out, f)
                                  for f in winners.SUMMARY))


if __name__ == "__main__":
    main()
