#!/usr/bin/env python3
"""Checks of step 2, the reruns, the winner's record and the search manifest
(evaluate/search.py "step 2, reruns, winner and manifest";
experiments/v3_search/run.py --step2, --rerun, --search; schedule WP25b,
code part 4; project doc "WP25 config decisions", decisions 12a, 12b and 14,
and the five points agreed with Mario on 9 December 2026; decision 11b as
amended on 14 December 2026 in M3, M4 and the counts), with every answer
worked out by hand or by a second, independent implementation.

  1  spec        procedure.step2_readouts and every field of `record`
                 changed, added or removed: refused
  2  step 2      its configurations by hand: 20 for the world's five-readout
                 backbone, 36 for a nine-readout backbone and 20 for SigLIP 2
                 (the real spec, nothing scored); step 1's among them once
  3  choice      each readout's best of four, the best three and the readout
                 tied with the third, by hand (equal means: the earliest
                 trial); refused until complete, and on records not step 2's
  4  step 2 run  scored for real on the world: refused before step 1, step 1
                 reused, killed and resumed, in step2_configs order, the
                 planted readouts first; run.py --step1, --step2; the text
                 backbones refused everywhere (point 4)
  5  rerun set   by hand on a small case (trials adding nothing skipped,
                 values never scored listed; point 5); on a whole search, the
                 set's properties checked independently
  6  reruns      kept in reruns/, outside trials/, the index and the ties
                 (point 2); kept on a second call; refusals; read_reruns'
                 refusals; differences by hand; real reruns on the world
                 exact on both routes; run.py --rerun
  7  winner      the winner's record for real on the world (point 3): rows by
                 hand, probabilities rebuilt independently, the summed
                 columns reproducing rank_scores' summed recall exactly, the
                 same bytes twice; M6 passes, and fails on winner/ tampered
  8  manifest    a whole stand-in search closed: every check passes, the
                 contents by hand, the folder closed (every step refused);
                 killed during the reruns and resumed (reruns kept); an
                 unfinished search refused, nothing written
  9  checks      each of M1-M6 shown to fail on records broken for it, and
                 to pass on the unbroken ones (M3: a replaced ask's
                 suggestion, its trial, its draws, and an ask that should
                 have been replaced; M4: a configuration twice in the
                 search); a failed manifest written as
                 search_manifest.failed.json, the backbone refused after it;
                 end to end, M1, M3, M4 and the index failing before any
                 rerun, and M1 (on a rerun) and M6 after them

The stand-in records (groups 5, 6, 8, 9) carry decision 5's numbers in
their shapes with made-up values (tests/test_search_driver.py's planted
stand-in areas): a real 500-ask search on the world would take hours. Part 5
runs the whole procedure for real.

    python tests/test_search_manifest.py
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np
import optuna
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import classify as K  # noqa: E402
from evaluate import metrics as M  # noqa: E402
from evaluate import search as S  # noqa: E402
from search_world import build, cfg_of  # noqa: E402
from test_search_driver import Kill, standin_value  # noqa: E402

FAILS = []
SPEC = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
ARRAYS = ["cls@1", "patch_mean@1", "cls@2", "patch_mean@2", "final"]
PROCS = [("none", "none"), ("none", "whitening"), ("survey", "none"),
         ("survey", "whitening")]
NO_TREE = ("labelprop", "zeroshot")


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    """True if fn raises exc (with text in its message); SystemExit too."""
    try:
        fn()
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return isinstance(e, exc) and (text is None or text in str(e))
    return False


def attempt(fn):
    try:
        return fn(), None
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"


def guarded(name, fn):
    _, err = attempt(fn)
    if err:
        check(f"{name}: ran to the end", False, err)


# ------------------------------------------------------------ stand-ins
def prov_for(spec):
    """A full provenance, as run.py writes it (M1 compares these)."""
    return {"commit": "abc123", "dirty": False,
            "versions": {"optuna": optuna.__version__, "torch": "2.x"},
            "spec_sha256": spec.sha256, "run_yaml_sha256": "r" * 64,
            "inputs_sha256": {"draws_manifest_sha256": "d" * 64},
            "device": {"device": "cpu"}}


def full_scores(cfg, shift=0.0):
    """Decision 5's numbers in their shapes (species arrays over one class),
    with the planted stand-in's areas; per crop 0.05 lower."""
    a = [x + shift for x in standin_value(cfg)]
    c = [x - 0.05 for x in a]
    z2 = [[0.0] * 4 for _ in range(10)]
    z3 = [[[0.0]] * 4 for _ in range(10)]
    return {"species_balanced": z3, "species_crop": z3,
            "macro_balanced": z2, "macro_crop": z2, "top3_balanced": z2,
            "areas_balanced": a, "areas_crop": c,
            "mean_balanced": float(np.mean(a)),
            "sd_balanced": float(np.std(a, ddof=1)),
            "mean_crop": float(np.mean(c)), "sd_crop": float(np.std(c, ddof=1))}


def timings(cfg):
    """Made-up timings: 1 s reading; 2 s direct, 10 s tree (sums by hand)."""
    return {"vectors_s": 1.0,
            "rule_and_score_s": 10.0 if cfg["route"] == "tree" else 2.0,
            "per_k_s": {}, "start": "s", "end": "e"}


def full_record(folder, cfg, step, job, prov, fields=None):
    recs = S.read_records(folder)
    rec = {"trial": max((r["trial"] for r in recs), default=-1) + 1,
           "step": step, "job": job, "config": cfg,
           "config_id": S.config_id(cfg), "scores": full_scores(cfg),
           "timings": timings(cfg), "provenance": prov}
    if fields is not None:
        rec["search"] = fields
    S.write_record(folder, rec)
    return rec


def full_scorer(folder, job, prov):
    def score(cfg, fields):
        return full_record(folder, cfg, "search", job, prov, fields)
    return score


def standin_rescore(calls=None, kill_at=None, drift=None):
    """rescore(cfg) for close_search: the stand-in's own numbers (so M5
    passes), counting calls; kill_at raises Kill on that call; drift(cfg)
    -> True moves one area of draw 3 by one unit in the last place."""
    n = [0]

    def rescore(cfg):
        n[0] += 1
        if kill_at is not None and n[0] == kill_at:
            raise Kill(n[0])
        if calls is not None:
            calls.append(S.config_id(cfg))
        s = full_scores(cfg)
        if drift is not None and drift(cfg):
            a = s["areas_balanced"]
            a[3] = float(np.nextafter(a[3], 1.0))
            s["mean_balanced"] = float(np.mean(a))   # as the real scorer
            s["sd_balanced"] = float(np.std(a, ddof=1))
        return s, timings(cfg)
    return rescore


def standin_predict(calls=None):
    def predict(cfg):
        if calls is not None:
            calls.append(S.config_id(cfg))
        rank = {"genus": {"summed": {"areas_balanced": [0.5] * 10},
                          "ancestors": {"areas_balanced": [0.4] * 10}}}
        return rank, (["draw", "k", "key"], [[0, 1, "a"], [0, 5, "b"]])
    return predict


def build_base(spec, tmp, prov):
    """Steps 1 and 2 and a whole 500-ask search, stand-in records in the
    real layout: trial 0 step 1, trials 1-19 step 2 in step2_configs order,
    then the driver's asks over step 2's choice."""
    folder = os.path.join(tmp, "base", "fake")
    full_record(folder, spec.default("fake"), "step1", spec.job, prov)
    default = S.config_id(spec.default("fake"))
    for cfg in S.step2_configs(spec, "fake"):
        if S.config_id(cfg) != default:
            full_record(folder, cfg, "step2", spec.job, prov)
    choice = S.step2_choice(folder, spec, "fake")
    S.run_search(spec, "fake", choice, folder, prov,
                 full_scorer(folder, spec.job, prov))
    return folder, choice


def indep_values(cfg, kept):
    """A configuration's (setting, value) pairs, written from decision 11a
    (not the code's walk), keeping a readout only if kept."""
    r = cfg["rule"]
    out = {("geometry", cfg["geometry"]), ("enhancement", cfg["enhancement"]),
           ("tta", cfg["tta"]), ("rule", r["name"]),
           ("centring", cfg["centring"]), ("scaling", cfg["scaling"])}
    if cfg["readout"] in kept:
        out.add(("readout", cfg["readout"]))
    for k, v in r.items():
        if k != "name":
            out.add((f"{r['name']}_{k}" if r["name"] != "prototype"
                     else "prototype_T", v))
    if r["name"] not in NO_TREE:
        out.add(("route", cfg["route"]))
    return out


# ------------------------------------------------------------------ 1 spec
def test_spec(tmp):
    print("1 spec")
    sp = S.Spec(SPEC, ROOT)
    check("the real spec loads: step 2 and `record` as decided (12a, 12b)",
          sp.raw["procedure"]["step2_readouts"] == S.IMPLEMENTED_STEP2
          and sp.raw["record"] == {**S.IMPLEMENTED_RECORD,
                                   **S.IMPLEMENTED_RECORD_PART4})
    base = yaml.safe_load(open(SPEC, encoding="utf-8"))

    def refused(fn, text):
        s = copy.deepcopy(base)
        fn(s)
        p = os.path.join(tmp, "broken.yaml")
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(s, fh, sort_keys=False)
        return raises(lambda: S.Spec(p, ROOT), S.SearchError, text)
    missed = [k for k in S.IMPLEMENTED_STEP2 if k != "keep" and not refused(
        lambda s, k=k: s["procedure"]["step2_readouts"].__setitem__(k, "x"),
        "step2_readouts")]
    check("every step2_readouts field but keep changed: refused (3)",
          not missed, str(missed))
    check("keep 2 (a whole number, but not the decided 3): refused",
          refused(lambda s: s["procedure"]["step2_readouts"].__setitem__(
              "keep", 2), "step2_readouts"))
    check("a step2_readouts field added: refused", refused(
        lambda s: s["procedure"]["step2_readouts"].__setitem__("also", 1),
        "step2_readouts"))
    rec = {**S.IMPLEMENTED_RECORD, **S.IMPLEMENTED_RECORD_PART4}
    missed = [k for k in S.IMPLEMENTED_RECORD_PART4 if not refused(
        lambda s, k=k: s["record"].__setitem__(k, "x"), "record")]
    check("every part-4 field of `record` changed: refused (9)",
          not missed and len(S.IMPLEMENTED_RECORD_PART4) == 9
          and len(rec) == 11, str(missed))
    check("a field added to `record`: refused", refused(
        lambda s: s["record"].__setitem__("extra", 1), "record"))
    check("a field removed from `record`: refused", refused(
        lambda s: s["record"].pop("rerun_check"), "record"))
    check("the rerun check reverted to 7c's (winner, ties, random): refused",
          refused(lambda s: s["record"].__setitem__(
              "rerun_check", ["winner", "ties", "random_sample"]), "record"))


# ---------------------------------------------------------------- 2 step 2
def test_step2_configs(spec):
    print("2 step 2's configurations")
    got = S.step2_configs(spec, "fake")
    hand = [cfg_of(readout=a, centring=c, scaling=s, tta="none")
            for a in ARRAYS for c, s in PROCS]
    check("the world: 20, by hand (readouts in the extraction spec's order, "
          "then centring, then scaling; step 1's defaults otherwise)",
          got == hand and len(got) == 20)
    check("step 1's configuration among them exactly once",
          sum(c == spec.default("fake") for c in got) == 1)
    real = S.Spec(SPEC, ROOT)
    d = S.step2_configs(real, "dinov2_vitl14_reg")
    g = S.step2_configs(real, "siglip2_naflex")
    arr = real.backbones["dinov2_vitl14_reg"]["arrays"]
    check("a nine-readout backbone (real spec): 36; SigLIP 2: 20",
          len(d) == 36 and len(g) == 20 and len(arr) == 9
          and [c["readout"] for c in d[::4]] == arr
          and len({S.config_id(c) for c in d}) == 36)
    check("every one valid, at step 1's defaults but readout and processing",
          all(S.check_config(c, real) and {
              k: v for k, v in c.items()
              if k not in ("readout", "centring", "scaling")}
              == {k: v for k, v in real.default("dinov2_vitl14_reg").items()
                  if k not in ("readout", "centring", "scaling")} for c in d))
    check("an unknown backbone: refused", raises(
        lambda: S.step2_configs(spec, "nofish"), S.SearchError, "backbone"))


# ---------------------------------------------------------------- 3 choice
B_ = [0.60, 0.61, 0.62, 0.60, 0.61, 0.59, 0.60, 0.62, 0.61, 0.60]
C_ = [0.60, 0.60, 0.62, 0.61, 0.60, 0.59, 0.61, 0.61, 0.61, 0.60]


def hand_records(spec):
    """Steps 1-2 with designed areas. By hand: cls@2's best is survey /
    whitening (B + 0.2, mean 0.806); final's best is none / whitening and
    survey / none with identical areas (B + 0.1): equal means, the earliest
    (none / whitening, trial 17); patch_mean@2's best none / none (B - 0.2,
    0.406); cls@1's best survey / none (C - 0.2, 0.405); patch_mean@1's
    best none / none (B - 0.3). Kept: cls@2, final, patch_mean@2. Against
    the third: cls@1's differences are B - C (0, 0.01, 0, -0.01, 0.01, 0,
    -0.01, 0.01, 0, 0), mean 0.001 under 2 SE (0.0047): tied;
    patch_mean@1's are 0.1 every draw (SD 0): not tied."""
    plan = {"cls@1": {2: -0.2}, "patch_mean@1": {0: -0.3},
            "cls@2": {3: 0.2}, "patch_mean@2": {0: -0.2},
            "final": {1: 0.1, 2: 0.1, 0: 0.0}}
    other = {"cls@1": -0.3, "patch_mean@1": -0.4, "cls@2": 0.1,
             "patch_mean@2": -0.3, "final": -0.05}
    out, n = [], 1
    default = spec.default("fake")
    for a in ARRAYS:
        for j, (c, s) in enumerate(PROCS):
            cfg = cfg_of(readout=a, centring=c, scaling=s, tta="none")
            base = C_ if a == "cls@1" else B_
            areas = [x + plan[a].get(j, other[a]) for x in base]
            step = "step1" if cfg == default else "step2"
            out.append({"trial": 0 if step == "step1" else n, "step": step,
                        "job": spec.job, "config": cfg,
                        "config_id": S.config_id(cfg),
                        "scores": {"areas_balanced": areas,
                                   "mean_balanced": float(np.mean(areas))}})
            n += step == "step2"
    return sorted(out, key=lambda r: r["trial"])


def test_choice(spec):
    print("3 step 2's choice, by hand")
    recs = hand_records(spec)
    res = S.step2_result(recs, spec, "fake")
    best = {a: (v["best_trial"], v["best_processing"])
            for a, v in res["readouts"].items()}
    check("each readout's best of four, by hand (final: equal means, the "
          "earliest trial)", best == {
              "cls@1": (3, "survey/none"), "patch_mean@1": (5, "none/none"),
              "cls@2": (12, "survey/whitening"),
              "patch_mean@2": (13, "none/none"),
              "final": (17, "none/whitening")}, str(best))
    check("kept by hand, ranked: cls@2, final, patch_mean@2; tied with the "
          "third: cls@1", res["kept"] == ["cls@2", "final", "patch_mean@2"]
          and res["tied_with_third"] == ["cls@1"], str(res["kept"]))
    check("the choice in the extraction spec's order; 20 configurations; "
          "each readout's four trials and best mean",
          res["choice"] == ["cls@2", "patch_mean@2", "final"]
          and res["configurations"] == 20
          and res["readouts"]["final"]["trials"] == {
              "none/none": 0, "none/whitening": 17, "survey/none": 18,
              "survey/whitening": 19}
          and abs(res["readouts"]["cls@2"]["mean_balanced"] - 0.806) < 1e-12)
    srch = dict(recs[5], trial=20, step="search")
    check("search records play no part", S.step2_result(
        recs + [srch], spec, "fake") == res)
    bad = {
        "incomplete (19 of 20)": (recs[:-1], "19 of 20"),
        "a step-2 record not among step 2's configurations": (
            recs[:-1] + [dict(recs[-1], config=cfg_of(
                geometry="letterbox", tta="none"), config_id=S.config_id(
                    cfg_of(geometry="letterbox", tta="none")))],
            "not one of step 2's"),
        "step 1 recorded as step 2": (
            [dict(recs[0], step="step2")] + recs[1:], "step 1 is the default"),
        "step 1 not the default": (
            [dict(recs[1], step="step1")] + recs[2:] + [recs[0]],
            "step 1 is the default"),
        "a configuration twice": (recs + [dict(recs[3], trial=20)],
                                  "recorded again"),
        "a record on another job": (
            recs[:4] + [dict(recs[4], job="main-test")] + recs[5:],
            "not one of step 2's"),
    }
    for name, (rs, text) in bad.items():
        check(f"refused: {name}", raises(
            lambda: S.step2_result(rs, spec, "fake"), S.SearchError, text))


# ------------------------------------------------------------ 4 step 2 run
def test_step2_run(spec, run, root, tmp, prov):
    print("4 step 2 scored for real")
    job = S.Job(spec, run, spec.job)
    vec = S.Vectors(spec, run)
    folder = os.path.join(tmp, "s2", "fake")
    score = S.step2_scorer(spec, job, vec, folder, prov)
    check("refused before step 1 (the procedure's order), nothing written",
          raises(lambda: S.run_step2(spec, "fake", folder, score),
                 S.SearchError, "step 1 first")
          and not os.path.exists(os.path.join(folder, "trials")))
    r0, _ = S.run_trial(spec.default("fake"), "step1", spec, job, vec,
                        folder, prov)
    before = json.dumps(r0, sort_keys=True)
    calls = []

    def kill_after(cfg):
        if len(calls) == 6:
            raise Kill(6)
        out = score(cfg)
        calls.append(out[1])
        return out
    _, err = attempt(lambda: S.run_step2(spec, "fake", folder, kill_after))
    n_killed = len(S.read_records(folder))
    done = S.run_step2(spec, "fake", folder, score)
    recs = S.read_records(folder)
    want = [S.config_id(spec.default("fake"))] + [
        S.config_id(c) for c in S.step2_configs(spec, "fake")
        if c != spec.default("fake")]
    check("killed after 6 calls, then resumed by the same call: 19 scored "
          "in all, step 1 reused, never rescored",
          err is not None and "Kill" in err and n_killed == 7
          and done == {"scored": 13, "reused": 7}
          and json.dumps(recs[0], sort_keys=True) == before, str(done))
    check("trials 0-19: step 1, then step 2's other configurations in "
          "step2_configs order", [r["config_id"] for r in recs] == want
          and [r["step"] for r in recs] == ["step1"] + ["step2"] * 19
          and [r["trial"] for r in recs] == list(range(20)))
    res = S.step2_result(recs, spec, "fake")
    check("the planted readouts rank first: cls@2 (full signal), then final "
          "(half); the third has none", res["kept"][:2] == ["cls@2", "final"]
          and S.step2_choice(folder, spec, "fake") == res["choice"],
          f"{res['kept']}, tied {res['tied_with_third']}")
    check("a third call scores nothing", S.run_step2(
        spec, "fake", folder, score) == {"scored": 0, "reused": 20})
    # run.py
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_search"))
    import importlib
    R = importlib.import_module("run")
    out = os.path.join(tmp, "entry")
    rp = os.path.join(tmp, "run_entry.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(run, out=out), fh)
    real_gs = R.git_state
    R.git_state = lambda r: {"commit": "abc123", "dirty": False,
                             "status": [], "diff": None}
    try:
        check("run.py --step2 before --step1: refused", raises(
            lambda: R.main(["--run", rp, "--step2", "--backbone", "fake"]),
            SystemExit, "step 1 first"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--run", rp, "--step1", "--backbone", "fake"])
            R.main(["--run", rp, "--step2", "--backbone", "fake"])
        er = S.read_records(os.path.join(out, "fake"))
        check("run.py --step1 then --step2: the same 20 trials, the same "
              "choice, the index written", [r["config_id"] for r in er]
              == want and S.step2_result(er, spec, "fake")["kept"]
              == res["kept"] and "19 scored, 1 already scored" in
              buf.getvalue() and open(os.path.join(
                  out, "fake", "trials_index.csv")).read() == S.index_text(er))
        # the text backbones (point 4): a spec naming `fake` as one
        s = yaml.safe_load(open(run["spec"], encoding="utf-8"))
        s["rules"]["text_backbones"] = ["fake"]
        tp = os.path.join(root, "experiments", "v3_search",
                          "spec_text.yaml")    # its repository: run.py reads
                                               # the other specs from there
        with open(tp, "w", encoding="utf-8") as fh:
            yaml.safe_dump(s, fh, sort_keys=False)
        st = S.Spec(tp, root)
        tf = os.path.join(tmp, "text", "fake")
        cases = {
            "run_trial (step 1)": lambda: S.run_trial(
                st.default("fake"), "step1", st, job, vec, tf, prov),
            "run_step2": lambda: S.run_step2(st, "fake", folder, score),
            "step2_choice": lambda: S.step2_choice(folder, st, "fake"),
            "run_search": lambda: S.run_search(
                st, "fake", res["choice"], tf, prov, None),
            "close_search": lambda: S.close_search(
                st, "fake", tf, prov, None, None),
            "a rescore": lambda: S.trial_rescorer(st, job, vec)(
                st.default("fake")),
        }
        for name, fn in cases.items():
            check(f"a text backbone refused: {name}, nothing written",
                  raises(fn, S.SearchError, "text backbone")
                  and not os.path.exists(tf))
        rt = os.path.join(tmp, "run_text.yaml")
        with open(rt, "w", encoding="utf-8") as fh:
            yaml.safe_dump(dict(run, out=out, spec=tp), fh)
        check("... and by run.py (--step1, --search)", all(raises(
            lambda a=a: R.main(["--run", rt, a, "--backbone", "fake"]),
            SystemExit, "text backbone") for a in ("--step1", "--search")))
    finally:
        R.git_state = real_gs
    return folder, job, vec


# ------------------------------------------------------------- 5 rerun set
def test_rerun_set(spec, A, choice):
    print("5 the rerun set")
    kept = ["cls@2", "patch_mean@2", "final"]
    space = S.search_space(spec, "fake", kept)
    tw = {"name": "mlp", "width_fraction": 0.25, "alpha": 1e-4}
    hand = [cfg_of(readout="final", tta="none", centring="none",
                   scaling="none"),                                  # 0
            cfg_of(readout="cls@1", tta="none", centring="none",
                   scaling="whitening"),                             # 1
            cfg_of(geometry="letterbox", enhancement="clahe",
                   rule={"name": "probe", "C": 1.0}, route="tree"),  # 2
            None,                                                    # 3
            cfg_of(readout="final", tta="none", centring="none",
                   scaling="none", rule={"name": "knn", "T": 0.07}),  # 4
            cfg_of(readout="patch_mean@2", geometry="average", tta="none",
                   scaling="none", rule={"name": "prototype", "T": 0.7},
                   route="tree"),                                    # 5
            cfg_of(rule=tw),                                         # 6
            cfg_of(tta="none")]                                      # 7
    recs = []
    for i, c in enumerate(hand):
        if c is None:                    # trial 3: a repeat of trial 2
            recs.append({"trial": 3, "config": hand[2], "repeat_of": 2})
        else:
            recs.append({"trial": i, "config": c})
    chosen, covered, never = S.rerun_set(recs, 4, space, NO_TREE)
    # by hand: the winner (4) covers final, square_m10, none, none, knn,
    # knn_T 0.07, direct, centring none, scaling none; 0 adds prototype; 1
    # adds whitening (cls@1 is not kept); 2 adds cls@2, letterbox, clahe,
    # mirror, probe, probe_C 1.0, tree, survey; 3 is a repeat; 4 is the
    # winner; 5 adds patch_mean@2, average, prototype_T 0.7; 6 adds mlp and
    # its two settings; 7 adds nothing. 25 values held of 41; never held:
    # distort, square_m00, lda, labelprop, probe_C 0.1 and 10, mlp width
    # 1.0, mlp alpha 1e-5 and 1e-3, knn_T 0.007 and 0.7, labelprop_K 10,
    # 30 and 100, prototype_T 0.007 and 0.07: 16
    hand_never = sorted([
        ("geometry", "distort"), ("geometry", "square_m00"), ("rule", "lda"),
        ("rule", "labelprop"), ("probe_C", 0.1), ("probe_C", 10.0),
        ("mlp_width_fraction", 1.0), ("mlp_alpha", 1e-05),
        ("mlp_alpha", 0.001), ("knn_T", 0.007), ("knn_T", 0.7),
        ("labelprop_K", 10), ("labelprop_K", 30), ("labelprop_K", 100),
        ("prototype_T", 0.007), ("prototype_T", 0.07)],
        key=lambda kv: (kv[0], str(kv[1])))
    check("by hand: the winner, then 0, 1, 2, 5, 6 (3 a repeat, 7 adds "
          "nothing)", chosen == [4, 0, 1, 2, 5, 6], str(chosen))
    check("by hand: 25 values covered of 41; the 16 never scored listed",
          covered == 25 and never == hand_never
          and sum(len(v) for v in space.values()) == 41, str(never))
    check("the encoding's values (code) equal decision 11a's (independent) "
          "for every hand configuration", all(
              S.setting_values(c, space, NO_TREE) == indep_values(c, kept)
              for c in hand if c is not None))
    # on a whole search: the set's properties, checked independently
    recs = S.read_records(A)
    win, _ = S.winner_and_ties(A, spec.job)
    sp = S.search_space(spec, "fake", choice)
    chosen, covered, never = S.rerun_set(recs, win["trial"], sp, NO_TREE)
    scored = [r for r in recs if "repeat_of" not in r]
    vals = {r["trial"]: indep_values(r["config"], choice) for r in scored}
    target = set().union(*vals.values())
    cov, ok, last = set(vals[chosen[0]]), chosen[0] == win["trial"], -1
    for t in chosen[1:]:
        for r in scored:                 # nothing skipped that would add
            if last < r["trial"] < t and vals[r["trial"]] - cov:
                ok = False
        ok &= t > last and bool(vals[t] - cov)
        cov |= vals[t]
        last = t
    every = {(k, v) for k, lst in sp.items() for v in lst}
    check("a whole search: the winner first, then trials in order each "
          "adding a value, none passed over that would add one, every value "
          "held covered, the rest listed as never scored", ok
          and cov == target and covered == len(target)
          and set(map(tuple, never)) == every - target
          and all("repeat_of" not in by for by in [
              {r["trial"]: r for r in recs}[t] for t in chosen]),
          f"{len(chosen)} reruns ({sum(1 for t in chosen if {r['trial']: r for r in recs}[t]['config']['route'] == 'tree')} tree), "
          f"{len(never)} values never scored")
    return chosen


# --------------------------------------------------------------- 6 reruns
def test_reruns(spec, A, tmp, prov, s2folder, job, vec, run):
    print("6 reruns")
    d = os.path.join(tmp, "rr", "fake")
    shutil.copytree(A, d)
    recs = S.read_records(d)
    index = open(os.path.join(d, "trials_index.csv")).read()
    win, ties = S.winner_and_ties(d, spec.job)
    rec = [r for r in recs if r["step"] == "search"
           and "repeat_of" not in r][0]
    calls = []
    rr, reused = S.rerun_trial(rec, d, prov, standin_rescore(calls))
    path = S.rerun_path(d, rec["trial"], rec["config_id"])
    check("a rerun written to reruns/<trial>_<config id>.json, holding its "
          "original's trial, configuration and numbers, and the provenance",
          not reused and path == os.path.join(
              d, "reruns", f"{rec['trial']:05d}_{rec['config_id']}.json")
          and os.path.exists(path) and calls == [rec["config_id"]]
          and rr["rerun_of"] == rec["trial"] and rr["config"] == rec["config"]
          and rr["scores"]["areas_balanced"] == rec["scores"]["areas_balanced"]
          and rr["provenance"] == prov and not os.path.exists(path + ".part"))
    check("... outside trials/: the records, the index, the winner and its "
          "ties unchanged", S.read_records(d) == recs and S.winner_and_ties(
              d, spec.job) == (win, ties) and S.index_text(S.read_records(d))
          == index)
    again, reused = S.rerun_trial(rec, d, prov, standin_rescore(calls))
    check("a trial already rerun: its rerun returned, nothing rescored",
          reused and again == rr and len(calls) == 1)
    rep = [r for r in recs if "repeat_of" in r][0]
    check("refused: rerunning a repeat (it holds no numbers)", raises(
        lambda: S.rerun_trial(rep, d, prov, standin_rescore()),
        S.SearchError, "is a repeat"))
    check("rerun_differs: none for the same numbers; by hand, draw 3 of the "
          "balanced areas and draw 0 per crop", S.rerun_differs(rec, rr) == []
          and S.rerun_differs(rec, {"scores": dict(
              rr["scores"], areas_balanced=[x + (i == 3) for i, x in
                                            enumerate(rr["scores"]
                                                      ["areas_balanced"])],
              areas_crop=[x - (i == 0) for i, x in enumerate(
                  rr["scores"]["areas_crop"])])}) == [
                      ("areas_balanced", 3), ("areas_crop", 0)])
    rdir = os.path.join(d, "reruns")

    def planted(name, doc):
        e = os.path.join(tmp, "rr_" + name.replace(" ", "_"), "fake")
        shutil.copytree(d, e)
        with open(os.path.join(e, "reruns", doc[0]), "w") as fh:
            json.dump(doc[1], fh)
        return e
    other = recs[3]
    cases = {
        "a rerun under another trial's name": (
            f"{other['trial']:05d}_{rr['config_id']}.json", rr, "holds"),
        "a rerun whose id is not its configuration's": (
            os.path.basename(path), dict(rr, config=other["config"]),
            "config_id"),
        "a trial rerun twice": (
            f"{rec['trial']:05d}_{other['config_id']}.json",
            dict(rr, config=other["config"], config_id=other["config_id"]),
            "rerun twice"),
    }
    for name, (fname, doc, text) in cases.items():
        check(f"read_reruns refuses: {name}", raises(
            lambda: S.read_reruns(planted(name, (fname, doc))),
            S.SearchError, text))
    with open(os.path.join(rdir, "00999_x.json.part"), "w") as fh:
        fh.write("{")
    check("a .part in reruns/ is not read, and is discarded",
          len(S.read_reruns(d)) == 1 and "00999_x.json.part" in
          S.discard_parts(d) and not os.listdir(rdir) == [])
    # real reruns on the world: direct and tree, exact
    route = S.job_route(spec, run, job)
    f2 = os.path.join(tmp, "realrr", "fake")
    for cfg in (cfg_of(rule={"name": "knn", "T": 0.07}),
                cfg_of(rule={"name": "prototype", "T": 0.07}, route="tree"),
                cfg_of(rule={"name": "probe", "C": 1.0}, route="tree")):
        S.run_trial(cfg, "search", spec, job, vec, f2, prov, "cpu", route)
    res = [S.rerun_trial(r, f2, prov, S.trial_rescorer(spec, job, vec, "cpu",
                                                      route))[0]
           for r in S.read_records(f2)]
    check("real reruns (soft k-NN direct; prototype and probe on the tree): "
          "identical in every draw, both areas", all(
              S.rerun_differs(o, r) == [] for o, r in zip(
                  S.read_records(f2), res)) and len(res) == 3)
    # run.py --rerun on step 2's real records
    import importlib
    R = importlib.import_module("run")
    rp = os.path.join(tmp, "run_rr.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(run, out=os.path.dirname(s2folder)), fh)
    real_gs = R.git_state
    R.git_state = lambda r: {"commit": "abc123", "dirty": False,
                             "status": [], "diff": None}
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--run", rp, "--rerun", "7", "--backbone", "fake"])
        check("run.py --rerun 7: identical, written to reruns/",
              "identical in every draw" in buf.getvalue() and
              [r["rerun_of"] for r in S.read_reruns(s2folder)] == [7])
        check("run.py --rerun of a trial not recorded: refused", raises(
            lambda: R.main(["--run", rp, "--rerun", "99", "--backbone",
                            "fake"]), SystemExit, "no trial 99"))
        rp2 = os.path.join(tmp, "run_rr2.yaml")
        with open(rp2, "w", encoding="utf-8") as fh:
            yaml.safe_dump(dict(run, out=os.path.dirname(f2)), fh)
        shutil.rmtree(os.path.join(f2, "reruns"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--run", rp2, "--rerun", "2", "--backbone", "fake"])
        check("run.py --rerun 2 (a probe on the tree route): the job's route "
              "given, identical", "identical in every draw" in buf.getvalue()
              and [r["rerun_of"] for r in S.read_reruns(f2)] == [2])
    finally:
        R.git_state = real_gs


# --------------------------------------------------------------- 7 winner
def test_winner(spec, run, s2folder, job, vec, tmp, prov):
    print("7 the winner's record (real, on the world)")
    route = S.job_route(spec, run, job)
    predict = S.trial_predictor(spec, job, vec, "cpu", route)
    nq = sum(len(dr["q_rows"]) for dr in job.draws)
    ranks = spec.route_ranks[:-1]
    for cfg in (cfg_of(tta="none"),
                cfg_of(rule={"name": "knn", "T": 0.07}, route="tree")):
        rank, (cols, rows) = predict(cfg)
        X = vec(cfg, job)
        check(f"{cfg['rule']['name']}, {cfg['route']}: one row per draw, k "
              "and query, in that order; the columns",
              len(rows) == nq * 4 and cols == [
                  "draw", "k", "key", "species", "deployment", "top1", "top2",
                  "top3", "top4", "top5", "p1", "p2", "p3", "p4", "p5"]
              + [f"{r}_summed" for r in ranks]
              and [(r[0], r[1]) for r in rows[:1]] == [(0, 1)]
              and rows[-1][:2] == [9, 50], f"{len(rows)} rows")
        ok_top, ok_p, ok_sum = True, True, True
        results = {}
        cls = {sp: i for i, sp in enumerate(job.species)}
        tx = route.taxa(len(ranks) - 1)          # genus
        pos = 0
        for d, dr in enumerate(job.draws):
            for k in job.ks:
                n = len(dr["q_rows"])
                block = rows[pos:pos + n]
                pos += n
                S_, P_ = S._scores(cfg, spec, job, X, d, k,
                                   None, route, "cpu")
                order = K.ranked(S_, P_, neg_inf=cfg["route"] == "tree")
                lp = S.species_log_probabilities(cfg, S_, k)
                for i, row in enumerate(block):
                    ok_top &= row[5:10] == [job.species[c] for c in
                                            order[i, :5]]
                    ok_top &= row[2] == job.pool_keys[dr["q_rows"][i]] and \
                        row[3] == job.species[dr["q_true"][i]]
                    p = [float(x) for x in row[10:15]]
                    ok_p &= p == sorted(p, reverse=True) and sum(p) <= 1 + 1e-12
                    ok_p &= abs(p[0] - float(np.exp(lp[i, order[i, 0]]))) \
                        < 1e-15
                hit = np.array([tx[1].index(row[-1]) == tx[0][cls[row[3]]]
                                for row in block], np.int64)
                results[(d, k)] = (hit, np.array([cls[r[3]] for r in block]),
                                   np.array([r[4] for r in block]))
        got = M.score_hits(results, job.ks, job.n_draws, job.C)
        want = rank["genus"]["summed"]
        ok_sum = np.array_equal(got["areas_balanced"],
                                want["areas_balanced"]) and np.array_equal(
                                    got["areas_crop"], want["areas_crop"])
        check("... top-5 the ranking's (ties as 4d), keys and true species "
              "the draws'", ok_top)
        check("... probabilities from decision 10, each row decreasing and "
              "summing to at most 1", ok_p)
        check("... the genus column, scored, reproduces rank_scores' summed "
              "genus recall exactly (both weightings)", ok_sum)
    # direct prototype: probabilities rebuilt independently, softmax(-d2/2T)
    cfg = cfg_of(tta="none")
    _, (cols, rows) = predict(cfg)
    X = vec(cfg, job)
    dr = job.draws[2]
    refs, y = dr["refs"][5]
    mu = np.stack([X[refs][y == c].astype(np.float64).mean(0)
                   for c in range(job.C)])
    q = X[dr["q_rows"]].astype(np.float64)
    d2 = ((q[:, None, :] - mu[None]) ** 2).sum(-1)
    z = -d2 / (2 * 0.07)
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    start = sum(len(job.draws[i]["q_rows"]) for i in range(2)) * 4 + \
        len(dr["q_rows"])                       # draw 2, k = 5
    block = rows[start:start + len(dr["q_rows"])]
    err = max(abs(float(r[10 + j]) - np.sort(p[i])[::-1][j])
              for i, r in enumerate(block) for j in range(5))
    check("direct prototype: the top-5 probabilities equal softmax(-d^2/2T) "
          "at T = 0.07, rebuilt from the vectors (draw 2, k = 5)",
          block[0][:2] == [2, 5] and err < 1e-6, f"largest difference {err:.1e}")
    check("predictions.csv.gz: the same rows give the same bytes, gzip with "
          "no name and time 0", S.predictions_bytes(cols, rows) ==
          S.predictions_bytes(cols, rows) and S.predictions_bytes(
              cols, rows)[4:8] == b"\0\0\0\0" and list(csv.reader(io.StringIO(
                  gzip.decompress(S.predictions_bytes(cols, rows)).decode(
                      "utf-8"))))[1] == [str(x) for x in rows[0]])
    # write_winner on step 2's real records, then M6
    f = os.path.join(tmp, "win", "fake")
    shutil.copytree(s2folder, f)
    shutil.rmtree(os.path.join(f, "reruns"), ignore_errors=True)
    S.write_index(f)
    recs = S.read_records(f)
    win, ties = S.winner_and_ties(f, spec.job)
    rank, (cols, rows) = predict(win["config"])
    sha = S.write_winner(f, spec, win, ties, rank, cols, rows, prov)
    doc = json.load(open(os.path.join(f, "winner", "winner.json")))
    pred = open(os.path.join(f, "winner", "predictions.csv.gz"), "rb").read()
    check("winner/: winner.json holds the winner, its ties, rank recall "
          "both readings at the three ranks, the probabilities' T and the "
          "predictions' sha256; its own sha256 returned",
          doc["trial"] == win["trial"] and [t["trial"] for t in doc["ties"]]
          == [t["trial"] for t in ties] and set(doc["rank_recall"]) ==
          set(ranks) and all(set(v) == {"summed", "ancestors"} for v in
                             doc["rank_recall"].values())
          and doc["rank_recall"]["genus"]["summed"]["areas_balanced"] ==
          rank["genus"]["summed"]["areas_balanced"].tolist()
          and doc["probabilities"]["prototype_T"] == 0.07
          and doc["predictions"]["sha256"] == hashlib.sha256(pred).hexdigest()
          and doc["predictions"]["rows"] == len(rows)
          and sha == hashlib.sha256(open(os.path.join(
              f, "winner", "winner.json"), "rb").read()).hexdigest())
    check("M6 passes on them", S.m6_problems(f, recs, spec, win, ties, sha)
          == [])
    other = [r for r in recs if r["trial"] != win["trial"]][2]
    g = os.path.join(tmp, "win_ties", "fake")
    S.write_winner(g, spec, win, [other], rank, cols, rows, prov)
    check("winner.json's ties as given, by hand (trial, id, mean balanced "
          "area)", json.load(open(os.path.join(g, "winner", "winner.json")))[
              "ties"] == [{"trial": other["trial"],
                           "config_id": other["config_id"],
                           "mean_balanced": other["scores"]["mean_balanced"]}])
    tam = {"predictions.csv.gz changed": ("predictions.csv.gz", b"x",
                                          "predictions"),
           "winner.json changed": ("winner.json", b" ", "differs from the "
                                   "one written")}
    for name, (fn, extra, text) in tam.items():
        g = os.path.join(tmp, "win_" + fn, "fake")
        shutil.copytree(f, g)
        with open(os.path.join(g, "winner", fn), "ab") as fh:
            fh.write(extra)
        probs = S.m6_problems(g, recs, spec, win, ties, sha)
        check(f"M6 fails: {name}", any(text in p for p in probs), str(probs))
    other = [r for r in recs if r["trial"] != win["trial"]][0]
    probs = S.m6_problems(f, recs, spec, other, ties, sha)
    check("M6 fails: a winner other than the one recomputed", any(
        "recomputed" in p for p in probs))
    os.remove(os.path.join(f, "winner", "predictions.csv.gz"))
    check("M6 fails: winner/ incomplete", any(
        "winner/" in p for p in S.m6_problems(f, recs, spec, win, ties, sha)))


# ------------------------------------------------------------- 8 manifest
def test_manifest(spec, A, choice, tmp, prov):
    print("8 the manifest, end to end (stand-in scorer)")
    d = os.path.join(tmp, "m", "fake")
    shutil.copytree(A, d)
    recs = S.read_records(d)
    rc, pc = [], []
    out = S.close_search(spec, "fake", d, prov, standin_rescore(rc),
                         standin_predict(pc))
    rep = out["report"]
    man = os.path.join(d, S.MANIFEST)
    check("every check passes; search_manifest.json written (no .part, no "
          "failed report)", out["passed"] and out["path"] == man
          and os.path.exists(man) and not os.path.exists(man + ".part")
          and not os.path.exists(os.path.join(d, S.FAILED))
          and all(v["passed"] for v in rep["checks"].values())
          and json.load(open(man)) == json.loads(json.dumps(rep)))
    win, ties = S.winner_and_ties(d, spec.job)
    sp = S.search_space(spec, "fake", choice)
    chosen = S.rerun_set(recs, win["trial"], sp, NO_TREE)[0]
    srch = [r for r in recs if r["step"] == "search"]
    scored = [r for r in recs if "repeat_of" not in r]
    c = rep["counts"]
    rpl = [r for r in srch if "replaced" in r["search"]]
    check("counts by hand: 20 step-2 configurations, 500 asks (scored and "
          "step reuses), the replaced suggestions by phase, 500 distinct "
          "configurations in the search, 520 trials",
          c["step2_configurations"] == 20 and c["search_asks"] == 500
          and c["search_scored"] == sum("repeat_of" not in r for r in srch)
          and c["search_step_reuses"] == 500 - c["search_scored"]
          and c["search_step_reuses"] >= 1
          and c["search_replaced"] == {
              "random_phase": sum(r["search"]["ask"] < 100 for r in rpl),
              "tpe_phase": sum(r["search"]["ask"] >= 100 for r in rpl)}
          and c["search_replaced"]["tpe_phase"] > 0
          and c["distinct_configurations_in_search"] == 500
          and c["distinct_configurations"] == len(scored) and c["trials"]
          == 520 and sum(c["scored_trials_by_rule_and_route"].values())
          == len(scored) and sum(c["search_asks_by_rule_and_route"].values())
          == 500 and "search_repeats" not in c,
          f"{c['search_scored']} scored, {c['search_step_reuses']} reuses, "
          f"{c['search_replaced']} replaced")
    check("step 2, the winner and its ties: those recomputed from the "
          "records", rep["step2"] == S.step2_result(recs, spec, "fake")
          and rep["winner"]["trial"] == win["trial"]
          and rep["winner"]["mean_crop"] == win["scores"]["mean_crop"]
          and [t["trial"] for t in rep["ties"]] == [t["trial"] for t in ties])
    check("the reruns: the rerun set, each rescored once, kept in reruns/; "
          "the winner's record from predict, once",
          rep["reruns"]["trials"] == chosen and len(rc) == len(chosen)
          and [r["rerun_of"] for r in S.read_reruns(d)] == sorted(chosen)
          and pc == [win["config_id"]] and rep["reruns"]["other_reruns"] == [])
    tree = sum(r["config"]["route"] == "tree" for r in scored)
    hand_total = 3.0 * (len(scored) - tree) + 11.0 * tree
    t = rep["timing"]
    check("timings by hand (1 s reading; 2 s direct, 10 s tree): totals, "
          "mean, hours, the budget", abs(sum(
              v["total"] for v in t["seconds_per_trial_by_rule_and_route"]
              .values()) - hand_total) < 1e-9 and t["scored_trials"] ==
          len(scored) and abs(t["total_gpu_hours"] - hand_total / 3600)
          < 1e-12 and t["budget"] == S.BUDGET)
    best = max(scored, key=lambda r: (r["scores"]["mean_crop"], -r["trial"]))
    near = {win["trial"]} | {x["trial"] for x in ties}
    check("decision 1's sensitivity items by hand", rep["sensitivity"] == {
        "winner_mean_crop": win["scores"]["mean_crop"],
        "winner_rank_by_crop": 1 + sum(r["scores"]["mean_crop"] >
                                       win["scores"]["mean_crop"]
                                       for r in scored),
        "best_by_crop": {"trial": best["trial"],
                         "config_id": best["config_id"],
                         "mean_crop": best["scores"]["mean_crop"]},
        "best_by_crop_is_winner_or_tied": best["trial"] in near})
    check("the winner's record's sha256 in the manifest; provenance with "
          "start and end", rep["winner_record_sha256"] == hashlib.sha256(
              open(os.path.join(d, "winner", "winner.json"), "rb").read())
          .hexdigest() and rep["provenance"]["commit"] == "abc123"
          and "start" in rep["provenance"] and "end" in rep["provenance"])
    job_like = type("J", (), {"name": spec.job})
    closed = {
        "run_trial": lambda: S.run_trial(cfg_of(tta="none", rule={
            "name": "lda"}), "search", spec, job_like, None, d, prov),
        "run_step2": lambda: S.run_step2(spec, "fake", d, None),
        "run_search": lambda: S.run_search(spec, "fake", choice, d, prov,
                                           None),
        "rerun_trial": lambda: S.rerun_trial(recs[0], d, prov, None),
        "close_search": lambda: S.close_search(spec, "fake", d, prov, None,
                                               None),
    }
    for name, fn in closed.items():
        check(f"the folder closed: {name} refused", raises(
            fn, S.SearchError, "complete"))
    # killed during the reruns, resumed: reruns already made are kept
    e = os.path.join(tmp, "m_kill", "fake")
    shutil.copytree(A, e)
    _, err = attempt(lambda: S.close_search(
        spec, "fake", e, prov, standin_rescore(kill_at=3), standin_predict()))
    made = {r["rerun_of"]: r for r in S.read_reruns(e)}
    os.makedirs(os.path.join(e, "winner"))
    with open(os.path.join(e, "winner", "winner.json.part"), "w") as fh:
        fh.write("{")
    rc2 = []
    out2 = S.close_search(spec, "fake", e, prov, standin_rescore(rc2),
                          standin_predict())
    check("killed at the third rerun, resumed by the same call: two reruns "
          "kept, the rest made, every check passes",
          err is not None and "Kill" in err and len(made) == 2
          and out2["passed"] and len(rc2) == len(chosen) - 2
          and all(r == made[r["rerun_of"]] for r in S.read_reruns(e)
                  if r["rerun_of"] in made)
          and out2["report"]["reruns"]["trials"] == chosen
          and not os.path.exists(os.path.join(e, "winner",
                                              "winner.json.part"))
          and "winner.json.part" in out2["report"]["discarded"])
    # a search killed between its last record and its index: the same
    # command rewrites the index (asking nothing), so M6 is not tripped
    f = os.path.join(tmp, "m_index", "fake")
    shutil.copytree(A, f)
    with open(os.path.join(f, "trials_index.csv"), "w") as fh:
        fh.write(S.index_text(recs[:-1]))
    done = S.run_search(spec, "fake", choice, f, prov, None)
    check("a finished search run again: nothing asked, the stale index "
          "rewritten", done["asks"] == 0 and S.index_problems(f, recs) == [])
    # an unfinished search: refused, nothing written
    f = os.path.join(tmp, "m_short", "fake")
    shutil.copytree(A, f)
    last = recs[-1]
    os.remove(S.trial_path(f, last["trial"], last["config_id"]))
    check("an unfinished search (499 asks): refused, nothing written",
          raises(lambda: S.close_search(spec, "fake", f, prov,
                                        standin_rescore(), standin_predict()),
                 S.SearchError, "499 of 500")
          and sorted(os.listdir(f)) == ["trials", "trials_index.csv"])


# --------------------------------------------------------------- 9 checks
def test_checks(spec, A, choice, tmp, prov):
    print("9 checks M1-M6, each shown to fail")
    recs = S.read_records(A)
    win, ties = S.winner_and_ties(A, spec.job)
    sp = S.search_space(spec, "fake", choice)
    chosen = S.rerun_set(recs, win["trial"], sp, NO_TREE)[0]
    by = {r["trial"]: r for r in recs}
    reruns = [{"rerun_of": t, "config": by[t]["config"],
               "config_id": by[t]["config_id"],
               "scores": full_scores(by[t]["config"]),
               "provenance": prov} for t in chosen]
    check("the unbroken records pass M1, M2, M3, M4, M5 and the index",
          S.m1_problems(recs, reruns, spec, prov) == []
          and S.m2_problems(recs, spec, "fake") == []
          and S.m4_problems(recs) == []
          and S.m5_problems(recs, reruns, chosen) == []
          and S.index_problems(A, recs) == [])
    check("... M1 ignores run.yaml's hash and the device (neither changes a "
          "number)", S.m1_problems(recs, reruns, spec, dict(
              prov, run_yaml_sha256="other", device={"device": "cuda:1"}))
          == [])

    def edited(i, fn):
        rs = copy.deepcopy(recs)
        fn(rs[i])
        return rs
    sc = [r["trial"] for r in recs if r["step"] == "search"
          and "repeat_of" not in r][0]
    m1 = {
        "a record from another commit": (edited(
            sc, lambda r: r["provenance"].__setitem__("commit", "x")),
            reruns, "commit differs"),
        "a record made with uncommitted changes": (edited(
            0, lambda r: r["provenance"].__setitem__("dirty", True)),
            reruns, "uncommitted"),
        "another set of library versions": (edited(
            5, lambda r: r["provenance"]["versions"].__setitem__("torch",
                                                                 "9")),
            reruns, "versions differs"),
        "another spec": (edited(
            sc, lambda r: r["provenance"].__setitem__("spec_sha256", "x")),
            reruns, "spec_sha256"),
        "other inputs": (edited(
            sc, lambda r: r["provenance"].__setitem__("inputs_sha256", {})),
            reruns, "inputs_sha256"),
        "a scored record without per-crop species recall": (edited(
            sc, lambda r: r["scores"].pop("species_crop")), reruns,
            "species_crop"),
        "macro recall over 3 ks": (edited(
            sc, lambda r: r["scores"].__setitem__(
                "macro_balanced", [[0.0] * 3] * 10)), reruns,
            "macro_balanced"),
        "a NaN area": (edited(sc, lambda r: r["scores"]["areas_crop"]
                              .__setitem__(2, float("nan"))), reruns,
                       "areas_crop missing or not"),
        "a mean that is not its areas'": (edited(
            sc, lambda r: r["scores"].__setitem__(
                "mean_balanced", r["scores"]["mean_balanced"] + 1e-9)),
            reruns, "mean or SD"),
        "an SD that is not its areas'": (edited(
            sc, lambda r: r["scores"].__setitem__(
                "sd_crop", r["scores"]["sd_crop"] * 2)), reruns,
            "mean or SD"),
        "a scored record without timings": (edited(
            sc, lambda r: r.pop("timings")), reruns, "no timings"),
        "a repeat from another commit": (edited(
            [r["trial"] for r in recs if "repeat_of" in r][0],
            lambda r: r["provenance"].__setitem__("commit", "x")),
            reruns, "commit differs"),
        "a rerun from another commit": (recs, [dict(
            reruns[0], provenance=dict(prov, commit="x"))] + reruns[1:],
            "rerun of trial"),
    }
    for name, (rs, rr, text) in m1.items():
        p = S.m1_problems(rs, rr, spec, prov)
        check(f"M1 fails: {name}", any(text in x for x in p), str(p[:2]))
    # M2
    asks = [r for r in recs if r["step"] == "search"]

    def renum(rs):
        return [dict(r, trial=i) for i, r in enumerate(rs)]
    swap = copy.deepcopy(recs)
    swap[3], swap[4] = dict(swap[4], trial=3), dict(swap[3], trial=4)
    m2 = {
        "a gap in the trial numbers": (recs[:200] + recs[201:],
                                       "not 0, 1, 2"),
        "a search record on another job": (edited(
            sc, lambda r: r.__setitem__("job", "main-test")), "not fake on"),
        "steps 1-2 out of step2_configs order": (swap, "first difference "
                                                 "at trial 3"),
        "step 2 incomplete (one deleted, the rest renumbered)": (
            renum(recs[:7] + recs[8:]), "step 2: step 2 is not complete"),
        "a step-1 record after step 2": (recs + [dict(recs[0], trial=520)],
                                         "other than a search ask"),
        "501 asks": (recs + [dict(asks[-1], trial=520)],
                     "501 search asks"),
        "499 asks (the last removed)": (recs[:-1], "499 search asks"),
    }
    for name, (rs, text) in m2.items():
        p = S.m2_problems(rs, spec, "fake")
        check(f"M2 fails: {name}", any(text in x for x in p), str(p[:2]))
    # M3: an early ask's configuration replaced by one the sampler did not
    # suggest (its parameters re-encoded, so the record is self-consistent)
    named = {r["repeat_of"] for r in recs if "repeat_of" in r}
    ids = {r["config_id"] for r in recs}
    n, new = None, None
    for r in asks[1:]:
        if "repeat_of" in r or r["trial"] in named or "replaced" in r["search"]:
            continue
        c = dict(r["config"], enhancement="none" if r["config"]["enhancement"]
                 == "clahe" else "clahe")
        if S.config_id(c) not in ids:
            n, new = r["trial"], c
            break
    rs = edited(n, lambda r: r.update(
        config=new, config_id=S.config_id(new), scores=full_scores(new),
        search=dict(r["search"], params=S.encode(new, sp, NO_TREE))))
    p = S.m3_problems(rs, spec, "fake", sp)
    ask = by[n]["search"]["ask"]
    check(f"M3 fails: ask {ask}'s suggestion replaced (the record "
          "self-consistent: M1, M2 and M4 pass)", p == [
              f"ask {ask} (trial {n}): the replayed suggestion differs from "
              "the record's"] and S.m1_problems(rs, [], spec, prov) == []
          and S.m2_problems(rs, spec, "fake") == []
          and S.m4_problems(rs) == [], str(p))
    rs = edited(asks[0]["trial"], lambda r: r["search"].__setitem__("seed",
                                                                    1))
    check("M3 fails: a seed tampered (search_history's check)", any(
        "seed" in x for x in S.m3_problems(rs, spec, "fake", sp)))
    # M3 on replaced asks (11b amended): each case's first difference
    rpl = [r for r in asks if "replaced" in r["search"]]
    reuse = {r["trial"] for r in asks if "repeat_of" in r}
    one = [r for r in rpl if r["search"]["replaced"]["draws"] == 1
           and r["search"]["replaced"]["repeat_of"] not in reuse]
    two = [r for r in rpl if r["search"]["replaced"]["draws"] == 2]
    plain = [r for r in asks[1:] if "replaced" not in r["search"]
             and "repeat_of" not in r]
    check("the stand-in search holds replaced asks with one draw and with "
          "two", one and two, f"{len(one)}, {len(two)}")
    r1, r2 = one[len(one) // 2], two[0]
    other = next(r for r in asks if r["trial"] < r1["trial"] and
                 r["config_id"] != S.config_id(S.decode(
                     r1["search"]["replaced"]["params"], "fake")))
    w1 = f"ask {r1['search']['ask']} (trial {r1['trial']})"
    w2 = f"ask {r2['search']['ask']} (trial {r2['trial']})"
    d2 = S.replacement_draw(spec, "fake", r1["search"]["ask"], 2, sp,
                            NO_TREE)
    c2 = S.decode(d2, "fake")
    sugg = S.decode(r1["search"]["replaced"]["params"], "fake")
    pl = plain[len(plain) // 2]
    wp = f"ask {pl['search']['ask']} (trial {pl['trial']})"
    allids = {r["config_id"] for r in recs}
    cx = next(c for c in (
        dict(r1["config"], enhancement=e, tta=t) for e in ("none", "clahe")
        for t in ("none", "mirror")) if S.config_id(c) not in allids)
    d1 = S.replacement_draw(spec, "fake", r2["search"]["ask"], 1, sp, NO_TREE)
    c1 = S.decode(d1, "fake")
    m3 = {
        "a replaced ask's suggestion tampered": (edited(
            r1["trial"], lambda r: r["search"]["replaced"].__setitem__(
                "params", other["search"]["params"])),
            f"{w1}: the replayed suggestion differs from the one recorded as "
            "replaced"),
        "a replaced ask naming another trial": (edited(
            r1["trial"], lambda r: r["search"]["replaced"].__setitem__(
                "repeat_of", other["trial"])),
            f"{w1}: the replaced suggestion was not trial {other['trial']}'s "
            "configuration in the history"),
        "a replaced ask with one draw too many": (edited(
            r1["trial"], lambda r: r["search"]["replaced"].__setitem__(
                "draws", 2)),
            f"{w1}: replacement draw 1 was not in the history, so it should "
            "have been taken"),
        "a replaced ask with one draw too few": (edited(
            r2["trial"], lambda r: r["search"]["replaced"].__setitem__(
                "draws", 1)),
            f"{w2}: replacement draw 1 is not the record's configuration, new "
            "to the history"),
        "a replaced ask holding its second draw, not its first": (edited(
            r1["trial"], lambda r: (r.update(
                config=c2, config_id=S.config_id(c2),
                scores=full_scores(c2), search=dict(
                    r["search"], params=d2, replaced=dict(
                        r["search"]["replaced"], draws=2))))),
            f"{w1}: replacement draw 1 was not in the history, so it should "
            "have been taken"),
        "a replaced ask holding a configuration that is not its draw": (
            edited(r1["trial"], lambda r: r.update(
                config=cx, config_id=S.config_id(cx), scores=full_scores(cx),
                search=dict(r["search"], params=S.encode(cx, sp, NO_TREE)))),
            f"{w1}: replacement draw 1 is not the record's configuration, new "
            "to the history"),
        "a replaced ask holding a draw already in the history": (edited(
            r2["trial"], lambda r: r.update(
                config=c1, config_id=S.config_id(c1), scores=full_scores(c1),
                search=dict(r["search"], params=d1, replaced=dict(
                    r["search"]["replaced"], draws=1)))),
            f"{w2}: replacement draw 1 is not the record's configuration, new "
            "to the history"),
        "an ask whose suggestion was in the history, not replaced": (edited(
            r1["trial"], lambda r: (r["search"].pop("replaced"), r.update(
                config=sugg, config_id=S.config_id(sugg),
                scores=full_scores(sugg), search=dict(
                    r["search"], params=S.encode(sugg, sp, NO_TREE))))),
            f"{w1}: its suggestion was trial "
            f"{r1['search']['replaced']['repeat_of']}'s configuration, "
            "already in the history, and was not replaced"),
        "an ask recorded as replaced whose suggestion was new": (edited(
            pl["trial"], lambda r: r["search"].__setitem__("replaced", {
                "params": r["search"]["params"], "repeat_of": 4,
                "draws": 1})),
            f"{wp}: the replaced suggestion was not trial 4's configuration "
            "in the history"),
    }
    for name, (rs, text) in m3.items():
        p = S.m3_problems(rs, spec, "fake", sp)
        check(f"M3 fails: {name}", p == [text], str(p))
    s2 = S.step2_result(recs, spec, "fake")
    out_ro = [a for a in ARRAYS if a not in choice][0]
    lift = s2["readouts"][out_ro]["best_trial"]
    rs = edited(lift, lambda r: r["scores"].update(
        areas_balanced=[x + 1 for x in r["scores"]["areas_balanced"]],
        mean_balanced=float(np.mean([x + 1 for x in r["scores"]
                                     ["areas_balanced"]])),
        sd_balanced=float(np.std([x + 1 for x in r["scores"]
                                  ["areas_balanced"]], ddof=1))))
    sp2 = S.search_space(spec, "fake", S.step2_result(rs, spec, "fake")
                         ["choice"])
    check(f"M3 fails: step 2's choice no longer the readouts the search was "
          f"asked over ({out_ro} raised in step 2)", any(
              "asked over readouts" in x for x in S.m3_problems(
                  rs, spec, "fake", sp2)))
    # M4
    r0 = [r for r in recs if "repeat_of" in r][0]     # an ask reusing step 2
    rs = edited(r0["trial"], lambda r: (r.pop("repeat_of"), r.update(
        scores=full_scores(r["config"]), timings=timings(r["config"]))))
    p = S.m4_problems(rs)
    check("M4 fails: a step-2 result scored again (no reuse recorded)", p == [
        f"trial {r0['trial']}: trial {r0['repeat_of']}'s configuration "
        "scored again"], str(p[:2]))
    x = [r for r in plain if r["trial"] > r0["trial"]][0]   # a later ask
    rs2 = copy.deepcopy(rs)
    rs2[x["trial"]].update(config=r0["config"], config_id=r0["config_id"],
                           repeat_of=r0["trial"])
    rs2[x["trial"]].pop("scores")
    p = S.m4_problems(rs2)
    check("M4 fails: a repeat naming a later scored copy, not the earliest",
          any(y == f"trial {x['trial']}: not a repeat of the earliest scored "
              "trial of its configuration" for y in p), str(p[:3]))
    rs3 = copy.deepcopy(recs)              # a second reuse of step 2's trial
    rs3[x["trial"]].update(config=r0["config"], config_id=r0["config_id"],
                           repeat_of=r0["repeat_of"])
    rs3[x["trial"]].pop("scores")
    p = S.m4_problems(rs3)
    check("M4 fails: a configuration twice in the search (two asks reusing "
          "one step-2 result; nothing else wrong)", p == [
              f"trial {x['trial']}: trial {r0['trial']}'s configuration again "
              "in the search"], str(p))
    rs4 = edited(r1["trial"], lambda r: (r["search"].pop("replaced"),
                                         r.update(
        config=sugg, config_id=S.config_id(sugg), scores=full_scores(sugg))))
    p = S.m4_problems(rs4)
    dup = r1["search"]["replaced"]["repeat_of"]
    check("M4 fails: an ask holding a configuration already searched (scored "
          "again, and twice in the search)", p == [
              f"trial {r1['trial']}: trial {dup}'s configuration scored "
              "again", f"trial {r1['trial']}: trial {dup}'s configuration "
              "again in the search"], str(p))
    rs = edited(r0["trial"], lambda r: r.__setitem__(
        "config", dict(r["config"], tta="none" if r["config"]["tta"] ==
                       "mirror" else "mirror")))
    check("M4 fails: a repeat whose configuration is not its original's",
          any("not a repeat" in x for x in S.m4_problems(rs)))
    # M5
    drift = copy.deepcopy(reruns)
    drift[1]["scores"]["areas_crop"][7] += 1e-15
    m5 = {
        "a rerun differing in one draw's per-crop area": (
            drift, chosen, f"rerun of trial {chosen[1]}: differs at "
            "[('areas_crop', 7)]"),
        "a trial of the set not rerun": (reruns[1:], chosen,
                                         f"trial {chosen[0]}: in the rerun "
                                         "set, not rerun"),
        "a rerun of a repeat": (reruns + [dict(reruns[0], rerun_of=r0[
            "trial"], config_id=r0["config_id"])], chosen,
            "no scored trial of its configuration"),
        "a rerun of another configuration": (reruns[:-1] + [dict(
            reruns[-1], config_id=recs[0]["config_id"])], chosen,
            "no scored trial of its configuration"),
    }
    for name, (rr, ch, text) in m5.items():
        p = S.m5_problems(recs, rr, ch)
        check(f"M5 fails: {name}", any(text in x for x in p), str(p[:2]))
    # M6's index
    g = os.path.join(tmp, "c_index", "fake")
    shutil.copytree(A, g)
    with open(os.path.join(g, "trials_index.csv"), "a") as fh:
        fh.write("\n")
    check("M6 fails: trials_index.csv edited", S.index_problems(
        g, recs) == ["trials_index.csv differs from the JSON files"])
    os.remove(os.path.join(g, "trials_index.csv"))
    check("M6 fails: trials_index.csv missing", S.index_problems(
        g, recs) == ["trials_index.csv missing"])
    # failed manifests, end to end
    h = os.path.join(tmp, "c_m2", "fake")
    shutil.copytree(A, h)
    os.remove(S.trial_path(h, 7, recs[7]["config_id"]))
    out = S.close_search(spec, "fake", h, prov, standin_rescore(),
                         standin_predict())
    rep = json.load(open(os.path.join(h, S.FAILED)))
    check("a failed check (M2: a step-2 record deleted): "
          "search_manifest.failed.json with its problems, no manifest, "
          "nothing rerun; M3 not run", not out["passed"] and out["path"] ==
          os.path.join(h, S.FAILED) and rep["checks"]["M2"]["passed"] is
          False and rep["checks"]["M3"]["passed"] is None
          and not os.path.exists(os.path.join(h, S.MANIFEST))
          and not os.path.exists(os.path.join(h, "reruns")))
    check("... and the backbone refused after it (a failed check is "
          "examined, never rerun until it passes)", raises(
              lambda: S.close_search(spec, "fake", h, prov, standin_rescore(),
                                     standin_predict()), S.SearchError,
              "failed"))
    h = os.path.join(tmp, "c_m5", "fake")
    shutil.copytree(A, h)
    out = S.close_search(spec, "fake", h, prov, standin_rescore(
        drift=lambda c: S.config_id(c) == win["config_id"]),
        standin_predict())
    rep = out["report"]
    check("a rerun inexact (the winner's, one unit in the last place, draw "
          "3): failed on M5 alone, the draw named, no winner's record",
          not out["passed"] and [k for k, v in rep["checks"].items()
                                 if v["passed"] is False] == ["M5"]
          and rep["checks"]["M5"]["problems"] == [
              f"rerun of trial {win['trial']}: differs at "
              "[('areas_balanced', 3)]"]
          and not os.path.exists(os.path.join(h, "winner"))
          and not os.path.exists(os.path.join(h, S.MANIFEST)))


def _rewrite(folder, trial, fn):
    """One record of a folder edited in place (renamed if its id changes)."""
    path = [os.path.join(folder, "trials", x) for x in sorted(os.listdir(
        os.path.join(folder, "trials"))) if x.startswith(f"{trial:05d}_")][0]
    rec = json.load(open(path))
    os.remove(path)
    fn(rec)
    with open(S.trial_path(folder, rec["trial"], rec["config_id"]), "w") as fh:
        json.dump(rec, fh)


def test_early_failures(spec, A, choice, tmp, prov):
    print("9a failures before the reruns, end to end")
    recs = S.read_records(A)
    asks = [r for r in recs if r["step"] == "search"]
    named = {r["repeat_of"] for r in recs if "repeat_of" in r}
    ids = {r["config_id"] for r in recs}
    sp = S.search_space(spec, "fake", choice)
    n, new = None, None
    for r in asks[1:]:
        if "repeat_of" in r or r["trial"] in named:
            continue
        c = dict(r["config"], enhancement="none" if r["config"]["enhancement"]
                 == "clahe" else "clahe")
        if S.config_id(c) not in ids:
            n, new = r["trial"], c
            break
    rep = [r for r in recs if "repeat_of" in r][0]
    cases = {
        "M1 (a step-2 record from another commit)": ("M1", lambda d: _rewrite(
            d, 5, lambda r: r["provenance"].__setitem__("commit", "x"))),
        "M3 (an ask's suggestion replaced)": ("M3", lambda d: _rewrite(
            d, n, lambda r: r.update(
                config=new, config_id=S.config_id(new),
                scores=full_scores(new),
                search=dict(r["search"], params=S.encode(new, sp,
                                                          NO_TREE))))),
        "M4 (a repeat scored again)": ("M4", lambda d: _rewrite(
            d, rep["trial"], lambda r: (r.pop("repeat_of"), r.update(
                scores=full_scores(r["config"]),
                timings=timings(r["config"]))))),
        "M6 (trials_index.csv edited)": ("M6", lambda d: open(os.path.join(
            d, "trials_index.csv"), "a").write("\n")),
    }
    for name, (m, breaker) in cases.items():
        d = os.path.join(tmp, "early_" + m, "fake")
        shutil.copytree(A, d)
        breaker(d)
        if m in ("M3", "M4"):            # the index follows the edited records
            S.write_index(d)
        calls = []
        out = S.close_search(spec, "fake", d, prov, standin_rescore(calls),
                             standin_predict())
        rep_ = out["report"]["checks"]
        check(f"{name}: failed on {m} alone, before any rerun; no winner's "
              "record, no manifest", not out["passed"] and [
                  k for k, v in rep_.items() if v["passed"] is False] == [m]
              and not calls and not os.path.exists(os.path.join(d, "reruns"))
              and not os.path.exists(os.path.join(d, "winner"))
              and os.path.exists(os.path.join(d, S.FAILED))
              and not os.path.exists(os.path.join(d, S.MANIFEST)),
              str({k: v["problems"][:1] for k, v in rep_.items()
                   if v["passed"] is False}))


def test_late_failures(spec, A, tmp, prov):
    print("9b failures after the reruns, end to end")
    h = os.path.join(tmp, "c_m1r", "fake")
    shutil.copytree(A, h)

    def bad_mean(cfg):
        s, t = standin_rescore()(cfg)
        s["mean_crop"] += 1e-9
        return s, t
    out = S.close_search(spec, "fake", h, prov, bad_mean, standin_predict())
    rep = out["report"]
    check("a rerun whose mean is not its areas': M1 fails on the reruns, "
          "after them; no winner's record, no manifest", not out["passed"]
          and [k for k, v in rep["checks"].items() if v["passed"] is False]
          == ["M1"] and all(x.startswith("rerun of trial") for x in
                            rep["checks"]["M1"]["problems"])
          and not os.path.exists(os.path.join(h, "winner"))
          and not os.path.exists(os.path.join(h, S.MANIFEST)))
    h = os.path.join(tmp, "c_m6", "fake")
    shutil.copytree(A, h)
    real = S.m6_problems
    S.m6_problems = lambda *a: ["planted"]
    try:
        out = S.close_search(spec, "fake", h, prov, standin_rescore(),
                             standin_predict())
    finally:
        S.m6_problems = real
    check("M6 failing after the winner's record (stubbed): failed, no "
          "manifest", not out["passed"] and out["report"]["checks"]["M6"]
          == {"passed": False, "problems": ["planted"]}
          and os.path.exists(os.path.join(h, S.FAILED))
          and not os.path.exists(os.path.join(h, S.MANIFEST)))


def main():
    import warnings
    warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tmp = tempfile.mkdtemp(prefix="search_manifest_")
    try:
        guarded("1 spec", lambda: test_spec(tmp))
        got, err = attempt(lambda: build(os.path.join(tmp, "world")))
        check("the shared world builds", err is None, err or "")
        if err:
            return
        run, root, _ = got
        spec = S.Spec(run["spec"], root)
        prov = prov_for(spec)
        guarded("2 step 2", lambda: test_step2_configs(spec))
        guarded("3 choice", lambda: test_choice(spec))
        s2, err = attempt(lambda: test_step2_run(spec, run, root, tmp, prov))
        if err:
            check("4 step 2 run: ran to the end", False, err)
        base, err = attempt(lambda: build_base(spec, tmp, prov))
        check("a whole stand-in search builds (steps 1-2, 500 asks)",
              err is None, err or "")
        if err:
            return
        A, choice = base
        guarded("5 rerun set", lambda: test_rerun_set(spec, A, choice))
        if s2:
            guarded("6 reruns", lambda: test_reruns(spec, A, tmp, prov, s2[0],
                                                    s2[1], s2[2], run))
            guarded("7 winner", lambda: test_winner(spec, run, s2[0], s2[1],
                                                    s2[2], tmp, prov))
        guarded("8 manifest", lambda: test_manifest(spec, A, choice, tmp,
                                                    prov))
        guarded("9 checks", lambda: test_checks(spec, A, choice, tmp, prov))
        guarded("9a early", lambda: test_early_failures(spec, A, choice, tmp,
                                                        prov))
        guarded("9b late", lambda: test_late_failures(spec, A, tmp, prov))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
        sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
