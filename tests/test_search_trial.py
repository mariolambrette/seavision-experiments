#!/usr/bin/env python3
"""Checks of the v3 search harness core (evaluate/search.py and
experiments/v3_search/run.py; schedule WP25, code part 5; project doc "WP25
config decisions", decisions 7 and 8), on a made-up world.

The world (tests/search_world.py, shared with the other search tests): 69
species in four surveys, deployments of unequal sizes, records and split in
the real columns, the draws made by WP23's own code (evaluate.draws.v3_build,
checks D1-D12) in the real layout, one made-up backbone in the real WP24
embeddings layout, and (WP25b) a made-up tree built by WP16's own code.
Planted: species signal in one readout (cls@2) and one geometry (square_m10)
only; survey offsets that only centring removes; noise along two directions
that whitening removes; the mirror view an independent look (averaging
helps); CLAHE extra noise. square_m00 is an exact copy of square_m10, and
distort of letterbox, so those configurations are equivalent by
construction.

  1  spec          the real spec loads and each backbone's step-1
                   configuration is valid; a value the code does not
                   implement, ks or weights that disagree, unknown text
                   backbones: refused
  2  configuration canonical JSON by hand and its sha256; key order plays no
                   part; malformed, mistyped and out-of-range fields refused;
                   text rules refused for now; on the tree route prototype
                   only with its T
  3  inputs, job   pins checked, the tree manifest's too (a changed file
                   refused); classes in AphiaID
                   order; references nested in k and apart from queries;
                   queries and deployments as in the draws file; a drawn
                   crop outside the partition refused
  4  vectors       unit length; the views a configuration names (mirror
                   reads both); equivalent geometries give identical vectors
  5  planted       an exhaustive grid on the direct route (prototype): the
                   planted configuration wins; tied with it exactly its
                   equivalent; equivalent pairs score identically
  6  other rules   LDA, soft k-NN and the probe run and beat chance; the MLP
                   and label propagation wired as the spec says (seeds per
                   draw and k, probe C = 1, the graph once per configuration)
  7  record        a scored configuration reused, never rescored; a rerun
                   elsewhere identical; the index and the winner from the
                   JSON files; floats round-trip; never overwritten; tampered
                   or misnamed records refused; a complete backbone refused
  8  entry script  run.py scores step 1 and a configuration file, reports a
                   repeat, refuses a dirty tree and a malformed configuration

    python tests/test_search_trial.py
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import classify  # noqa: E402
from evaluate import draws as D  # noqa: E402
from evaluate import search as S  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e)
    return False


# ------------------------------------------------------------------ world
# The made-up world (tests/search_world.py, shared by the search tests).
from search_world import PLANTED, build, cfg_of  # noqa: E402


# ------------------------------------------------------------------ 1 spec
def test_spec(tmp):
    print("1 spec")
    real = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
    sp = S.Spec(real, ROOT)
    ok = all(S.check_config(sp.default(b), sp) for b in sp.backbones)
    check("the real spec loads; every backbone's step 1 is valid", ok
          and sp.ks == [1, 5, 20, 50] and sp.n_draws == 10)
    base = yaml.safe_load(open(real, encoding="utf-8"))

    def broken(fn):
        s = copy.deepcopy(base)
        fn(s)
        p = os.path.join(tmp, "broken.yaml")
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(s, fh, sort_keys=False)
        return lambda: S.Spec(p, ROOT)
    cases = {
        "probe iterations": lambda s: s["rules"]["probe"].update(max_iter=500),
        "k-NN temperatures": lambda s: s["rules"]["knn"].update(T=[0.05]),
        "whitening estimator": lambda s: s["processing"]["scaling"].update(
            estimator="oas"),
        "tie threshold": lambda s: s["ties"].update(threshold_se=1.96),
        "per-crop recall as the score": lambda s: s["score"].update(
            recall_within_species="per_crop"),
        "ks unlike the draws spec's (weights to match)": lambda s: s[
            "score"].update(ks=[1, 5, 20, 100], area={
                "rule": "trapezoid_on_ln_k", "weights": np.round(
                    metrics_weights([1, 5, 20, 100]), 4).tolist()}),
        "area weights": lambda s: s["score"]["area"].update(
            weights=[0.25, 0.25, 0.25, 0.25]),
        "an unknown text backbone": lambda s: s["rules"][
            "text_backbones"].append("gpt"),
        "no pin for the text manifest": lambda s: s["inputs"].update(
            text_manifest_sha256=None),
        "the text manifest's pin cut short": lambda s: s["inputs"].update(
            text_manifest_sha256=s["inputs"]["text_manifest_sha256"][:63]),
        "the blend's weights": lambda s: s["blend"].update(
            weights=[0.25, 0.5]),
        "a blend that replaces the winner": lambda s: s["blend"].update(
            replace_winner_if="higher_mean_area"),
        "a tree-route winner rebuilt for the blend": lambda s: s["blend"][
            "probabilities"].pop("tree_route"),
        "the blend's ties as the other rules'": lambda s: s["blend"].update(
            ties=["prototype", "lowest_aphia_id"]),
        "text reported only if it wins": lambda s: s["procedure"][
            "text_step"].update(results=["text_off", "names_only"]),
        "a text step that chooses": lambda s: s["procedure"][
            "text_step"].update(chooses="winner"),
        "no text step": lambda s: s["procedure"].pop("text_step"),
        "the old blend step left in": lambda s: s["procedure"].update(
            blend_step=True),
        "the MLP seed": lambda s: s["seeds"].update(
            mlp="sha256('{seed}|{job}|{draw}|{k}')"),
    }
    for name, fn in cases.items():
        check(f"refused: {name}", raises(broken(fn), S.SearchError))
    p = os.path.join(tmp, "dup.yaml")
    with open(real, encoding="utf-8") as fh:
        text = fh.read()
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(text + "\nversion: v3\n")
    check("refused: a repeated key", raises(lambda: S.Spec(p, ROOT)))


def metrics_weights(ks):
    from evaluate import metrics
    return metrics.area_weights(ks)


# --------------------------------------------------------- 2 configuration
def test_config(spec):
    print("2 configuration")
    c = spec.default("fake")
    want = ('{"backbone":"fake","centring":"none","enhancement":"none",'
            '"geometry":"square_m10","readout":"final","route":"direct",'
            '"rule":{"name":"prototype"},"scaling":"none","tta":"none"}')
    check("step 1: canonical JSON by hand", S.canonical(c) == want)
    check("id: the sha256 of that text", S.config_id(c)
          == hashlib.sha256(want.encode("ascii")).hexdigest())
    rev = dict(reversed(list(c.items())))
    check("key order plays no part", S.config_id(rev) == S.config_id(c))
    check("a setting changes the id", S.config_id(cfg_of(
        rule={"name": "knn", "T": 0.07})) != S.config_id(cfg_of(
            rule={"name": "knn", "T": 0.7})))
    bad = {
        "a missing field": {k: v for k, v in PLANTED.items() if k != "tta"},
        "an extra field": {**PLANTED, "size": "16px"},
        "an unknown backbone": {**PLANTED, "backbone": "resnet"},
        "a readout not stored": {**PLANTED, "readout": "cls@3"},
        "a geometry not extracted": {**PLANTED, "geometry": "native"},
        "an unknown option": {**PLANTED, "enhancement": "gamma"},
        "processing out of range": {**PLANTED, "centring": "deployment"},
        "C as a whole number": cfg_of(rule={"name": "probe", "C": 1}),
        "C off the spec": cfg_of(rule={"name": "probe", "C": 0.5}),
        "K as a float": cfg_of(rule={"name": "labelprop", "K": 30.0}),
        "a setting for a rule without one": cfg_of(rule={"name": "lda",
                                                         "C": 1.0}),
        "a missing setting": cfg_of(rule={"name": "mlp", "alpha": 1e-4}),
        "an unknown rule": cfg_of(rule={"name": "svm"}),
        "a rule as text": {**PLANTED, "rule": "prototype"},
        "a value not text": {**PLANTED, "tta": None},
        "not an object": ["fake"],
    }
    for name, cfg in bad.items():
        check(f"refused: {name}", raises(lambda: S.check_config(cfg, spec),
                                         S.SearchError))
    check("refused: zero-shot, the blend (the text step's)",
          raises(lambda: S.check_config(cfg_of(rule={"name": "zeroshot",
                                                     "form": "common"}),
                                        spec), S.SearchError, "text step")
          and raises(lambda: S.check_config({**PLANTED, "blend": {
              "weight": 0.5, "form": "common"}}, spec), S.SearchError,
              "text step"))
    check("the tree route: prototype only with its T (WP25b; the route "
          "itself in tests/test_search_tree.py)", raises(
              lambda: S.check_config(cfg_of(route="tree"), spec),
              S.SearchError, "takes exactly")
          and S.check_config(cfg_of(rule={"name": "prototype", "T": 0.07},
                                    route="tree"), spec))
    check("accepted: every rule with its spec settings", all(
        S.check_config(cfg_of(rule=r), spec) for r in (
            {"name": "lda"}, {"name": "probe", "C": 10.0},
            {"name": "mlp", "width_fraction": 0.25, "alpha": 1e-05},
            {"name": "knn", "T": 0.007}, {"name": "labelprop", "K": 100}))
          and S.check_config(cfg_of(geometry="average"), spec))


# ------------------------------------------------------------ 3 inputs, job
def test_inputs(spec, run, tmp):
    print("3 inputs and job")
    pins = S.check_pins(spec, run)
    check("pins checked", set(pins) == set(S.PINS))
    bad = dict(run, split=os.path.join(tmp, "split_bad"))
    shutil.copytree(run["split"], bad["split"])
    with open(os.path.join(bad["split"], "split_manifest.json"), "a") as fh:
        fh.write(" ")
    check("a pinned file changed: refused", raises(
        lambda: S.check_pins(spec, bad), S.SearchError, "split_manifest"))
    job = S.Job(spec, run, spec.job)
    check("classes: the 69 species in ascending AphiaID (5 and 6 digits)",
          job.C == 69 and job.species == sorted(job.species, key=int)
          and job.species != sorted(job.species))
    rows = list(D._csv_rows(os.path.join(run["draws"], spec.job,
                                         "draws.csv.gz"), D.DRAW_COLUMNS))
    pos = {k: i for i, k in enumerate(job.pool_keys)}
    ok_q, ok_ref = True, True
    for d, dr in enumerate(job.draws):
        q = sorted((pos[r[4]], r[6]) for r in rows
                   if r[0] == str(d) and r[2] == "query")
        ok_q &= q == sorted(zip(dr["q_rows"].tolist(), dr["q_dep"].tolist()))
        sets = [set(dr["refs"][k][0].tolist()) for k in job.ks]
        ok_ref &= all(a < b for a, b in zip(sets, sets[1:]))
        ok_ref &= not (sets[-1] & set(dr["q_rows"].tolist()))
        for k in job.ks:
            cnt = np.bincount(dr["refs"][k][1], minlength=job.C)
            ok_ref &= (cnt == k).all()
    check("queries and their deployments as in the draws file", ok_q)
    check("references: k per species, nested in k, apart from queries",
          ok_ref)
    cls = {sp: i for i, sp in enumerate(job.species)}
    ok = True
    for d, dr in enumerate(job.draws):
        for k in job.ks:
            want = sorted((cls[r[1]], pos[r[4]]) for r in rows
                          if r[0] == str(d) and r[2] == "ref"
                          and int(r[3]) <= k)
            got = sorted(zip(dr["refs"][k][1].tolist(),
                             dr["refs"][k][0].tolist()))
            ok &= want == got
    check("references at k: exactly the draws file's ranks 1..k", ok)
    for name, edit, text in (
            ("a crop both reference and query", "both", "both"),
            ("a gap in the reference ranks", "gap", "ranked")):
        bad = dict(run, draws=os.path.join(tmp, f"draws_{edit}"))
        shutil.copytree(run["draws"], bad["draws"])
        path = os.path.join(bad["draws"], spec.job, "draws.csv.gz")
        body = [list(r) for r in D._csv_rows(path, D.DRAW_COLUMNS)]
        if edit == "both":
            ref = next(r for r in body if r[2] == "ref" and r[0] == "0")
            q = next(r for r in body if r[2] == "query" and r[0] == "0")
            q[4] = ref[4]
        else:
            body = [r for r in body if not (r[0] == "0" and r[2] == "ref"
                                            and r[3] == "2")]
        with gzip.open(path, "wt", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(D.DRAW_COLUMNS)
            w.writerows(body)
        check(f"refused: {name}", raises(lambda: S.Job(spec, bad, spec.job),
                                         S.SearchError, text))
    check("the pool: every crop of the partition (a genus-only crop too)",
          "ozfish-genusonly" in pos and len(job.pool_keys) == len(set(
              job.pool_keys)))
    moved = dict(run, split=os.path.join(tmp, "split_moved"))
    os.makedirs(moved["split"])
    key = rows[0][4]
    with gzip.open(os.path.join(run["split"], "split_crops.csv.gz"), "rt",
                   encoding="utf-8", newline="") as fh:
        body = [r for r in csv.reader(fh)]
    for r in body[1:]:
        if r[0] == key:
            r[2] = r[5] = "train"
    with gzip.open(os.path.join(moved["split"], "split_crops.csv.gz"), "wt",
                   encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(body)
    check("a drawn crop outside the partition: refused", raises(
        lambda: S.Job(spec, moved, spec.job), S.SearchError,
        "not a validation crop"))
    return job


# ---------------------------------------------------------------- 4 vectors
def test_vectors(spec, run, job):
    print("4 vectors")
    vec = S.Vectors(spec, run)
    x = vec(PLANTED, job)
    check("processed pool vectors: unit length, float32", x.dtype ==
          np.float32 and np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5))
    from evaluate.wp9_store import Store
    from evaluate import processing as P
    views = [Store(run["embeddings"], "fake", "16px", "square_m10",
                   option=o).array(job.pool_keys, "cls@2")
             for o in ("none-orig", "none-mirror")]
    sv = np.asarray(job.pool_surveys)
    by_hand = P.Processor("survey", "whitening").fit(
        P.average_views(views), sv).transform(P.average_views(views), sv)
    check("mirror reads both views; processing as decision 3",
          np.array_equal(x, by_hand))
    check("one view differs from two", not np.array_equal(
        vec(cfg_of(tta="none"), job), x))
    check("equivalent geometries give identical vectors", np.array_equal(
        vec(cfg_of(geometry="square_m00"), job), x)
          and np.array_equal(vec(cfg_of(geometry="letterbox"), job),
                             vec(cfg_of(geometry="distort"), job)))


# ---------------------------------------------------------------- 5 planted
GRID = list(itertools.product(["final", "cls@2"],
                              ["letterbox", "distort", "square_m10",
                               "square_m00"],
                              ["none", "mirror"], ["none", "survey"],
                              ["none", "whitening"]))


def test_planted(spec, run, job, folder):
    print("5 planted answer (exhaustive grid, direct route)")
    vec = S.Vectors(spec, run)
    for ro, geo, tta, cen, sca in GRID:
        S.run_trial(cfg_of(ro, geo, "none", tta, cen, sca), "search", spec,
                    job, vec, folder, {"commit": "test"})
    S.run_trial(cfg_of(enhancement="clahe"), "search", spec, job, vec,
                folder, {"commit": "test"})
    recs = S.read_records(folder)
    win, tied = S.winner_and_ties(folder, spec.job)
    check(f"{len(recs)} trials scored", len(recs) == len(GRID) + 1)
    check("the planted configuration wins", win["config"] == PLANTED,
          S.canonical(win["config"]))
    check("tied with it: exactly its equivalent (square_m00)",
          [t["config"] for t in tied] == [cfg_of(geometry="square_m00")])
    by = {S.canonical(r["config"]): r["scores"]["areas_balanced"]
          for r in recs}
    pairs = [(cfg_of(ro, "letterbox", "none", t, c, s),
              cfg_of(ro, "distort", "none", t, c, s))
             for ro, _, t, c, s in GRID if _ == "letterbox"]
    check("equivalent pairs score identically, draw by draw",
          all(by[S.canonical(a)] == by[S.canonical(b)] for a, b in pairs))
    runner = sorted(recs, key=lambda r: -r["scores"]["mean_balanced"])[2]
    check("the next best is not tied (one planted element missing)",
          not classify_tie(win, runner), S.canonical(runner["config"]))
    clahe = [r for r in recs if r["config"]["enhancement"] == "clahe"][0]
    check("CLAHE's extra noise loses", clahe["scores"]["mean_balanced"]
          < win["scores"]["mean_balanced"])
    chance = 1 / 69
    check("the winner is far above chance", win["scores"]["mean_balanced"]
          > 5 * chance)
    return win


def classify_tie(a, b):
    from evaluate import metrics
    return metrics.paired_tie(a["scores"]["areas_balanced"],
                              b["scores"]["areas_balanced"])


# ------------------------------------------------------------ 6 other rules
def test_rules(spec, run, job, tmp):
    print("6 other rules")
    vec = S.Vectors(spec, run)
    folder = os.path.join(tmp, "rules")
    for rule in ({"name": "lda"}, {"name": "knn", "T": 0.07},
                 {"name": "probe", "C": 1.0}):
        rec, _ = S.run_trial(cfg_of(rule=rule), "search", spec, job, vec,
                             folder, {"commit": "test"})
        m = rec["scores"]["mean_balanced"]
        check(f"{rule['name']}: runs, area {m:.3f}, above chance",
              np.isfinite(m) and m > 3 / 69)
    from evaluate import metrics
    knn = cfg_of(rule={"name": "knn", "T": 0.07})
    X = vec(knn, job)
    got, _ = S.score_trial(knn, spec, job, X)
    res = {}
    for d, dr in enumerate(job.draws):
        Q = X[dr["q_rows"]]
        for k in job.ks:
            rows, y = dr["refs"][k]
            sc = classify.soft_knn(X[rows], y, Q, 69, 0.07, 20)
            pr = classify.nearest_prototype(X[rows], y, Q, 69)
            res[(d, k)] = (classify.ranked(sc, pr, top=3), dr["q_true"],
                           dr["q_dep"])
    want = metrics.score_configuration(res, job.ks, 10, 69)
    check("the trial = rules, ties (by prototype) and scoring by hand "
          "(soft k-NN)", all(np.array_equal(got[k], want[k]) for k in want))
    flat = classify.soft_knn
    classify.soft_knn = lambda ref, y, query, C, *a, **k: np.zeros(
        (len(query), C))
    try:
        tie, _ = S.score_trial(knn, spec, job, X)
    finally:
        classify.soft_knn = flat
    proto, _ = S.score_trial(cfg_of(), spec, job, X)
    check("a rule scoring every class alike falls to nearest prototype "
          "(ties inside the trial)", all(np.array_equal(tie[k], proto[k])
                                         for k in proto))
    seen = {"mlp": [], "graph": [], "prop": []}
    real_mlp, real_graph = classify.mlp_on_probe, classify.LabelGraph

    def spy_mlp(ref, y, query, C, probe, wf, alpha, seed, dev="cpu"):
        seen["mlp"].append((len(ref), wf, alpha, seed,
                            torch_equal(probe, classify.probe_fit(
                                ref, y, C, 1.0, dev))))
        return classify.nearest_prototype(ref, y, query, C, dev)

    class SpyGraph:
        def __init__(self, pool, K, gamma=3, dev="cpu"):
            seen["graph"].append((np.shape(pool), K, gamma))

        def propagate(self, ref_nodes, y, query_nodes, C, alpha, iters):
            seen["prop"].append((np.asarray(ref_nodes).copy(),
                                 np.asarray(query_nodes).copy(), alpha,
                                 iters))
            return np.zeros((len(query_nodes), C))
    classify.mlp_on_probe, classify.LabelGraph = spy_mlp, SpyGraph
    try:
        S.score_trial(cfg_of(rule={"name": "mlp", "width_fraction": 0.25,
                                   "alpha": 1e-4}), spec, job,
                      S.Vectors(spec, run)(PLANTED, job))
        S.score_trial(cfg_of(rule={"name": "labelprop", "K": 30}), spec,
                      job, S.Vectors(spec, run)(PLANTED, job))
    finally:
        classify.mlp_on_probe, classify.LabelGraph = real_mlp, real_graph
    want = [classify.mlp_seed(12345, "main-validation", d, k)
            for d in range(10) for k in job.ks]
    check("MLP: seed per draw and k from the spec's rule",
          [s[3] for s in seen["mlp"]] == want)
    check("MLP: settings passed; the probe at C = 1 underneath",
          all(s[1] == 0.25 and s[2] == 1e-4 and s[4] for s in seen["mlp"]))
    check("label propagation: one graph per configuration, over the pool, "
          "K and gamma from the spec", seen["graph"] == [
              ((len(job.pool_keys), 16), 30, 3)])
    ok = len(seen["prop"]) == 40
    for i, (refs, qs, alpha, iters) in enumerate(seen["prop"]):
        d, k = divmod(i, 4)
        dr = job.draws[d]
        ok &= np.array_equal(refs, dr["refs"][job.ks[k]][0]) and \
            np.array_equal(qs, dr["q_rows"]) and alpha == 0.99 and iters == 20
    check("label propagation: reference and query nodes per draw and k; "
          "alpha and iterations from the spec", ok)


def torch_equal(a, b):
    return all(np.array_equal(x.cpu().numpy(), z.cpu().numpy())
               for x, z in zip(a, b))


# ----------------------------------------------------------------- 7 record
def test_record(spec, run, job, folder, win, tmp):
    print("7 record")
    vec = S.Vectors(spec, run)
    n = len(S.read_records(folder))
    rec, reused = S.run_trial(PLANTED, "search", spec, job, vec, folder,
                              {"commit": "test"})
    check("a scored configuration is reused, not rescored", reused
          and rec["trial"] == win["trial"]
          and len(S.read_records(folder)) == n)
    other = os.path.join(tmp, "rerun")
    again, _ = S.run_trial(PLANTED, "rerun", spec, job, vec, other,
                           {"commit": "test"})
    check("a rerun elsewhere: identical numbers, exactly",
          again["scores"] == win["scores"])
    scores, _ = S.score_trial(PLANTED, spec, job, vec(PLANTED, job))
    check("floats round-trip through the JSON file", all(
        np.array_equal(np.asarray(scores[k]), np.asarray(v))
        for k, v in win["scores"].items()))
    path = S.trial_path(folder, win["trial"], win["config_id"])
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)
    check("the file: trials/<trial>_<config id>.json (the README's layout)",
          os.path.relpath(path, folder) == os.path.join(
              "trials", f"{win['trial']:05d}_{win['config_id']}.json"))
    check("the record holds decision 5's numbers and decision 7c's fields",
          set(raw) == {"trial", "step", "job", "config", "config_id",
                       "scores", "timings", "provenance"}
          and np.shape(raw["scores"]["species_balanced"]) == (10, 4, 69)
          and np.shape(raw["scores"]["top3_balanced"]) == (10, 4)
          and len(raw["scores"]["areas_crop"]) == 10)
    path = S.write_index(folder)
    with open(path, encoding="utf-8") as fh:
        idx = list(csv.DictReader(fh))
    recs = S.read_records(folder)
    check("trials_index.csv from the JSON files", [
        (int(r["trial"]), r["config_id"], float(r["mean_balanced"]))
        for r in idx] == [(r["trial"], r["config_id"],
                           r["scores"]["mean_balanced"]) for r in recs])
    check("no .part left", not any(
        f.endswith(".part") for f in os.listdir(folder)
        + os.listdir(os.path.join(folder, "trials"))))
    check("a trial is never overwritten, nor its number reused", raises(
        lambda: S.write_record(folder, win), S.SearchError, "never")
          and raises(lambda: S.write_record(folder, dict(
              win, config=cfg_of(tta="none"),
              config_id=S.config_id(cfg_of(tta="none")))), S.SearchError,
              "never"))

    def planted(where, rec, trial, cid):
        p = S.trial_path(where, trial, cid)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
        return p
    bad = os.path.join(tmp, "tampered")
    planted(bad, dict(win, config=cfg_of(tta="none")), win["trial"],
            win["config_id"])
    check("a record whose configuration was edited: refused", raises(
        lambda: S.read_records(bad), S.SearchError, "config_id"))
    bad = os.path.join(tmp, "misnamed")
    planted(bad, win, 999, win["config_id"])
    check("a record under another trial's name: refused", raises(
        lambda: S.read_records(bad), S.SearchError, "holds trial"))
    bad = os.path.join(tmp, "twice")
    planted(bad, win, win["trial"], win["config_id"])
    other_cfg = cfg_of(tta="none")
    planted(bad, dict(win, config=other_cfg,
                      config_id=S.config_id(other_cfg)), win["trial"],
            S.config_id(other_cfg))
    check("a trial number used twice: refused", raises(
        lambda: S.read_records(bad), S.SearchError, "twice"))
    done = os.path.join(tmp, "complete")
    os.makedirs(done)
    open(os.path.join(done, "search_manifest.json"), "w").close()
    check("a complete backbone: refused", raises(
        lambda: S.run_trial(PLANTED, "search", spec, job, vec, done, {}),
        S.SearchError, "complete"))
    check("an unknown step, and the blend (the text step's): refused",
          all(raises(lambda st=st: S.run_trial(
              PLANTED, st, spec, job, vec, other, {}), S.SearchError,
              f"step {st!r}") for st in ("tpe", "blend")))


# ----------------------------------------------------------- 8 entry script
def test_entry(run, tmp):
    print("8 entry script")
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_search"))
    import importlib
    R = importlib.import_module("run")
    run2 = dict(run, out=os.path.join(tmp, "entry"))
    rp = os.path.join(tmp, "run_entry.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(run2, fh)
    clean = {"commit": "abc123", "dirty": False, "status": [], "diff": None}
    real_gs = R.git_state
    R.git_state = lambda root: clean
    try:
        out = io.StringIO()
        with redirect_stdout(out):
            R.main(["--run", rp, "--step1", "--backbone", "fake"])
        text = out.getvalue()
        recs = S.read_records(os.path.join(run2["out"], "fake"))
        check("step 1 scored and recorded as trial 0, provenance kept",
              len(recs) == 1 and recs[0]["step"] == "step1"
              and recs[0]["provenance"]["commit"] == "abc123"
              and "trial 0 (step1)" in text, text.splitlines()[0])
        # code part 4: --config and --step removed (only the procedure's own
        # steps are scored); a configuration already scored is reported
        out = io.StringIO()
        with redirect_stdout(out):
            R.main(["--run", rp, "--step1", "--backbone", "fake"])
        check("step 1 again: reported, not rescored",
              len(S.read_records(os.path.join(run2["out"], "fake"))) == 1
              and "already scored, trial 0" in out.getvalue())
        cp = os.path.join(tmp, "cfg.json")
        with open(cp, "w") as fh:
            json.dump(cfg_of(rule={"name": "knn", "T": 0.07}), fh)
        with redirect_stderr(io.StringIO()):
            gone = raises(lambda: R.main(["--run", rp, "--config", cp]),
                          SystemExit)
        check("--config refused (removed in code part 4), nothing written",
              gone
              and len(S.read_records(os.path.join(run2["out"], "fake"))) == 1)
        check("an unknown backbone: refused, nothing written", raises(
            lambda: R.main(["--run", rp, "--step1", "--backbone", "nofish"]),
            SystemExit, "NOT SCORED")
              and len(S.read_records(os.path.join(run2["out"], "fake"))) == 1)
        R.git_state = lambda root: dict(clean, dirty=True, status=["M x"])
        check("a dirty tree: refused", raises(
            lambda: R.main(["--run", rp, "--step1", "--backbone", "fake"]),
            SystemExit, "uncommitted"))
    finally:
        R.git_state = real_gs


def main():
    tmp = tempfile.mkdtemp(prefix="search_trial_")
    try:
        run, root, nfix = build(os.path.join(tmp, "world"))
        assert nfix == 69, nfix
        spec = S.Spec(run["spec"], root)
        test_spec(tmp)
        test_config(spec)
        job = test_inputs(spec, run, tmp)
        test_vectors(spec, run, job)
        folder = os.path.join(run["out"], "fake")
        win = test_planted(spec, run, job, folder)
        test_rules(spec, run, job, tmp)
        test_record(spec, run, job, folder, win, tmp)
        test_entry(run, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
