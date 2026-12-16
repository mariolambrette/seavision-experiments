"""Checks of the text step (evaluate/text_step.py; schedule WP25, the text
part; project doc "WP25 config decisions", "The text part of the search",
points 1-3), on the made-up world of tests/search_world.py, with every answer
worked out by hand or by a second, independent implementation.

  1  text        a species' vector found by its AphiaID in a table in another
                 order; every way the files can be wrong refused
  2  configs     60 zero-shot configurations, 72 for SigLIP 2, and 9 blends,
                 in the spec's order, against lists written by hand
  3  zero-shot   against a second implementation; no reference crop read; the
                 same at every k; ties to the lowest AphiaID; the planted best
  4  winner's    the probabilities the blend takes from the winner, by hand:
     side        the tree route's own, the direct route's at the logit scale,
                 LDA at k = 1 as nearest prototype
  5  ranking     blended ties by hand: the winner's score, nearest prototype,
                 lowest AphiaID; minus infinity
  6  blends      at weight 0 every rule on every route gives the winner back,
                 every number; blends against a second implementation; one pass
                 gives what separate passes give; which image vectors are read
  7  the step    run.py --text end to end; killed twice and resumed; the files,
                 the three results and their comparison by hand; the search's
                 folder untouched
  8  refusals    no text side, no finished search, another spec, a changed
                 winner, records that are not this run's, a closed folder
  9  checks      X1-X6, each shown to fail on a folder broken for it
 10  GPU         the blends on cuda:0, deterministic, as the CPU's

On Linux the files still open after each reading are listed, because Windows
could not delete them.
"""
from __future__ import annotations

import contextlib
import copy
import csv
import gzip
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from itertools import product

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import classify as K  # noqa: E402
from evaluate import search as S  # noqa: E402
from evaluate import text_step as X  # noqa: E402
from search_world import TEXT_FORMS, TEXT_SCALE, build, cfg_of, \
    write_text_manifest  # noqa: E402

FAILS = []
SPEC = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
WINNER = cfg_of(rule={"name": "prototype", "T": 0.07}, route="tree")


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


def guarded(name, fn):
    try:
        return fn()
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        check(f"{name}: ran to the end", False,
              f"{type(e).__name__}: {str(e)[:300]}")


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


def quiet(*a, **k):
    pass


def held(folder):
    """Files under folder this process still holds open (Linux only)."""
    inside, out = os.path.realpath(folder) + os.sep, []
    if os.path.isdir("/proc/self/fd"):
        out = [os.path.realpath(f"/proc/self/fd/{f}")
               for f in os.listdir("/proc/self/fd")]
        with open("/proc/self/maps") as fh:
            out += [ln.split(None, 5)[-1].strip() for ln in fh]
    return [p for p in out if p.startswith(inside)]


def dump(path, doc):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def cut(job, draws=2, ks=(1, 5)):
    """The job's first draws and ks, for the rules that take time."""
    j = copy.copy(job)
    j.draws, j.n_draws, j.ks = job.draws[:draws], draws, list(ks)
    return j


class World:
    """The shared world, its job, and what reads it."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.run, self.root, _ = build(os.path.join(tmp, "world"))
        self.spec = S.Spec(self.run["spec"], self.root)
        self.job = S.Job(self.spec, self.run, self.spec.job)
        self.vec = S.Vectors(self.spec, self.run)
        self.route = S.job_route(self.spec, self.run, self.job)
        self.text = X.Text(self.spec, self.run, "fake", self.job.species)

    def prov(self, **other):
        return {"commit": "abc", "dirty": False, "versions": {"v": "1"},
                "spec_sha256": self.spec.sha256, "run_yaml_sha256": "r",
                "inputs_sha256": {"a": "b"}, "device": {}, **other}

    def closed_search(self, folder, cfg=WINNER, **man):
        """A finished search's folder as the text step reads it: the winner
        scored for real, its record by search.write_winner, and a manifest
        with the fields of close_search's (that the real one has them is
        checked in tests/test_search_manifest.py, on close_search's own)."""
        rec, _ = S.run_trial(cfg, "search", self.spec, self.job, self.vec,
                             folder, self.prov(), route=self.route)
        rank = S.rank_scores(cfg, self.spec, cut(self.job),
                             self.vec(cfg, self.job), self.route)
        sha = S.write_winner(folder, self.spec, rec, [], rank, ["a"], [["1"]],
                             self.prov())
        dump(os.path.join(folder, S.MANIFEST), {
            "backbone": "fake", "job": self.spec.job,
            "checks": {"M1": {"passed": True, "problems": []}},
            "provenance": self.prov(), "winner_record_sha256": sha,
            "winner": {"trial": rec["trial"],
                       "config_id": rec["config_id"]}, **man})
        return rec


# ------------------------------------------------------------------ 1 text
def test_text(w, tmp):
    print("1 text vectors")
    sp, folder = w.job.species, w.run["text"]
    ids = load(os.path.join(folder, "fake", "done.json"))["species_id"]
    raw = np.load(os.path.join(folder, "fake", "vectors.npy"))
    check("the world's table: 74 species in descending order, five of them "
          "not the job's", len(ids) == 74 and ids == sorted(ids)[::-1]
          and len(set(map(str, ids)) - set(sp)) == 5)
    check("each species' three vectors found by its AphiaID, in class order",
          list(w.text.vectors) == TEXT_FORMS and all(
              np.array_equal(w.text.vectors[f][c], raw[ids.index(int(s)), j])
              for c, s in enumerate(sp) for j, f in enumerate(TEXT_FORMS)))
    check("control: taken in the table's own order they would be wrong",
          not np.array_equal(w.text.vectors["common"], raw[:69, 1]))
    check("the model's own logit scale, from the manifest",
          w.text.scale == TEXT_SCALE)
    check("no file left open", not held(folder), str(held(folder)))

    def broken(fn, rewrite=True, **man):
        """Text over a copy changed by fn, its manifest rewritten to match
        (or not)."""
        d = tempfile.mkdtemp(dir=tmp)
        t = os.path.join(d, "v3_text")
        shutil.copytree(folder, t)
        fn(os.path.join(t, "fake"))
        if rewrite:
            write_text_manifest(t, **man)
        return lambda sp=sp: X.Text(w.spec, dict(w.run, text=t), "fake", sp)

    def done(**change):
        def fn(f):
            p = os.path.join(f, "done.json")
            d = load(p)
            dump(p, {**d, **{k: v(d[k]) for k, v in change.items()}})
        return fn

    def vectors(fn):
        def go(f):
            p = os.path.join(f, "vectors.npy")
            np.save(p, fn(np.load(p)))
        return go
    check("control: an unchanged copy is read",
          broken(lambda f: None)().scale == TEXT_SCALE)
    for name, fn, kw, text in (
            ("the vectors changed after the manifest",
             vectors(lambda v: v * 1.0000001), {"rewrite": False},
             "vectors.npy differs"),
            ("their record changed after the manifest",
             done(species_id=lambda s: s[::-1]), {"rewrite": False},
             "done.json differs"),
            ("the forms in another order", done(text_forms=lambda f: f[::-1]),
             {}, "forms"),
            ("a row fewer than the species", vectors(lambda v: v[1:]), {},
             "73"),
            ("a species listed twice",
             done(species_id=lambda s: [s[0]] + s[:-1]), {}, "73 species"),
            ("two forms instead of three", vectors(lambda v: v[:, :2]), {},
             "74, 2"),
            ("a species of the job without names",
             done(species_id=lambda s: [7 if i == 99_995 else i
                                        for i in s]), {}, "'99995'"),
            ("a logit scale of 0", lambda f: None, {"scale": 0.0},
             "logit scale"),
            ("a logit scale that is not a number", lambda f: None,
             {"scale": float("nan")}, "logit scale"),
            ("a manifest with a failed check", lambda f: None,
             {"passed": False}, "did not all pass")):
        check(f"refused: {name}", raises(broken(fn, **kw), S.SearchError,
                                         text))
    check("refused: a backbone the manifest does not hold", raises(
        lambda: X.Text(w.spec, w.run, "other", sp), S.SearchError,
        "no other"))


# --------------------------------------------------------------- 2 configs
def test_configs(w):
    print("2 configurations")
    geos = ["letterbox", "distort", "square_m00", "square_m10", "average"]
    hand = [{"backbone": "fake", "kind": "zeroshot", "form": f,
             "geometry": g, "enhancement": e, "tta": t} for f, g, e, t in
            product(TEXT_FORMS, geos, ["none", "clahe"], ["none", "mirror"])]
    got = X.zeroshot_configs(w.spec, "fake")
    check("60 by hand: form, geometry (average last), enhancement, TTA",
          got == hand and len(got) == 60)
    real = S.Spec(SPEC, ROOT)
    n = {b: X.zeroshot_configs(real, b) for b in real.rules["text_backbones"]}
    check("the real spec: 60, 60 and 60, and 72 for SigLIP 2 (its native "
          "geometry too)", {b: len(c) for b, c in n.items()} == {
              "clip_laion2b": 60, "bioclip2": 60, "bioclip25_huge": 60,
              "siglip2_naflex": 72}
          and {c["geometry"] for c in n["siglip2_naflex"]} == {
              *geos, "native"})
    check("the blends by hand: weight, then form; each names its winner",
          X.blend_configs(w.spec, "fake", "ab") == [
              {"backbone": "fake", "kind": "blend", "winner": "ab",
               "weight": x, "form": f} for x in (0.25, 0.5, 0.75)
              for f in TEXT_FORMS])
    ids = {S.config_id(c) for c in got + X.blend_configs(w.spec, "fake", "ab")
           + X.blend_configs(w.spec, "fake", "cd")}
    check("every configuration its own id, another winner's blends too",
          len(ids) == 78)


# ------------------------------------------------------------- 3 zero-shot
def recall_by_hand(pred, dr, C):
    """Macro recall of one draw, deployments weighing equally within their
    species (a second implementation)."""
    per = {}
    for p, t, dep in zip(pred, dr["q_true"], dr["q_dep"]):
        per.setdefault(t, {}).setdefault(dep, []).append(p == t)
    return np.mean([np.mean([np.mean(h) for h in per[c].values()])
                    for c in range(C)])


def test_zeroshot(w):
    print("3 zero-shot")
    job, text = w.job, w.text
    cfg = X.zeroshot_configs(w.spec, "fake")[9]
    check("the configuration scored: scientific, square_m00, none, mirror",
          [cfg[k] for k in ("form", "geometry", "enhancement", "tta")]
          == ["scientific", "square_m00", "none", "mirror"])
    F = X.image_side(w.vec, cfg, job, text)
    views = w.vec.views(cfg, job, "final")
    f2 = sum(v / np.linalg.norm(v.astype(np.float64), axis=1)[:, None]
             for v in views)
    f2 /= np.linalg.norm(f2, axis=1)[:, None]
    check("the image side: `final`, both views, averaged, unit length, "
          "nothing else", len(views) == 2 and np.abs(F - f2).max() < 1e-6)
    T = text.vectors["scientific"]
    sc = X.score_zeroshot(F, T, job)
    hand = [recall_by_hand((f2[dr["q_rows"]] @ T.T).argmax(1), dr, job.C)
            for dr in job.draws]
    check("every draw's recall as the second implementation's",
          np.allclose(sc["macro_balanced"][:, 0], hand, atol=1e-12),
          f"mean {np.mean(hand):.4f}")
    check("the same at every k, so the area is the recall",
          (sc["species_balanced"] == sc["species_balanced"][:, :1]).all()
          and np.allclose(sc["areas_balanced"], hand, atol=1e-12))
    bare = copy.copy(job)
    bare.draws = [{k: v for k, v in d.items() if k != "refs"}
                  for d in job.draws]
    check("no reference crop is read: the same without them",
          np.array_equal(X.score_zeroshot(F, T, bare)["species_balanced"],
                         sc["species_balanced"]))
    same = T.copy()
    same[40] = same[7]
    top = [K.ranked(K.zero_shot(F, same), np.zeros((len(F), 69)))]
    mine = X.zeroshot_rankings(F, same, text.scale, job)(0, 5)[0]
    q = job.draws[0]["q_rows"]
    where = [(list(r).index(7), list(r).index(40)) for r in mine]
    check("two species with one name: the lower AphiaID first, always",
          all(b == a + 1 for a, b in where)
          and np.array_equal(mine, top[0][q]))
    order, lp = X.zeroshot_rankings(F, T, text.scale, job)(3, 20)
    z = text.scale * (f2[job.draws[3]["q_rows"]] @ T.T)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    check("its probabilities: softmax of the logit scale times the cosine",
          np.abs(np.exp(lp) - p).max() < 1e-6
          and np.array_equal(order[:, 0], p.argmax(1)))
    check("refused: text of another width", raises(lambda: X.image_side(
        w.vec, cfg, job, type("T", (), {"vectors": {"a": T[:, :8]}})),
        S.SearchError, "16 wide, the text 8"))


# --------------------------------------------------------- 4 winner's side
def test_image_probabilities():
    print("4 the winner's probabilities")

    def soft(x):
        e = np.exp(np.asarray(x, float))
        return e / e.sum()

    def got(name, scores, k=5, route="direct", scale=10.0, **rule):
        cfg = cfg_of(rule={"name": name, **rule}, route=route)
        return X.image_probabilities(cfg, np.array([scores]), k, scale)[0]
    d2 = [-0.2, -0.6, -1.0]
    check("direct prototype: at the logit scale, softmax(-scale d^2 / 2)",
          np.allclose(got("prototype", d2), soft([-1, -3, -5])))
    check("direct LDA: its posterior at k = 5, nearest prototype's at k = 1",
          np.allclose(got("lda", d2), soft(d2))
          and np.allclose(got("lda", d2, k=1), soft([-1, -3, -5]))
          and not np.allclose(soft(d2), soft([-1, -3, -5])))
    logs = np.log([0.7, 0.2, 0.1])
    check("tree route: its own, whatever the logit scale and k",
          all(np.allclose(got("prototype", logs, T=0.07, route="tree",
                              scale=s, k=k), [0.7, 0.2, 0.1])
              for s in (1.0, 100.0) for k in (1, 5))
          and np.allclose(got("lda", logs, k=1, route="tree"),
                          [0.7, 0.2, 0.1]))
    check("... a species the tree excludes (minus infinity): 0",
          np.allclose(got("knn", [0.0, -np.inf, -np.inf], T=0.07,
                          route="tree"), [1, 0, 0]))
    check("probe, MLP: softmax; k-NN: normalised votes",
          np.allclose(got("probe", d2, C=1.0), soft(d2))
          and np.allclose(got("mlp", d2, width_fraction=1.0, alpha=1e-4),
                          soft(d2))
          and np.allclose(got("knn", [3, 1, 0], T=0.07), [.75, .25, 0]))
    check("label propagation: negatives clipped, then normalised",
          np.allclose(got("labelprop", [0.3, -0.5, 0.1], K=10),
                      [.75, 0, .25]))


# --------------------------------------------------------------- 5 ranking
def test_ranking():
    print("5 the blend's ranking")
    p = np.array([[.4, .4, .2, 0.], [.25] * 4, [.25] * 4, [.1, .5, .3, .1]])
    s = np.array([[1., 2., 9., 9.], [-1e-9, -3e-4, -2e-5, -1.],
                  [-np.inf, 0, 0, -np.inf], [4., 3., 2., 1.]])
    q = np.array([[9., 0., 0., 0.], [-9., -2., -5., 0.], [-1., -2., -1., -1.],
                  [0.] * 4])
    want = [[1, 0, 2, 3], [0, 2, 1, 3], [2, 1, 0, 3], [1, 2, 0, 3]]
    check("by hand: probability; then the winner's score; then nearest "
          "prototype; then the lowest class",
          K.blend_ranked(p, s, q).tolist() == want
          and K.blend_ranked(p, s, q, top=2).tolist() == [r[:2]
                                                          for r in want])
    check("control: the other rules' tie rule would order rows 1 and 2 "
          "otherwise", K.ranked(p, q)[0].tolist() != want[0]
          and K.ranked(p, q)[1].tolist() != want[1])
    for name, bad in (("a NaN probability", (p * np.nan, s, q)),
                      ("a NaN winner's score", (p, s * np.nan, q)),
                      ("plus infinity", (p, np.full_like(s, np.inf), q)),
                      ("a NaN prototype score", (p, s, q * np.nan)),
                      ("shapes", (p, s[:, :3], q)),
                      ("prototype's shape", (p, s, q[:, :3])),
                      ("one query without its axis", (p[0], s[0], q[0]))):
        check(f"refused: {name}", raises(lambda bad=bad: K.blend_ranked(
            *bad), K.ClassifyError))


# ---------------------------------------------------------------- 6 blends
RULES = [("prototype", {}, "direct"), ("prototype", {"T": 0.07}, "tree"),
         ("prototype", {"T": 0.007}, "tree"), ("lda", {}, "direct"),
         ("lda", {}, "tree"), ("probe", {"C": 1.0}, "direct"),
         ("probe", {"C": 1.0}, "tree"),
         ("mlp", {"width_fraction": 0.25, "alpha": 1e-4}, "direct"),
         ("knn", {"T": 0.007}, "direct"), ("knn", {"T": 0.007}, "tree"),
         ("knn", {"T": 0.7}, "tree"), ("labelprop", {"K": 10}, "direct")]


def equal(a, b):
    return set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a)


def test_blends(w):
    print("6 blends")
    job = cut(w.job)
    for name, st, route in RULES:
        cfg = cfg_of(rule={"name": name, **st}, route=route, scaling="none")
        own, _ = S.score_trial(cfg, w.spec, job, w.vec(cfg, job), "cpu",
                               w.route)
        b = X.Blender(cfg, w.spec, job, w.vec, w.text, w.route, "cpu")
        zero, half = X.score_blends(b, [(0.0, "common"), (0.5,
                                                          "scientific")])
        check(f"{name} {st or ''} {route}: at weight 0 the winner, every "
              "number; at weight 0.5 not",
              equal(zero, own) and not equal(half, own))
    # a second implementation of the blend, on both routes
    for cfg in (cfg_of(centring="none", scaling="none", enhancement="clahe"),
                cfg_of(rule={"name": "prototype", "T": 0.07}, route="tree",
                       geometry="average", tta="none")):
        Xv, spied = w.vec(cfg, job), []
        real = w.vec.views

        def views(c, j, readout):
            spied.append((c["geometry"], c["enhancement"], c["tta"], readout))
            return real(c, j, readout)
        with patched(w.vec, "views", views):
            b = X.Blender(cfg, w.spec, job, w.vec, w.text, w.route, "cpu")
        check(f"{cfg['route']}: read once each, the winner's readout and "
              "`final`, under the winner's own geometry, enhancement and TTA",
              spied == [(cfg["geometry"], cfg["enhancement"], cfg["tta"], r)
                        for r in ("cls@2", "final")])
        f = sum(v / np.linalg.norm(v.astype(np.float64), axis=1)[:, None]
                for v in real(cfg, job, "final"))
        f /= np.linalg.norm(f, axis=1)[:, None]
        pairs = [(c["weight"], c["form"]) for c in X.blend_configs(
            w.spec, "fake", "ab")]
        got = X.score_blends(b, pairs)
        bad = []
        for (wt, form), sc in zip(pairs, got):
            for d, dr in enumerate(job.draws):
                for j, k in enumerate(job.ks):
                    S_, P = S._scores(cfg, w.spec, job, Xv, d, k, None,
                                      w.route)
                    z = S_ if cfg["route"] == "tree" else TEXT_SCALE * S_ / 2
                    z = z - z.max(1, keepdims=True)
                    img = np.exp(z) / np.exp(z).sum(1, keepdims=True)
                    t = TEXT_SCALE * (f[dr["q_rows"]]
                                      @ w.text.vectors[form].T)
                    txt = np.exp(t) / np.exp(t).sum(1, keepdims=True)
                    r = recall_by_hand(((1 - wt) * img + wt * txt).argmax(1),
                                       dr, job.C)
                    if abs(r - sc["macro_balanced"][d, j]) > 1e-12:
                        bad.append((wt, form, d, k))
        check(f"{cfg['route']}: the 9 blends as a second implementation's, "
              "every draw and k", not bad, str(bad[:3]))
        check("... one pass gives what each alone gives", all(
            equal(X.score_blends(b, [p])[0], g)
            for p, g in list(zip(pairs, got))[::4]))
        order, lp = b.rankings(0.5, "common")(1, 5)
        S_, P = S._scores(cfg, w.spec, job, Xv, 1, 5, None, w.route)
        check("... and the full record's ranking has probabilities that sum "
              "to 1, highest first",
              np.allclose(np.exp(lp).sum(1), 1) and (np.diff(
                  np.take_along_axis(lp, order, 1)) <= 0).all())
    # probabilities that tie exactly (as label propagation's clipped ones
    # can), which no crop of the world has: a stand-in blender

    class Ties:
        pass
    b = Ties()
    b.job = cut(w.job)
    n = [len(d["q_rows"]) for d in b.job.draws]
    true = [d["q_true"] for d in b.job.draws]

    def mix_at(d, k):
        right = np.zeros((n[d], 69))
        right[np.arange(n[d]), true[d]] = 1.0
        return lambda weight, form: (np.full((n[d], 69), 1 / 69), right,
                                     -right)
    b.at = mix_at
    sc = X.score_blends(b, [(0.0, "common")])[0]
    check("probabilities that tie exactly: the winner's own score decides, "
          "before nearest prototype (here it is always right)",
          (sc["species_balanced"] == 1).all())
    check("refused: a tree-route winner without the tree", raises(
        lambda: X.Blender(WINNER, w.spec, job, w.vec, w.text, None, "cpu"),
        S.SearchError, "needs the tree"))


# -------------------------------------------------------------- 7 the step
class Kill(BaseException):
    """A run killed: not an Exception, so nothing catches it."""


def tree_of(folder):
    """Every file under folder: {relative path: its content}, timings and
    start and end times taken out of the JSON files."""
    def bare(x):
        if isinstance(x, dict):
            return {k: bare(v) for k, v in x.items()
                    if k not in ("timings", "start", "end")}
        return [bare(v) for v in x] if isinstance(x, list) else x
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                raw = fh.read()
            rel = os.path.relpath(p, folder).replace(os.sep, "/")
            out[rel] = bare(json.loads(raw)) if f.endswith(".json") else raw
    return out


def run_py():
    s = importlib.util.spec_from_file_location("v3_run", os.path.join(
        ROOT, "experiments", "v3_search", "run.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    m.git_state = lambda r: {"commit": "abc", "dirty": False, "status": ""}
    return m


def test_step(w, tmp):
    print("7 the step, through run.py --text")
    R = run_py()
    win = w.closed_search(os.path.join(w.run["out"], "fake"))
    before = tree_of(w.run["out"])

    # one run.yaml for every run (its sha256 is in the records); a finished
    # folder is moved aside
    A, B = os.path.join(tmp, "text_first"), os.path.join(tmp, "text")
    rp = os.path.join(tmp, "run_text.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(w.run, out_text=B), fh)

    def go():
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--run", rp, "--text", "--backbone", "fake"])
        return buf.getvalue()
    said = go()
    check("a finished step run again: refused", raises(go, SystemExit,
                                                       "complete"))
    os.rename(B, A)
    a = os.path.join(A, "fake")
    man = load(os.path.join(a, X.MANIFEST))
    check("every check X1-X6 passed, the manifest written", list(
        man["checks"]) == list(X.CHECKS) and all(
            c["passed"] for c in man["checks"].values())
          and "text step complete" in said and said.count(": pass") == 6)
    recs = S.read_records(a)
    want = X.zeroshot_configs(w.spec, "fake") + X.blend_configs(
        w.spec, "fake", win["config_id"])
    check("69 records: trials 0-59 zero-shot, 60-68 the blends into the "
          "winner, in the spec's order",
          [(r["trial"], r["step"], r["config"]) for r in recs]
          == [(i, c["kind"], c) for i, c in enumerate(want)]
          and [r["step"] for r in recs] == ["zeroshot"] * 60 + ["blend"] * 9)
    files = set(tree_of(a))
    check("the folder holds the layout's files and no other", files == {
        X.MANIFEST, X.ZERO, X.INDEX,
        *(f"{x}/{f}" for x in ("text_on", "names_only")
          for f in ("result.json", "predictions.csv.gz")),
        *(f"trials/{r['trial']:05d}_{r['config_id']}.json" for r in recs),
        *(f"reruns/{r['trial']:05d}_{r['config_id']}.json" for r in recs
          if r["trial"] in (man["results"]["text_on"]["trial"],
                            man["results"]["names_only"]["trial"]))})

    def top(step):
        rs = [r for r in recs if r["step"] == step]
        m = [np.mean(r["scores"]["areas_balanced"]) for r in rs]
        return rs[int(np.argmax(m))]           # argmax: the first if equal
    res = man["results"]
    zs, bl = top("zeroshot"), top("blend")
    check("names only: the planted best, scientific with the mirror view, "
          "and of the two identical geometries the first",
          res["names_only"]["config"] == zs["config"]
          and [zs["config"][k] for k in ("form", "geometry", "tta")]
          == ["scientific", "square_m00", "mirror"]
          and zs["trial"] + 4 in res["names_only"]["ties"],
          f"trial {zs['trial']}, tied {res['names_only']['ties']}")
    check("text on: the best blend; text off: the search's winner",
          res["text_on"]["config"] == bl["config"]
          and res["text_off"]["config"] == WINNER
          and res["text_off"]["mean_balanced"]
          == win["scores"]["mean_balanced"])
    d = np.array(bl["scores"]["areas_balanced"]) - win["scores"][
        "areas_balanced"]
    c = man["text_on_against_text_off"]
    check("text on against text off by hand, draw by draw",
          c["mean_difference"] == d.mean()
          and np.isclose(c["se"], d.std(ddof=1) / 10 ** .5)
          and c["higher"] == ("text_on" if d.mean() > 0 else "text_off")
          and c["tied"] == (abs(d.mean()) < 2 * d.std(ddof=1) / 10 ** .5),
          str(c))
    check("recall at each k: the draws' mean; names only the same at all",
          all(np.allclose(res[n]["recall_by_k"],
                          np.mean(r["scores"]["macro_balanced"], 0))
              for n, r in (("text_off", win), ("text_on", bl),
                           ("names_only", zs)))
          and len(set(res["names_only"]["recall_by_k"])) == 1
          and man["ks"] == [1, 5, 20, 50])
    zero = load(os.path.join(a, X.ZERO))
    check("weight 0: the winner's numbers, all of them",
          zero["scores"] == win["scores"] and zero["weight"] == 0)
    with open(os.path.join(a, X.INDEX), encoding="utf-8") as fh:
        idx = list(csv.DictReader(fh))
    check("text_index.csv: one row per configuration, its fields and means",
          [(int(r["trial"]), r["kind"], r["form"], r["weight"], r["geometry"],
            float(r["mean_balanced"])) for r in idx]
          == [(r["trial"], r["config"]["kind"], r["config"]["form"],
               str(r["config"].get("weight", "")),
               r["config"].get("geometry", ""),
               r["scores"]["mean_balanced"]) for r in recs])
    for name, rec in (("text_on", bl), ("names_only", zs)):
        doc = load(os.path.join(a, name, "result.json"))
        with gzip.open(os.path.join(a, name, "predictions.csv.gz"), "rt",
                       encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        nq = sum(len(x["q_rows"]) for x in w.job.draws)
        hit = {}
        for r in rows:
            hit.setdefault((int(r["draw"]), int(r["k"])), []).append(
                (r["species"], r["deployment"], r["top1"] == r["species"]))
        got = []
        for (dd, k), h in sorted(hit.items()):
            per = {}
            for sp, dep, ok in h:
                per.setdefault(sp, {}).setdefault(dep, []).append(ok)
            got.append(np.mean([np.mean([np.mean(x) for x in v.values()])
                                for v in per.values()]))
        check(f"{name}: its predictions, one row per draw, k and query, give "
              "back its recorded recall; probabilities fall from the first",
              len(rows) == 4 * nq and np.allclose(
                  np.reshape(got, (10, 4)), rec["scores"]["macro_balanced"])
              and all(float(r["p1"]) >= float(r["p2"]) >= float(r["p5"])
                      for r in rows[::97])
              and doc["config_id"] == rec["config_id"]
              and all(doc[x] == rec["scores"][x] for x in (
                  "areas_balanced", "areas_crop", "mean_balanced")))
        check("... and its rank recall: species <= genus <= family <= order, "
              "read through the species",
              set(doc["rank_recall"]) == {"order", "family", "genus"}
              and rec["scores"]["mean_crop"] <= doc["rank_recall"]["genus"][
                  "ancestors"]["mean_crop"] <= doc["rank_recall"]["family"][
                  "ancestors"]["mean_crop"] <= doc["rank_recall"]["order"][
                  "ancestors"]["mean_crop"])
    check("every record names the text vectors' and the search manifest's "
          "sha256", all(set(r["provenance"]["inputs_sha256"]) == {
              *S.PINS, "text_manifest_sha256", "search_manifest_sha256"}
              for r in recs))
    check("the search's folder untouched", tree_of(w.run["out"]) == before)
    check("no file left open", not held(A), str(held(A)))
    # killed four times, each time writing one record, leaving a .part
    write, states = S.write_record, []
    b = os.path.join(B, "fake")
    for after in (13, 45, 2, 3):
        left = [after]

        def fn(*x):
            if not left[0]:
                with open(os.path.join(b, "trials", "x.part"), "w") as fh:
                    fh.write("half")
                raise Kill
            left[0] -= 1
            return write(*x)
        with patched(S, "write_record", fn):
            check(f"killed writing the record after {after} more",
                  raises(go, Kill))
        states.append((len(S.read_records(b)), os.path.exists(
            os.path.join(b, X.ZERO))))
    check("... in the zero-shot twice, between weight 0 and the first blend, "
          "and inside the blends", states == [
              (13, False), (58, False), (60, True), (63, True)], str(states))
    go()
    ta, tb = tree_of(a), tree_of(os.path.join(B, "fake"))
    diff = [k for k in set(ta) | set(tb) if ta.get(k) != tb.get(k)]
    check("resumed by the same command: every file as the uninterrupted "
          "run's, apart from times", not diff, str(diff[:4]))
    return a, win


# -------------------------------------------------------------- 8 refusals
def copy_of(w, tmp):
    """A copy of the finished search's folder and a run over it."""
    d = tempfile.mkdtemp(dir=tmp)
    shutil.copytree(w.run["out"], os.path.join(d, "search"))
    return d, dict(w.run, out=os.path.join(d, "search"),
                   out_text=os.path.join(d, "text"))


def step(w, run, prov=None):
    pins = X.check_pins(w.spec, run, "fake")
    return X.Step(w.spec, "fake", os.path.join(run["out_text"], "fake"),
                  os.path.join(run["out"], "fake"),
                  prov or w.prov(inputs_sha256=pins), w.job, w.vec, w.text,
                  w.route)


def test_refusals(w, tmp, win):
    print("8 refusals")
    R = run_py()
    s = yaml.safe_load(open(w.run["spec"], encoding="utf-8"))
    s["rules"]["text_backbones"] = []
    p = os.path.join(w.root, "experiments", "v3_search", "image.yaml")
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(s, fh, sort_keys=False)
    rp = os.path.join(tmp, "run_image.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(w.run, spec=p), fh)
    check("run.py --text: a backbone without a text side", raises(
        lambda: R.main(["--run", rp, "--text", "--backbone", "fake"]),
        SystemExit, "no text side"))
    check("... and --text without --backbone", raises(
        lambda: R.main(["--run", rp, "--text"]), SystemExit, "--backbone"))

    def bad(fn, text, then=step):
        d, run = copy_of(w, tmp)
        f = os.path.join(d, "search", "fake")
        run = fn(f, run) or run
        return raises(lambda: then(w, run), S.SearchError, text)

    def edit(name, **change):
        def fn(f, run):
            path = os.path.join(f, *name.split("/"))
            doc = load(path)
            for k, v in change.items():
                doc[k] = v(doc[k])
            dump(path, doc)
        return fn
    trial = os.path.basename(S.trial_path("", win["trial"],
                                          win["config_id"]))
    check("control: an unchanged copy is accepted",
          not bad(lambda f, r: None, ""))
    for name, fn, text in (
            ("no text folder in run.yaml", lambda f, r: dict(r, text=None),
             "no folder"),
            ("a search not complete",
             lambda f, r: os.remove(os.path.join(f, S.MANIFEST)),
             "after its image search is complete"),
            ("a search manifest with a failed check",
             edit(S.MANIFEST, checks=lambda c: {**c, "M5": {
                 "passed": False, "problems": ["x"]}}), "did not all pass"),
            ("... or with none", edit(S.MANIFEST, checks=lambda c: {}),
             "did not all pass"),
            ("another backbone's", edit(S.MANIFEST,
                                        backbone=lambda b: "x"), "x on"),
            ("another job's", edit(S.MANIFEST, job=lambda b: "main-test"),
             "on main-test"),
            ("a search made with another spec",
             edit(S.MANIFEST, provenance=lambda p: {
                 **p, "spec_sha256": "0"}), "another search spec"),
            ("winner.json changed", edit("winner/winner.json",
                                         step=lambda s: "x"), "differs"),
            ("the winner's trial changed (one area)",
             edit(f"trials/{trial}", scores=lambda s: {
                 **s, "areas_balanced": [0.5] + s["areas_balanced"][1:]}),
             "disagree"),
            ("... or its configuration", edit(
                f"trials/{trial}", config=lambda c: {**c, "tta": "none"}),
             "disagree")):
        check(f"refused: {name}", bad(fn, text))
    d, run = copy_of(w, tmp)
    other = os.path.join(d, "v3_text")
    shutil.copytree(w.run["text"], other)
    write_text_manifest(other, scale=21.0)
    check("refused: text vectors other than the spec's pin", raises(
        lambda: X.check_pins(w.spec, dict(run, text=other), "fake"),
        S.SearchError, "not the pinned"))
    j = copy.copy(w.job)
    j.name = "main-test"
    check("refused: another job", raises(lambda: X.Step(
        w.spec, "fake", d, os.path.join(run["out"], "fake"), w.prov(), j,
        w.vec, w.text, w.route), S.SearchError, "runs on main-validation"))


# ---------------------------------------------------------------- 9 checks
def test_checks(w, tmp, a, win):
    print("9 checks X1-X6")
    pins = X.check_pins(w.spec, w.run, "fake")
    man = load(os.path.join(a, X.MANIFEST))
    prov = {k: v for k, v in man["provenance"].items()
            if k not in ("start", "end")}
    check("the finished step's provenance names the pins",
          prov["inputs_sha256"] == pins)
    on, names = (man["results"][x]["trial"] for x in ("text_on",
                                                      "names_only"))

    def reopened(fn=None, rescore=None, search=None):
        """The finished folder reopened (its manifest removed), changed by
        fn, then closed again, with a stand-in rescore and another search
        folder if given -> the checks that failed."""
        d = tempfile.mkdtemp(dir=tmp)
        f = os.path.join(d, "fake")
        shutil.copytree(a, f)
        os.remove(os.path.join(f, X.MANIFEST))
        if fn:
            fn(f)
        st = X.Step(w.spec, "fake", f, search or os.path.join(
            w.run["out"], "fake"), prov, w.job, w.vec, w.text, w.route)
        # what is not under test is not made again
        st.write_result = lambda which, rec, ties: man["results"][which][
            "record_sha256"]
        st.rescore = rescore or (lambda cfg: (_ for _ in ()).throw(Kill()))
        out = st.close(log=quiet)
        bad = [x for x, c in out["report"]["checks"].items()
               if c["passed"] is False]
        return bad, out, f

    def path(f, t):
        return next(os.path.join(f, "trials", n) for n in os.listdir(
            os.path.join(f, "trials")) if n.startswith(f"{t:05d}_"))

    def edited(p, fn):
        doc = load(p)
        fn(doc)
        dump(p, doc)

    def fails(fn, want, text):
        bad, out, f = reopened(fn)
        probs = [p for x in want for p in out["report"]["checks"][x][
            "problems"]]
        ok = (bad == want and not out["passed"]
              and os.path.exists(os.path.join(f, X.FAILED))
              and not os.path.exists(os.path.join(f, X.MANIFEST))
              and any(text in p for p in probs))
        return ok, f"{bad} {probs[:2]}"
    bad, out, f = reopened()
    check("control: reopened unchanged, every check passes", out["passed"]
          and not bad, str(bad))

    def rec(t, fn):
        return lambda f: edited(path(f, t), fn)

    def sc(t, key, fn):
        return rec(t, lambda d: d["scores"].__setitem__(key, fn(
            d["scores"][key])))

    def swap(f):
        p, q = path(f, 0), path(f, 1)
        x, y = load(p), load(q)
        x["trial"], y["trial"] = 1, 0
        os.remove(p), os.remove(q)
        for d in (x, y):
            dump(S.trial_path(f, d["trial"], d["config_id"]), d)
        reindex(f)

    def reindex(f):
        with open(os.path.join(f, X.INDEX), "w", encoding="utf-8",
                  newline="") as fh:
            fh.write(X.index_text(S.read_records(f)))

    def other_winner(f):
        for t in range(60, 69):
            d = load(path(f, t))
            os.remove(path(f, t))
            d["config"]["winner"] = "ab"
            d["config_id"] = S.config_id(d["config"])
            dump(S.trial_path(f, t, d["config_id"]), d)
        shutil.rmtree(os.path.join(f, "reruns"))
        reindex(f)

    def without(t):
        def fn(f):
            os.remove(path(f, t))
            reindex(f)
        return fn

    def zero(fn):
        return lambda f: edited(os.path.join(f, X.ZERO), fn)

    def one_k(d):                     # zero-shot that depends on k
        s = d["scores"]["species_crop"]
        s[3][2][5] = 1.0 - s[3][2][5]
    rr = os.path.join("reruns", os.path.basename(path(a, names)))

    def add(name, data):              # bytes added to the end of a file
        def fn(f):
            with open(os.path.join(f, *name.split("/")), "ab") as fh:
                fh.write(data)
        return fn

    def emptied(f):
        with open(path(f, 3), "w"):
            pass

    def rerun(fn):
        return lambda f: edited(os.path.join(f, rr), fn)
    for name, fn, want, text in (
            ("X1: a record from another commit",
             rec(5, lambda d: d["provenance"].update(commit="zz")), ["X1"],
             "trial 5: commit"),
            ("X1: weight 0 from another commit",
             zero(lambda d: d["provenance"].update(commit="zz")), ["X1"],
             "weight 0: commit"),
            ("X1: a mean not its areas'", sc(61, "mean_balanced",
                                             lambda v: v + 1e-9), ["X1",
                                                                   "X6"],
             "not its areas"),
            ("X1: a record that cannot be read", emptied, ["X1"],
             "unreadable"),
            ("X1: no weight-0 record", lambda f: os.remove(
                os.path.join(f, X.ZERO)), ["X1"], "unreadable"),
            ("X2: a zero-shot configuration missing", without(59), ["X2"],
             "68 configurations, 69 expected; first difference at trial 59"),
            ("X2: a blend missing", without(68), ["X2"],
             "first difference at trial 68"),
            ("X2: two configurations in each other's place", swap, ["X2"],
             "69 configurations, 69 expected; first difference at trial 0"),
            ("X2: blends into another winner", other_winner, ["X2"],
             "first difference at trial 60"),
            ("X2: a record on another job", rec(8, lambda d: d.update(
                job="main-test")), ["X2"], "trial 8: on main-test"),
            ("X2: zero-shot that differs between ks", rec(7, one_k), ["X2"],
             "trial 7: zero-shot differs"),
            ("X4: one draw's area one step away from the winner's",
             zero(lambda d: d["scores"]["areas_crop"].__setitem__(
                 4, float(np.nextafter(d["scores"]["areas_crop"][4], 1)))),
             ["X1", "X4"], "areas_crop"),
            ("X4: one query's top-3 in one draw", zero(
                lambda d: d["scores"]["top3_balanced"][2].__setitem__(
                    1, 0.5)), ["X4"], "top3_balanced"),
            ("X4: the weight-0 record of another winner", zero(
                lambda d: d.update(config_id="ab")), ["X4"],
             "another winner"),
            ("X5: a rerun differing in one draw", rerun(
                lambda d: (d["scores"]["areas_balanced"].__setitem__(3, 0.9),
                           d["scores"].update(
                    mean_balanced=float(np.mean(d["scores"][
                        "areas_balanced"])), sd_balanced=float(np.std(
                            d["scores"]["areas_balanced"], ddof=1))))),
             ["X5"], "differs at [('areas_balanced', 3)]"),
            ("X1 again after the reruns: a rerun from another commit",
             rerun(lambda d: d["provenance"].update(commit="zz")), ["X1"],
             f"rerun of trial {names}: commit"),
            ("X6: the index edited", add(X.INDEX, b"x\n"), ["X6"],
             "differs from the JSON"),
            ("X6: the index missing", lambda f: os.remove(os.path.join(
                f, X.INDEX)), ["X6"], "missing"),
            ("X6: a result changed", lambda f: edited(os.path.join(
                f, "text_on", "result.json"), lambda d: d.update(trial=1)),
             ["X6"], "text_on/result.json differs"),
            ("X6: ... a result not the best recomputed", lambda f: edited(
                os.path.join(f, "names_only", "result.json"),
                lambda d: d.update(ties=[])), ["X6"],
             "names_only: not the one recomputed"),
            ("X6: predictions changed", add("text_on/predictions.csv.gz",
                                            b"x"), ["X6"],
             "text_on/predictions.csv.gz differs"),
            ("X6: a result missing", lambda f: os.remove(os.path.join(
                f, "names_only", "result.json")), ["X6"], "names_only/:")):
        ok, why = fails(fn, want, text)
        check(f"{name}: fails, no manifest", ok, "" if ok else why)

    def no_rerun(f):
        os.remove(os.path.join(f, rr))
    check("a rerun not yet made is made", raises(
        lambda: reopened(no_rerun), Kill))
    best = load(path(a, names))["scores"]
    bad, out, f = reopened(no_rerun, lambda cfg: (best, {"t": 1}))
    check("... and, exact, passes (control)", out["passed"], str(bad))
    bad, out, f = reopened(no_rerun, lambda cfg: (
        {**best, "mean_crop": 0.5}, {"t": 1}))
    check("X1 again after the reruns: one made now whose mean is not its "
          "areas': fails", bad == ["X1"] and "rerun of trial" in str(
              out["report"]["checks"]["X1"]), str(bad))
    st = step(w, dict(w.run, out_text=os.path.join(tmp, "none")))
    reads, real = [], w.vec.views

    def views(*x):
        reads.append(x[2])
        return real(*x)
    job2 = cut(w.job)
    st.job = job2
    st.blender()
    with patched(w.vec, "views", views):
        one = st.rescore(st.configs[64])[0]
        two = st.rescore(st.configs[9])[0]
    check("a rerun reads the image vectors again, though the run kept them, "
          "and scores the configuration it is given",
          reads == ["cls@2", "final", "final"] and equal(
              one, X.score_blends(st.blender(), [(0.5, "common")])[0])
          and equal(two, X.score_zeroshot(X.image_side(
              w.vec, st.configs[9], job2, w.text), w.text.vectors[
                  "scientific"], job2)))

    def made(t, bal, crop, kind="blend"):
        return {"trial": t, "step": kind, "config_id": str(t), "scores": {
            "areas_balanced": [bal + i / 100 for i in range(10)],
            "areas_crop": [crop] * 10}}
    top, tied = st.best([made(3, .3, .9), made(4, .5, .1), made(5, .5, .2),
                         made(6, .9, .9, "zeroshot")], "blend")
    check("the best by hand: of its own kind, by the balanced area, the "
          "first if equal, the other reported as tied",
          top["trial"] == 4 and [t["trial"] for t in tied] == [5])
    # X3: the search's folder changed while the step ran
    d, run = copy_of(w, tmp)
    sf = os.path.join(run["out"], "fake")
    st = X.Step(w.spec, "fake", os.path.join(d, "t"), sf, prov, w.job, w.vec,
                w.text, w.route)
    check("X3: unchanged, passes", st.x3_problems() == [])
    edited(os.path.join(sf, S.MANIFEST), lambda m: m.update(extra=1))
    check("X3 fails: the search manifest changed since the step began",
          "changed since" in str(st.x3_problems()))
    bad, out, f = reopened(search=sf)
    check("... and the step is not closed", bad == ["X3"]
          and not out["passed"], str(bad))
    st.provenance = {**prov, "inputs_sha256": {
        **pins, "search_manifest_sha256": X.sha256_file(
            os.path.join(sf, S.MANIFEST))}}
    check("X3: its new sha256 recorded, passes (control)",
          st.x3_problems() == [])
    st.winner = dict(st.winner, trial=9)
    check("X3 fails: the winner is not the one blended into",
          st.x3_problems() == ["the winner changed"])
    os.remove(os.path.join(sf, S.MANIFEST))
    check("X3 fails: the manifest gone", len(st.x3_problems()) == 1)
    # a failed step stays refused; records that are not this run's
    bad, out, f = reopened(without(59))
    st = X.Step(w.spec, "fake", f, os.path.join(w.run["out"], "fake"), prov,
                w.job, w.vec, w.text, w.route)
    check("after a failed check the step is refused, to run or to close",
          raises(lambda: st.run(log=quiet), S.SearchError, "examine")
          and raises(lambda: st.close(log=quiet), S.SearchError, "examine"))
    for name, fn, text in (
            ("from another commit", rec(5, lambda d: d["provenance"].update(
                commit="zz")), "commit differs"),
            ("at another configuration's place", swap,
             "not the configuration expected"),
            ("beyond the last", lambda f: (lambda d: dump(S.trial_path(
                f, 69, d["config_id"]), {**d, "trial": 69}))(load(
                    path(f, 68))), "trial 69: not the configuration")):
        d = tempfile.mkdtemp(dir=tmp)
        f = os.path.join(d, "fake")
        shutil.copytree(a, f)
        os.remove(os.path.join(f, X.MANIFEST))
        fn(f)
        st = X.Step(w.spec, "fake", f, os.path.join(w.run["out"], "fake"),
                    prov, w.job, w.vec, w.text, w.route)
        check(f"a record {name}: not resumed", raises(
            lambda: st.run(log=quiet), S.SearchError, text))
    # the comparison's rule, by hand
    def c(on_, off_):
        return X.compare({"scores": {"areas_balanced": on_}}, {"scores": {
            "areas_balanced": off_}}, 2.0)
    up, flat = [0.5, 0.6, 0.7], [0.4, 0.5, 0.5]
    got = [c(up, flat), c(flat, up), c(up, up), c([0.5, 0.4], [0.4, 0.5])]
    check("the comparison by hand: higher, lower, equal, and equal means",
          [(g["higher"], g["tied"]) for g in got[:3]] == [
              ("text_on", False), ("text_off", False), ("equal", True)]
          and np.isclose(got[0]["mean_difference"], 0.4 / 3)
          and np.isclose(got[1]["mean_difference"], -0.4 / 3)
          and np.isclose(got[0]["se"], 0.1 / 3) and got[3]["tied"],
          str(got[:2]))


# ------------------------------------------------------------------ 10 GPU
def test_gpu(w):
    import torch
    print("10 GPU (cuda:0, deterministic mode)")
    if not torch.cuda.is_available():
        print("  SKIP  no GPU here")
        return
    K.deterministic()
    job = cut(w.job)
    pairs = [(0.0, "common"), (0.5, "scientific")]
    for name, st, route in (("prototype", {"T": 0.07}, "tree"),
                            ("probe", {"C": 1.0}, "direct"),
                            ("labelprop", {"K": 10}, "direct")):
        cfg = cfg_of(rule={"name": name, **st}, route=route)

        def go(dev):
            return X.score_blends(X.Blender(cfg, w.spec, job, w.vec, w.text,
                                            w.route, dev), pairs)
        own, _ = S.score_trial(cfg, w.spec, job, w.vec(cfg, job), "cuda:0",
                               w.route)
        a, b, c = go("cuda:0"), go("cuda:0"), go("cpu")
        gap = max(abs(x["mean_balanced"] - y["mean_balanced"])
                  for x, y in zip(a, c))
        check(f"{name} {route}: identical twice, weight 0 the winner, as the "
              "CPU", all(equal(x, y) for x, y in zip(a, b))
              and equal(a[0], own) and gap < 0.01, f"largest gap {gap:.1e}")


def main():
    tmp = tempfile.mkdtemp(prefix="text_step_")
    try:
        w = guarded("the world", lambda: World(tmp))
        check("the shared world builds, with text", w is not None)
        if w is None:
            return
        guarded("1 text", lambda: test_text(w, tmp))
        guarded("2 configs", lambda: test_configs(w))
        guarded("3 zero-shot", lambda: test_zeroshot(w))
        guarded("4 probabilities", test_image_probabilities)
        guarded("5 ranking", test_ranking)
        guarded("6 blends", lambda: test_blends(w))
        made = guarded("7 the step", lambda: test_step(w, tmp))
        check("the step finished", made is not None)
        if made:
            guarded("8 refusals", lambda: test_refusals(w, tmp, made[1]))
            guarded("9 checks", lambda: test_checks(w, tmp, *made))
        guarded("10 GPU", lambda: test_gpu(w))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
        sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
