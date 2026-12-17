"""Checks of the winners (evaluate/winners.py, experiments/v3_winners/;
schedule WP27; project doc "WP27 config decisions", points 1-7), on a made-up
world, with every answer worked out by hand or by a second, independent
implementation.

The world is tests/search_world.py's, with six more species that stop at k =
1, 5 and 20 in the test partition (two each), five backbones (one of them
with a text side), their searches and the text step closed, and a git
repository of its own for the specs and chosen.json.

  1  spec        the committed spec; every value changed in turn is refused
  2  git         a file as it was at a commit; the rule must have been there
  3  choose      three of five by hand: ties, equal means, per crop; no score
                 in chosen.json
  4  finished    the closed folders, and every way they can be wrong
  5  jobs        main as the search reads it; the per-k tests and the curve
                 against a second reading of the draws; refusals
  6  numbers     a small example by hand; the world's against the search's
                 scorer; the recount catches every number nudged
  7  rankings    the shared pass against the search's and the text step's own
  8  the run     run.py --choose, --backbone and --summary; nothing scored
                 before the choice is committed or if validation differs;
                 killed and resumed; no score said before the checks
  9  checks      W1-W6, each shown to fail on a folder broken for it
 10  smoke       the smoke run's draws, sizes and refusals; no score written
 11  GPU         the smoke run on cuda:0 in a fresh process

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
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import redirect_stdout

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import search_world as SW  # noqa: E402
from evaluate import classify as K  # noqa: E402
from evaluate import draws as D  # noqa: E402
from evaluate import search as S  # noqa: E402
from evaluate import text_step as X  # noqa: E402
from evaluate import winners as W  # noqa: E402
from extract.provenance import git_state  # noqa: E402

FAILS = []
CHILD = "--smoke-child"
SPEC = os.path.join(ROOT, "experiments", "v3_winners", "spec.yaml")
PREFIX = ("experiments", "v3_winners")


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
    t0 = time.time()
    try:
        out = fn()
        print(f"     ({name}: {time.time() - t0:.0f} s)")
        return out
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


class Kill(BaseException):
    """A run killed: not an Exception, so nothing catches it."""


def held(folder):
    """Files under folder this process still holds open (Linux only)."""
    inside, out = os.path.realpath(folder) + os.sep, []
    if os.path.isdir("/proc/self/fd"):
        out = [os.path.realpath(f"/proc/self/fd/{f}")
               for f in os.listdir("/proc/self/fd")]
    return [p for p in out if p.startswith(inside)]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)


def read(path):
    with open(path, "rb") as fh:
        return fh.read()


def write(path, data):
    with open(path, "wb") as fh:
        fh.write(data)


def git(root, *args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", "-c",
         "commit.gpgsign=false", "-c", "core.autocrlf=false", *args],
        cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def commit(root, message="x"):
    """Everything committed -> the commit."""
    git(root, "add", "-A")
    git(root, "commit", "-q", "--allow-empty", "-m", message)
    return git(root, "rev-parse", "HEAD")


@contextlib.contextmanager
def recounted_once():
    """Within: winners.recount made once for the same bytes and taxa (the
    groups that break one thing at a time read the same files many times)."""
    real, made = W.recount, {}

    def once(data, taxa):
        key = (D.hashlib.sha256(data).hexdigest(), json.dumps(taxa))
        if key not in made:
            made[key] = real(data, taxa)
        return made[key]
    with patched(W, "recount", once):
        yield


# =================================================================== world
# Six species that stop at k = 1, 1, 5, 5, 20, 20 in test: deployments of
# these sizes. By hand, with 10 queries needed: [3, 12] gives 1 reference
# deployment of 3 and 12 queries (12 references would leave 3 queries), so
# k = 1; [6, 14] k = 5; [22, 15] k = 20 (37 crops cannot hold 50).
SMALL = [(3, 12), (2, 11), (6, 14), (7, 12), (22, 15), (25, 10)]
STOPS = [1, 1, 5, 5, 20, 20]
PER_K = {1: 75, 5: 73, 20: 71, 50: 69, 100: 7}     # 69 + 6, + 4, + 2, 69, 7
BACKBONES = ["b3", "fake", "b4", "plain", "b5"]     # fake has a text side
WINNERS = {
    "fake": SW.cfg_of(rule={"name": "prototype", "T": 0.07}, route="tree"),
    "plain": dict(SW.cfg_of(rule={"name": "knn", "T": 0.07}),
                  backbone="plain"),
    "b3": dict(SW.cfg_of(readout="patch_mean@2", tta="none"), backbone="b3"),
    "b4": dict(SW.cfg_of(readout="final", tta="none"), backbone="b4"),
    "b5": dict(SW.cfg_of(tta="none", scaling="none"), backbone="b5")}


def _records(n_species, train_sizes=(20,)):
    """The shared world's 69 species with more training crops (the smoke run
    needs them usable there), and the six of SMALL, in test and training."""
    recs, split, info, video = [], [], {}, 0
    for i in range(n_species):
        sp = str(99_990 + i)
        if i >= 69:
            parts = {"train": SMALL[i - 69], "test": SMALL[i - 69]}
        elif i % 10 == 0:
            parts = {p: (60, 50, 20, 12)
                     for p in ("train", "validation", "test")}
        else:
            sizes = (30 + i % 7, 22 + i % 5, 15, 12)
            parts = {p: sizes for p in ("train", "validation", "test")}
        for part, sizes in parts.items():
            for n in sizes:
                video += 1
                vid, survey = f"V{video:06d}", SW.SURVEYS[video % 4]
                for j in range(n):
                    key = f"ozfish-{SW.hx(f'{vid}|{sp}|{j}')[:12]}"
                    pub = f"uid-{vid}-{j:03d}"
                    recs.append([key, "ozfish", vid, survey, sp, f"Sp {sp}",
                                 f"Gen{i // 3}", pub])
                    split.append([key, "ozfish", part, vid, 0, part, pub])
                    info[key] = (i, survey)
    return recs, split, info


# The six species' places in the tree: one in G01 and one in a new genus of
# the placeholder family Fam01, two in a new family of a new order, one each
# in G28 and G11. By hand from the shared world's counts: 6 more species and
# categories, 1 more order and family, 2 more genera, 2 more under a
# placeholder.
SCHEME = SW.TREE_SCHEME + [
    (SW.EP, "Fam01", "G01", 1), (SW.EP, "Fam01", "G29", 1),
    ("Ord07", "Fam16", "G30", 2), ("Ord06", "Fam15", "G28", 1),
    ("Ord01", "Fam06", "G11", 1)]


def _hand_tree():
    h = copy.deepcopy(SW.HAND_TREE)
    h["categories"] += 6
    for rank, n in (("order", 1), ("family", 1), ("genus", 2),
                    ("species", 6)):
        h["nodes_by_rank"][rank] += n
    h["categories_by_node_rank"]["species"] += 6
    h["categories_with_placeholder"] += 2
    h["ozfish_species"].update(species=75, order_nodes=12)
    return h


def build(tmp):
    """The world under tmp -> (the search's run.yaml content, the
    repository's root)."""
    with patched(SW, "_records", _records), \
            patched(SW, "TREE_SCHEME", SCHEME), \
            patched(SW, "HAND_TREE", _hand_tree()):
        run, root, _ = SW.build(tmp, n_species=75)
    ext = os.path.join(root, "experiments", "v3_extract", "spec.yaml")
    one = SW._load(ext)["backbones"]["fake"]
    SW._dump({"backbones": {b: one for b in BACKBONES}}, ext)
    emb = run["embeddings"]
    for b in BACKBONES:
        if b != "fake":
            for opt in ("none-orig", "none-mirror"):
                at = ("16px", "square_m10", opt)
                shutil.copytree(os.path.join(emb, "fake", *at),
                                os.path.join(emb, b, *at))
    spec = SW._load(SPEC)
    spec["test"]["tests"]["per_k"]["species"] = dict(PER_K)
    spec["test"]["tests"]["k100_curve"]["species"] = 7
    os.makedirs(os.path.join(root, *PREFIX))
    SW._dump(spec, os.path.join(root, *PREFIX, "spec.yaml"))
    split = os.path.join(root, "experiments", "v3_split")   # the smoke run's
    os.makedirs(split, exist_ok=True)
    shutil.copy(os.path.join(ROOT, "experiments", "v3_split", "spec.yaml"),
                split)
    git(root, "init", "-q")
    return run, root


class World:
    """The world, with its five searches and one text step closed."""

    def __init__(self, tmp):
        self.tmp = tmp
        self.run, self.root = build(os.path.join(tmp, "world"))
        self.first = commit(self.root, "the specs")
        self.spec = W.Spec(os.path.join(self.root, *PREFIX, "spec.yaml"),
                           self.root)
        self.ss = self.spec.search
        self.vec = S.Vectors(self.ss, self.run)
        self.job = S.Job(self.ss, self.run, self.ss.job)
        self.route = S.job_route(self.ss, self.run, self.job)
        for b in BACKBONES:
            self.close_search(b)
        self.close_text()

    def prov(self, **other):
        return {"commit": self.first, "dirty": False, "versions": {"v": "1"},
                "spec_sha256": self.ss.sha256, "run_yaml_sha256": "r",
                "inputs_sha256": {"a": "b"}, "device": {}, **other}

    def close_search(self, b):
        """A finished search's folder as winners reads it: the winner scored
        for real, its record by search.write_winner, and the fields of
        close_search's manifest (that the real one has them is checked in
        tests/test_search_manifest.py, on close_search's own)."""
        folder = os.path.join(self.run["out"], b)
        rec, _ = S.run_trial(WINNERS[b], "search", self.ss, self.job,
                             self.vec, folder, self.prov(), route=self.route)
        sha = S.write_winner(folder, self.ss, rec, [], {}, ["a"], [["1"]],
                             self.prov())
        dump(os.path.join(folder, S.MANIFEST), {
            "backbone": b, "job": self.ss.job,
            "checks": {"M1": {"passed": True, "problems": []}},
            "provenance": self.prov(), "winner_record_sha256": sha,
            "sensitivity": S._sensitivity([rec], rec, []),
            "winner": {"trial": rec["trial"],
                       "config_id": rec["config_id"]}})

    def close_text(self):
        """fake's text step, by its own code."""
        sha = D.sha256_file(os.path.join(self.run["out"], "fake",
                                         S.MANIFEST))
        step = X.Step(self.ss, "fake",
                      os.path.join(self.run["out_text"], "fake"),
                      os.path.join(self.run["out"], "fake"),
                      self.prov(inputs_sha256={
                          "search_manifest_sha256": sha}),
                      self.job, self.vec,
                      X.Text(self.ss, self.run, "fake", self.job.species),
                      self.route)
        step.run(log=quiet)
        if not step.close(log=quiet)["passed"]:
            raise RuntimeError("the world's text step did not pass")


# ================================================================== 1 spec
def leaves(x, at=()):
    """Every (path, value) in nested mappings."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, (*at, k))
    else:
        yield at, x


def test_spec(w, tmp):
    print("1 spec")
    real = W.Spec(SPEC, ROOT)
    check("the committed spec is read; its tests in order",
          real.tests == ["main", "k1", "k5", "k20", "k50", "k100",
                         "k100_curve"] and real.raw["choose"]["keep"] == 3)
    check("the real counts of species", [real.expected(t)
                                         for t in real.tests]
          == [69, 249, 221, 147, 93, 47, 33])
    n = {b: real.results(b) for b in real.search.backbones}
    check("eight backbones; three results for the four with a text side, "
          "the winner alone for the others", len(n) == 8
          and sorted(map(len, n.values())) == [1] * 4 + [3] * 4
          and n["bioclip2"] == ["text_off", "text_on", "names_only"]
          and n["dinov2_vitl14_reg"] == ["text_off"])
    path, good = w.spec.path, read(w.spec.path)
    base = SW._load(path)

    def with_spec(doc):
        SW._dump(doc, path)
        try:
            return W.Spec(path, w.root)
        finally:
            write(path, good)
    counts = {("test", "tests", t, "species") for t in (
        "main", "k100_curve")} | {("test", "tests", "per_k", "species", k)
                                  for k in PER_K}
    missed, n = [], 0
    for at, value in leaves({s: base[s] for s in ("choose", "test",
                                                  "record")}):
        if at in counts:
            continue
        n += 1
        doc = copy.deepcopy(base)
        d = doc
        for k in at[:-1]:
            d = d[k]
        d[at[-1]] = value + 1 if isinstance(value, (int, float)) else (
            value[::-1] if isinstance(value, list) and len(value) > 1
            else "another")
        if not raises(lambda: with_spec(doc), S.SearchError):
            missed.append(at)
        d.pop(at[-1])
        if not raises(lambda: with_spec(doc), S.SearchError):
            missed.append((*at, "left out"))
    # by hand: 12 under choose, 15 under test, 8 under record
    check(f"each of the {n} rules changed, or left out, is refused",
          not missed and n == 35, str(missed or n))
    doc = copy.deepcopy(base)
    doc["test"]["tests"]["per_k"]["species"][5] = 72
    check("control: a count is read, not refused here (the draws check it)",
          with_spec(doc).expected("k5") == 72)
    for name, change, text in (
            ("a section too many", lambda d: d.update(extra=1), "sections"),
            ("a section missing", lambda d: d.pop("record"), "sections"),
            ("an input too many", lambda d: d["inputs"].update(x="y"),
             "sections"),
            ("a k too many in the counts", lambda d: d["test"]["tests"][
                "per_k"]["species"].update({200: 1}), "ks")):
        doc = copy.deepcopy(base)
        change(doc)
        check(f"refused: {name}", raises(lambda: with_spec(doc),
                                         S.SearchError, text))
    with patched(W, "TEST", json.loads(json.dumps(W.TEST).replace(
            "main-test", "main-validation"))):
        doc = copy.deepcopy(base)
        doc["test"]["tests"]["main"]["job"] = "main-validation"
        check("refused: a main test that is not the search spec's test job, "
              "even by a code that allows it", raises(
                  lambda: with_spec(doc), S.SearchError, "jobs"))


# =================================================================== 2 git
def test_git(w, tmp):
    print("2 git")
    root = tempfile.mkdtemp(dir=tmp)
    git(root, "init", "-q")
    write(os.path.join(root, "a.txt"), b"one\ntwo\n")
    c1 = commit(root)
    write(os.path.join(root, "a.txt"), b"one\nthree\n")
    c2 = commit(root)
    write(os.path.join(root, "a.txt"), b"not committed")
    check("a file as it was at each commit and at HEAD, not as it is on disk",
          [W.committed(root, c, "a.txt") for c in (c1, c2, "HEAD")]
          == [b"one\ntwo\n", b"one\nthree\n", b"one\nthree\n"])
    for name, at, f in (("a file that is not there", c1, "b.txt"),
                        ("a commit that is not there", "0" * 40, "a.txt")):
        check(f"refused: {name}", raises(lambda: W.committed(root, at, f),
                                         S.SearchError, "not in the"))
    for bad in ("abc", "--output=x", None, "main"):
        check(f"refused: {bad!r} as a commit", raises(
            lambda: W.committed(root, bad, "a.txt"), S.SearchError,
            "is not a commit"))
    check("line endings and final newlines do not count, letters do",
          W.normalised(b"a\r\nb\r\n\n") == b"a\nb" == W.normalised(b"a\nb")
          and W.normalised(b"a\nc") != b"a\nb")
    found = {"x": {"commits": {"search": w.first}},
             "y": {"commits": {"search": w.first, "text step": w.first}}}
    path, good = w.spec.path, read(w.spec.path)
    check("the rule was there first: no problem",
          W.rule_problems(w.spec, found) == [])
    try:
        # the world writes its specs as text, so on Windows they are \r\n
        # already: one of these two differs from the commit on either system
        unix = good.replace(b"\r\n", b"\n").rstrip()
        for name, data in (("Windows", unix.replace(b"\n", b"\r\n")),
                           ("Unix", unix)):
            write(path, data)
            check(f"... with {name} line endings on disk and no final "
                  "newline", W.rule_problems(w.spec, found) == [])
        write(path, good.replace(b"keep: 3", b"keep: 4"))
        bad = W.rule_problems(w.spec, found)
        check("the rule changed since: every search and text step named",
              len(bad) == 3 and all("has changed since" in p for p in bad)
              and bad[2].startswith("y, text step"), str(bad))
    finally:
        write(path, good)
    before = git(w.root, "rev-list", "--max-parents=0", "HEAD")
    check("(the first commit holds the spec)", before == w.first)
    git(w.root, "checkout", "-q", "--orphan", "bare")
    git(w.root, "rm", "-rq", "--cached", ".")
    git(w.root, "commit", "-q", "--allow-empty", "-m", "nothing")
    empty = git(w.root, "rev-parse", "HEAD")
    git(w.root, "checkout", "-q", "-f", "-B", "work", w.first)
    bad = W.rule_problems(w.spec, {"x": {"commits": {"search": w.first}},
                                   "y": {"commits": {"search": empty}}})
    check("a search from before the rule was committed: named, alone",
          len(bad) == 1 and bad[0].startswith("y, search")
          and "not in the repository" in bad[0], str(bad))


# ================================================================ 3 choose
def made_up(areas, crop, text=()):
    """finished()'s records for choose(), from areas by hand. Per crop the
    winners' areas run the other way, so a choice made on them differs."""
    out = {}
    for b, a in areas.items():
        def rec(a, kind):
            a = np.asarray(a, float)
            c = {"backbone": b, "kind": kind, "weight": 0.5}
            return {"trial": 7, "config": c, "config_id": S.config_id(c),
                    "scores": {"areas_balanced": a.tolist(),
                               "areas_crop": ((1 - a) / 2).tolist(),
                               "mean_balanced": float(a.mean()),
                               "sd_balanced": float(a.std(ddof=1)),
                               "mean_crop": float((1 - a.mean()) / 2),
                               "sd_crop": 0.0}}
        recs = {"text_off": rec(a, "win")}
        if b in text:
            recs.update(text_on=rec(np.asarray(a) + 0.3, "on"),
                        names_only=rec(np.asarray(a) + 0.4, "names"))
        out[b] = {"records": recs, "sha256": {"search_manifest_sha256": b},
                  "commits": {}, "crop": {"mean_crop": crop[b]}}
    return out


def test_choose(w):
    print("3 choose")
    flat = np.full(10, 0.5)
    # differences from the third (0.5 in every draw): b4's are 0.03 and
    # -0.01 in turn, mean 0.01, SD 0.0211 (n - 1), SE 0.0067: 0.01 < 2 SE,
    # tied; b3's are 0.01 in every draw, SE 0: not tied
    wave = np.tile([0.03, -0.01], 5)
    areas = {"b3": flat - 0.01, "fake": flat, "b4": flat - wave,
             "plain": flat + 0.2, "b5": flat + 0.1}
    crop = {"b3": 0.9, "fake": 0.1, "b4": 0.2, "plain": 0.3, "b5": 0.4}
    found = made_up(areas, crop, text=("fake",))
    c, t = W.choose(w.spec, found)
    check("the three highest means, best first",
          c["chosen"] == ["plain", "b5", "fake"])
    check("tied with the third: the one whose difference is under 2 SE, not "
          "the one with the same mean difference in every draw",
          c["tied_with_third"] == ["b4"])
    check("all five in order in the table", t["order"][:3] == c["chosen"]
          and set(t["order"][3:]) == {"b3", "b4"}
          and list(t["scores"]) == t["order"])
    check("text counts for nothing: fake's blend and names would be first",
          np.mean(found["fake"]["records"]["text_on"]["scores"][
              "areas_balanced"]) > 0.7 and c["chosen"][2] == "fake")
    check("per crop: each backbone's best by per-crop area, the best three; "
          "said to differ", t["per_crop"] == {
              "chosen": ["b3", "b5", "plain"], "same_three": False})
    same = made_up(areas, {**crop, "b3": 0.0})
    check("... the same three in another order: said to be the same",
          W.choose(w.spec, same)[1]["per_crop"] == {
              "chosen": ["b5", "plain", "b4"], "same_three": False}
          and W.choose(w.spec, made_up(areas, {
              "b3": 0, "fake": 3, "b4": 0, "plain": 1, "b5": 2}))[1][
                  "per_crop"] == {"chosen": ["fake", "b5", "plain"],
                                  "same_three": True})
    level = made_up({b: flat for b in areas}, {b: 0.5 for b in areas})
    c2, t2 = W.choose(w.spec, level)
    check("equal means: the first in the extraction spec's order, per crop "
          "too", c2["chosen"] == BACKBONES[:3] == t2["per_crop"]["chosen"]
          and c2["tied_with_third"] == BACKBONES[3:])

    def floats(x):
        if isinstance(x, dict):
            return [f for k, v in x.items() if k != "config"
                    for f in floats(v)]
        if isinstance(x, list):
            return [f for v in x for f in floats(v)]
        return [x] if isinstance(x, (int, float)) else []
    check("chosen.json holds no number outside the configurations, and no "
          "order of the others", floats(c) == []
          and list(c["backbones"]) == BACKBONES
          and set(c) == {"version", "chosen", "tied_with_third",
                         "backbones"})
    check("... but every result's configuration and the manifests' sha256",
          c["backbones"]["fake"] == {
              "search_manifest_sha256": "fake", "results": {
                  r: {"config": x["config"], "config_id": x["config_id"]}
                  for r, x in found["fake"]["records"].items()}}
          and list(c["backbones"]["b5"]["results"]) == ["text_off"])
    check("the table holds the scores", t["scores"]["plain"]["text_off"][
        "areas_balanced"] == areas["plain"].tolist()
          and t["scores"]["fake"]["text_on"]["trial"] == 7)


# ============================================================== 4 finished
def test_finished(w, tmp):
    print("4 finished searches")
    found = W.all_finished(w.spec, w.run)
    check("all five, in the extraction spec's order", list(found)
          == BACKBONES and [list(f["records"]) for f in found.values()]
          == [["text_off"], list(W.RESULTS), ["text_off"], ["text_off"],
              ["text_off"]])
    f, man = found["fake"], load(os.path.join(w.run["out_text"], "fake",
                                              X.MANIFEST))
    check("a text backbone's best blend and zero-shot: the text step's",
          all(f["records"][r]["config_id"] == man["results"][r]["config_id"]
              and f["records"][r]["config"]["kind"] == kind
              for r, kind in (("text_on", "blend"),
                              ("names_only", "zeroshot")))
          and f["records"]["text_off"]["config"] == WINNERS["fake"])
    check("the manifests' sha256 and the commits", f["sha256"] == {
        "search_manifest_sha256": D.sha256_file(os.path.join(
            w.run["out"], "fake", S.MANIFEST)),
        "text_step_manifest_sha256": D.sha256_file(os.path.join(
            w.run["out_text"], "fake", X.MANIFEST))}
          and f["commits"] == {"search": w.first, "text step": w.first}
          and "text step" not in found["plain"]["commits"])
    check("no file left open", not held(w.tmp), str(held(w.tmp)))

    def broken(fn):
        d = tempfile.mkdtemp(dir=tmp)
        run = dict(w.run, out=os.path.join(d, "s"),
                   out_text=os.path.join(d, "t"))
        shutil.copytree(w.run["out"], run["out"])
        shutil.copytree(w.run["out_text"], run["out_text"])
        fn(run["out"], run["out_text"])
        return lambda: W.all_finished(w.spec, run)

    def edit(which, *at, **change):
        def fn(*folders):
            p = os.path.join(folders[which], *at)
            doc = load(p)
            for k, v in change.items():
                doc[k] = v(doc[k])
            dump(p, doc)
        return fn

    def gone(which, *at):
        return lambda *f: os.remove(os.path.join(f[which], *at))

    def failed(which, b, name, instead):
        def fn(*f):
            os.rename(os.path.join(f[which], b, name),
                      os.path.join(f[which], b, instead))
        return fn

    def two(*f):
        gone(0, "b4", S.MANIFEST)(*f)
        gone(1, "fake", X.MANIFEST)(*f)
    tman = ("fake", X.MANIFEST)
    on = man["results"]["text_on"]
    trial = ("fake", "trials", f"{on['trial']:05d}_{on['config_id']}.json")
    check("control: an unchanged copy is read",
          list(broken(lambda *f: None)()) == BACKBONES)
    for name, fn, text in (
            ("a search not finished", gone(0, "b4", S.MANIFEST),
             "b4: its search is not finished"),
            ("a search that failed its checks",
             failed(0, "b4", S.MANIFEST, S.FAILED),
             "b4: its search failed its checks"),
            ("a text step not finished", gone(1, *tman),
             "fake: its text step is not finished"),
            ("a text step that failed", failed(1, "fake", X.MANIFEST,
                                               X.FAILED),
             "fake: its text step failed its checks"),
            ("a search made with another spec", edit(
                0, "b5", S.MANIFEST, provenance=lambda p: {
                    **p, "spec_sha256": "0"}), "b5: "),
            ("a winner's record changed", edit(
                0, "plain", "winner", "winner.json", step=lambda s: "x"),
             "plain: "),
            ("a manifest without its per-crop item", edit(
                0, "b3", S.MANIFEST, sensitivity=lambda s: {}),
             "b3: KeyError"),
            ("the search's manifest changed after the text step", edit(
                0, "fake", S.MANIFEST, sensitivity=lambda s: {
                    **s, "x": 1}), "another search"),
            ("a text step made with another spec", edit(
                1, *tman, provenance=lambda p: {**p, "spec_sha256": "0"}),
             "another spec"),
            ("a text step into another winner", edit(
                1, *tman, results=lambda r: {**r, "text_off": {
                    **r["text_off"], "config_id": "ab"}}), "another search"),
            ("a text step whose check failed", edit(
                1, *tman, checks=lambda c: {**c, "X4": {
                    "passed": False, "problems": ["x"]}}), "did not all"),
            ("a text step without checks", edit(1, *tman,
                                                checks=lambda c: {}),
             "did not all"),
            ("another backbone's text step", edit(
                1, *tman, backbone=lambda b: "plain"), "another's"),
            ("a text step on another job", edit(
                1, *tman, job=lambda b: "main-test"), "another's"),
            ("a text result changed", edit(
                1, "fake", "names_only", "result.json", trial=lambda t: 0),
             "names_only/result.json differs"),
            ("a text trial changed: its mean", edit(1, *trial, scores=lambda
                                                    s: {**s,
                                                        "mean_balanced": 1}),
             "text_on: its trial"),
            ("... its configuration", edit(1, *trial, config=lambda c: {
                **c, "weight": 0.9}), "text_on: its trial"),
            ("... its id", edit(1, *trial, config_id=lambda c: "ab"),
             "text_on: its trial"),
            ("... its configuration, in the manifest too", lambda *f: (
                edit(1, *trial, config=lambda c: {**c, "weight": 0.9})(*f),
                edit(1, *tman, results=lambda r: {**r, "text_on": {
                    **r["text_on"], "config": {
                        **r["text_on"]["config"], "weight": 0.9}}})(*f)),
             "text_on: its trial"),
            ("the configuration in the text step's manifest", edit(
                1, *tman, results=lambda r: {**r, "text_on": {
                    **r["text_on"], "config": {}}}), "text_on: its trial")):
        check(f"refused: {name}", raises(broken(fn), S.SearchError, text))
    check("refused: two not ready, both named", raises(
        broken(two), S.SearchError, "b4: its search is not finished")
          and raises(broken(two), S.SearchError,
                     "fake: its text step is not finished"))


# ================================================================== 5 jobs
def second_reading(run, job):
    """The draws file read plainly: {draw: {species: ([(rank, key)], [(key,
    deployment)])}}."""
    out = defaultdict(lambda: defaultdict(lambda: ([], [])))
    with gzip.open(os.path.join(run["draws"], job, "draws.csv.gz"), "rt",
                   encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            refs, qs = out[int(r["draw"])][r["species_id"]]
            if r["role"] == "ref":
                refs.append((int(r["rank"]), r["key"]))
            else:
                qs.append((r["key"], r["deployment"]))
    return out


def same_job(a, b):
    return (a.species, a.C, a.ks, a.n_draws) == (
        b.species, b.C, b.ks, b.n_draws) and all(
        all(np.array_equal(x[f], y[f]) for f in ("q_rows", "q_true",
                                                 "q_dep"))
        and all(np.array_equal(x["refs"][k][i], y["refs"][k][i])
                for k in a.ks for i in (0, 1))
        for x, y in zip(a.draws, b.draws))


def test_jobs(w, tmp):
    print("5 jobs")
    jobs = W.test_jobs(w.spec, w.run)
    check("no file left open", not held(w.tmp), str(held(w.tmp)))
    main = S.Job(w.ss, w.run, "main-test")
    check("seven tests in the spec's order; main as the search reads it",
          list(jobs) == ["main", "k1", "k5", "k20", "k50", "k100",
                         "k100_curve"] and same_job(jobs["main"], main)
          and jobs["main"].name == "main-test")
    small = W.SmallJob("main-test", W.read_draws(w.run, "main-test"),
                       main.species, main.ks, 10, main.pool_keys,
                       main.pool_surveys)
    check("SmallJob over main-test is the search's own Job, every array",
          same_job(small, main))
    ids = [str(99_990 + i) for i in range(75)]
    stop = {s: STOPS[i - 69] if i >= 69 else 100 if i % 10 == 0 else 50
            for i, s in enumerate(ids)}
    check("species at each k by hand: 75, 73, 71, 69, 7; the curve's 7 at "
          "every k", [(jobs[f"k{k}"].species, jobs[f"k{k}"].ks)
                      for k in PER_K]
          == [([s for s in ids if stop[s] >= k], [k]) for k in PER_K]
          and [jobs[f"k{k}"].C for k in PER_K] == list(PER_K.values())
          and jobs["k100_curve"].species == ids[:69:10]
          and jobs["k100_curve"].ks == [1, 5, 20, 50, 100])
    plain = second_reading(w.run, "additional-test")
    bad = []
    for t, j in jobs.items():
        if t == "main":
            continue
        for d, dr in enumerate(j.draws):
            q = sorted((j.pool_keys.index(k), c, dep)
                       for c, s in enumerate(j.species)
                       for k, dep in plain[d][s][1]) if d < 2 else None
            if q and q != list(zip(dr["q_rows"].tolist(),
                                   dr["q_true"].tolist(),
                                   dr["q_dep"].tolist())):
                bad.append((t, d, "queries"))
            for k in j.ks:
                rows, y = dr["refs"][k]
                want = [(key, c) for c, s in enumerate(j.species)
                        for _, key in sorted(plain[d][s][0])[:k]]
                if [(j.pool_keys[r], c) for r, c in zip(rows, y)] != want:
                    bad.append((t, d, k))
    check("queries and the first k references of every species, against a "
          "second reading of the draws", not bad, str(bad[:3]))
    check("all on one pool, main's: every OzFish crop of the test partition",
          all(j.pool_keys is jobs["main"].pool_keys for j in jobs.values())
          and len(jobs["main"].pool_keys) == sum(
              sum((60, 50, 20, 12) if i % 10 == 0 else
                  (30 + i % 7, 22 + i % 5, 15, 12)) for i in range(69))
          + sum(map(sum, SMALL)))
    check("the search's own Job would refuse additional-test", raises(
        lambda: S.Job(w.ss, w.run, "additional-test"), S.SearchError,
        "not ranked 1..50"))
    off = copy.deepcopy(w.spec.raw)
    with patched(w.spec, "n_species", {**w.spec.n_species,
                                       "per_k": {**PER_K, 20: 70}}):
        check("refused: another number of species than the spec's", raises(
            lambda: W.test_jobs(w.spec, w.run), S.SearchError,
            "k20: 71 species in the draws, the spec's are 70"))
    with patched(w.spec, "n_species", {**w.spec.n_species, "main": 70}):
        check("... in the main test", raises(
            lambda: W.test_jobs(w.spec, w.run), S.SearchError, "main: 69"))
    with patched(w.spec, "n_species", {**w.spec.n_species,
                                       "k100_curve": 8}):
        check("... in the curve", raises(
            lambda: W.test_jobs(w.spec, w.run), S.SearchError,
            "k100_curve: 7"))
    check("(the spec itself untouched)", off == w.spec.raw)
    with patched(w.ss, "jobs", {**w.ss.jobs, "additional-test": {
            **w.ss.jobs["additional-test"], "partition": "validation"}}):
        check("refused: a test job on another partition", raises(
            lambda: W.test_jobs(w.spec, w.run), S.SearchError, "jobs are on"))
    for job in ("main-test", "additional-test"):
        for name in ("draws.csv.gz", "species.csv"):
            d = tempfile.mkdtemp(dir=tmp)
            shutil.copytree(w.run["draws"], os.path.join(d, "v3"))
            p = os.path.join(d, "v3", job, name)
            write(p, read(p) + b"\n")
            check(f"refused: {job}/{name} changed since the draws were made",
                  raises(lambda: W.test_jobs(w.spec, dict(
                      w.run, draws=os.path.join(d, "v3"))), S.SearchError,
                      f"{job}/{name} differs"))

    def tiny(fn=None, species=("11", "2"), ks=(1, 2), pool="abcdefgh"):
        """Two species, one draw: references a, b / c, d, queries e / f."""
        refs = {0: {"2": [(1, "a"), (2, "b")], "11": [(2, "d"), (1, "c")]}}
        qs = {0: [("f", "11", "y"), ("e", "2", "x"), ("g", "7", "z")]}
        if fn:
            fn(refs, qs)
        return W.SmallJob("t", ({}, refs, qs), species, ks, 1, list(pool),
                          ["s"] * len(pool))
    j = tiny()
    check("by hand: classes in AphiaID order (2, 11), references by rank, a "
          "query of no listed species left out",
          j.species == ["2", "11"] and j.draws[0]["q_rows"].tolist() == [4, 5]
          and j.draws[0]["q_true"].tolist() == [0, 1]
          and j.draws[0]["q_dep"].tolist() == ["x", "y"]
          and j.draws[0]["refs"][1][0].tolist() == [0, 2]
          and j.draws[0]["refs"][2][0].tolist() == [0, 1, 2, 3]
          and j.draws[0]["refs"][2][1].tolist() == [0, 0, 1, 1])
    check("a reference past the largest k is not used, so it may lie outside "
          "the pool", tiny(lambda r, q: r[0]["2"].append((3, "zz"))).C == 2)
    for name, fn, text in (
            ("a rank missing", lambda r, q: r[0]["2"].pop(0), "not ranked"),
            ("a rank twice", lambda r, q: r[0]["2"].__setitem__(
                1, (1, "b")), "not ranked"),
            ("a species without queries", lambda r, q: q[0].pop(0),
             "without queries"),
            ("a crop on both sides", lambda r, q: q[0].append(
                ("c", "2", "x")), "both sides"),
            ("a query outside the pool", lambda r, q: q[0].append(
                ("zz", "2", "x")), "zz is not in the pool"),
            ("a reference outside the pool", lambda r, q: r[0][
                "2"].__setitem__(0, (1, "zz")), "zz is not in the pool"),
            ("a draw too many", lambda r, q: q.__setitem__(1, q[0]),
             "draws are not")):
        check(f"refused: {name}", raises(lambda: tiny(fn), S.SearchError,
                                         text))
    d = tempfile.mkdtemp(dir=tmp)
    os.makedirs(os.path.join(d, "j"))
    for what, sp, role in (("species", "9", "ref"), ("role", "2", "both")):
        SW._plain(os.path.join(d, "j", "species.csv"), D.SPECIES_COLUMNS + [
            "attempt_0"], [["2", "n", "g", 0, 5, 0, 1, 1, 0]])
        SW._gz(os.path.join(d, "j", "draws.csv.gz"), D.DRAW_COLUMNS,
               [[0, sp, role, 1, "k", "p", "x"]])
        check(f"refused: a draws file with an unknown {what}", raises(
            lambda: W.read_draws({"draws": d}, "j"), S.SearchError, what))
    return jobs


# =============================================================== 6 numbers
def test_numbers(w, jobs):
    print("6 numbers")
    # four species: A and B in genus g1, C in g2, D in g3 (g2, g3 one
    # family). Draw 0, probabilities by hand (rows: the true species, its
    # deployment, p of A, B, C, D):
    rows = [("A", "x", [.7, .1, .1, .1]),     # right
            ("A", "x", [.3, .25, .4, .05]),   # C; g1 holds .55 of the total
            ("A", "y", [.7, .1, .1, .1]),     # right
            ("B", "z", [.1, .7, .1, .1]),     # right
            ("B", "z", [.6, .2, .15, .05]),   # A, same genus
            ("B", "z", [.6, .2, .15, .05]),
            ("B", "z", [.6, .2, .15, .05]),
            ("C", "x", [.4, .3, .2, .1]),     # A; right in the top 3
            ("D", "w", [.4, .3, .2, .1]),     # A; not in the top 3
            ("D", "w", [.1, .1, .1, .7])]     # right
    route = K.RouteTree([("o1", "f1", "g1", "A"), ("o1", "f1", "g1", "B"),
                         ("o1", "f2", "g2", "C"), ("o1", "f2", "g3", "D")],
                        "root")
    true = np.array(["ABCD".index(r[0]) for r in rows])
    dep = np.array([r[1] for r in rows])
    P = np.array([r[2] for r in rows])
    right = np.eye(4)[true] * 0.96 + 0.01             # draw 1: all right

    class J:
        species, C, ks, n_draws = list("ABCD"), 4, [5], 2
        pool_keys = [f"k{i}" for i in range(10)]
        draws = [{"q_rows": np.arange(10), "q_true": true, "q_dep": dep}] * 2

    class SS:
        route_ranks = ["order", "family", "genus", "species"]

    def each(d, k):
        p = [P, right][d]
        return np.argsort(-p, axis=1, kind="stable"), np.log(p)
    s, rank, byk = W.numbers(each, SS, J, route, False)
    # balanced: A (1/2 + 1) / 2 = .75, B 1/4, C 0, D 1/2, mean .375;
    # per crop: A 2/3, the rest the same, mean 17/48; top 3: 1, 1, 1, 1/2
    check("species recall by hand, balanced by deployment and per crop",
          np.allclose(s["species_balanced"][0][0], [.75, .25, 0, .5])
          and np.allclose(s["species_crop"][0][0], [2 / 3, .25, 0, .5])
          and s["species_balanced"][1][0] == [1, 1, 1, 1])
    check("their means; top 3", np.isclose(s["macro_balanced"][0][0], .375)
          and np.isclose(s["macro_crop"][0][0], 17 / 48)
          and np.isclose(s["top3_balanced"][0][0], .875)
          and s["macro_balanced"][1] == [1])
    # genus, summed: A's second crop right (g1 .55), B all right, C and D's
    # first wrong: 1, 1, 0, 1/2; through the species: A 3/4, B 1, C 0, D 1/2
    check("genus recall by hand: summed, and through the species",
          np.allclose(rank["genus"]["summed"]["species_balanced"][0][0],
                      [1, 1, 0, .5])
          and np.allclose(rank["genus"]["ancestors"]["species_balanced"][0][
              0], [.75, 1, 0, .5])
          and np.isclose(rank["genus"]["ancestors"]["macro_crop"][0][0],
                         (2 / 3 + 1 + 0 + .5) / 4))
    check("family (C and D together) and order (one for all)",
          np.allclose(rank["family"]["summed"]["species_balanced"][0][0],
                      [1, 1, 0, .5])
          and rank["order"]["summed"]["macro_balanced"] == [[1], [1]])
    check("over the draws: means, and SDs with n - 1",
          np.isclose(byk["recall"]["mean"][0], (.375 + 1) / 2)
          and np.isclose(byk["recall"]["sd"][0], .625 / math.sqrt(2))
          and np.isclose(byk["genus"]["mean"][0], (.625 + 1) / 2)
          and np.isclose(byk["recall_per_crop"]["mean"][0],
                         (17 / 48 + 1) / 2)
          and np.isclose(byk["top3"]["mean"][0], (.875 + 1) / 2)
          and set(byk) == {"recall", "recall_per_crop", "top3", "genus",
                           "family", "order"})
    check("no area unless asked for", not any(
        "area" in k or k.startswith(("mean", "sd")) for k in s))
    # the recount of the same example
    taxa = W.species_taxa(SS, J, route)
    check("each species' taxa from the route's paths", taxa["C"] == {
        "order": "o1", "family": "f2", "genus": "g2"})
    # on the world
    job, rt = jobs["main"], S.job_route(w.ss, w.run, jobs["main"])
    cfg = WINNERS["plain"]
    e = X.once(S.rankings(dict(cfg, backbone="fake"), w.ss, job, w.vec(
        dict(cfg, backbone="fake"), job), rt))
    s, rank, byk = W.numbers(e, w.ss, job, rt, True)
    check("the main test's numbers are the search's scorer's, every one, "
          "exactly", s == W.search_numbers(e, job) and "areas_crop" in s)
    theirs = S.rank_recall(e, w.ss, job, rt)
    check("... and its genus, family and order recall the search's",
          all(rank[r][g][k] == theirs[r][g][k].tolist() for r in theirs
              for g in theirs[r] for k in rank[r][g]) and len(theirs) == 3)
    out = {}
    queries = {j: W.read_draws(w.run, j)[2] for j in ("main-test",
                                                      "additional-test")}
    for t in ("main", "k5", "k100_curve"):
        job, rt = jobs[t], S.job_route(w.ss, w.run, jobs[t])
        e = X.once(S.rankings(dict(cfg, backbone="fake"), w.ss, job, w.vec(
            dict(cfg, backbone="fake"), job), rt))
        s, rank, byk = W.numbers(e, w.ss, job, rt, t == "main")
        cols, rows = S.prediction_rows(e, w.ss, job, rt)
        rec = {"result": "text_off", "test": t, "species": job.species,
               "ks": job.ks, "scores": s, "rank_recall": rank, "by_k": byk,
               "queries_per_draw": [len(d["q_rows"]) for d in job.draws]}
        taxa = W.species_taxa(w.ss, job, rt)
        check(f"{t}: the recount agrees",
              W.recount_problems(rec, S.predictions_bytes(cols, rows),
                                 queries[job.name], taxa, 1e-12) == [])
        out[t] = (rec, cols, rows, queries[job.name], taxa)
    check("an area in the main test's numbers alone, however many ks: the "
          "curve has five", [t for t in out if any(
              "area" in k or k.startswith(("mean", "sd"))
              for k in out[t][0]["scores"])] == ["main"]
          and len(jobs["k100_curve"].ks) == 5)
    return out


def test_recount(made):
    print("6a the recount")

    def arrays(x, at=()):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from arrays(v, (*at, k))
        elif isinstance(x, list) and not isinstance(x[0], list):
            yield at, x
        elif isinstance(x, list):
            yield from arrays(x[-1], (*at, len(x) - 1))
        elif isinstance(x, float):
            yield at, None
    for t in ("main", "k5"):
        rec, cols, rows, queries, taxa = made[t]
        data = S.predictions_bytes(cols, rows)
        missed, n = [], 0
        for part in ("scores", "rank_recall", "by_k"):
            for at, _ in list(arrays(rec[part])):
                bad = copy.deepcopy(rec)
                d = bad[part]
                for k in at[:-1]:
                    d = d[k]
                if isinstance(d[at[-1]], list):
                    d[at[-1]][-1] += 1e-9
                else:
                    d[at[-1]] += 1e-9
                n += 1
                if not W.recount_problems(bad, data, queries, taxa, 1e-12):
                    missed.append((part, *at))
        # by hand: 5 arrays of species recall, its means and the top 3; 3
        # ranks x 2 readings x 4; 6 measures x mean and SD; and for main 2
        # areas with a mean and an SD each
        check(f"{t}: each of its {n} arrays and numbers nudged by 1e-9 is "
              "caught", not missed and n == 41 + (6 if t == "main" else 0),
              str(missed or n))
    rec, cols, rows, queries, taxa = made["k5"]
    i, j = cols.index("key"), cols.index("species")

    def after(fn):
        r = [list(x) for x in rows]
        fn(r)
        return W.recount_problems(rec, S.predictions_bytes(cols, r),
                                  queries, taxa, 1e-12)
    other = next(x[j] for x in rows if x[j] != rows[0][j])
    for name, fn in (("a crop left out", lambda r: r.pop()),
                     ("a crop twice", lambda r: r.append(r[0])),
                     ("another crop's key", lambda r: r[0].__setitem__(
                         i, "x")),
                     ("another species", lambda r: r[0].__setitem__(
                         j, other)),
                     ("another deployment", lambda r: r[0].__setitem__(
                         cols.index("deployment"), "V0"))):
        check(f"caught: {name}", any("not the draws'" in p
                                     for p in after(fn)))
    check("caught: a draw missing", any("missing" in p for p in after(
        lambda r: r.__setitem__(slice(None), [x for x in r if x[0] != 9]))))
    check("a difference of rounding is let pass, a larger one is not", [
        bool(W.recount_problems({**rec, "by_k": {**rec["by_k"], "top3": {
            "mean": [rec["by_k"]["top3"]["mean"][0] + x],
            "sd": rec["by_k"]["top3"]["sd"]}}},
            S.predictions_bytes(cols, rows), queries, taxa, 1e-12))
        for x in (5e-13, 5e-12)] == [False, True])


# ============================================================== 7 rankings
def test_rankings(w, jobs):
    print("7 rankings")
    forms = w.ss.rules["zeroshot"]["forms"]
    asked = X.zeroshot_configs(w.ss, "fake")

    def same(a, b, job):
        return all(np.array_equal(x, y) for d in (0, 9) for k in job.ks
                   for x, y in zip(a(d, k), b(d, k)))
    for i, (t, cfg) in enumerate((
            ("k20", WINNERS["fake"]),
            ("k100_curve", SW.cfg_of(rule={"name": "lda"})),
            ("k1", SW.cfg_of(rule={"name": "lda"})),
            ("k100", SW.cfg_of(rule={"name": "labelprop", "K": 10})))):
        job = jobs[t]
        # each form in turn, the names' never the blend's; the names on the
        # form's last image option, never the winner's
        form, names = forms[i % 3], [c for c in asked if c["form"]
                                     == forms[(i + 1) % 3]][-1]
        on = {"backbone": "fake", "kind": "blend", "winner": "x",
              "weight": 0.25, "form": form}
        rt = S.job_route(w.ss, w.run, job)
        text = X.Text(w.ss, w.run, "fake", job.species)
        kept = W.Kept(w.vec)
        got = W.rankings(w.ss, {"text_off": cfg, "text_on": on,
                                "names_only": names}, job, kept, text, rt,
                         "cpu")
        off = S.rankings(cfg, w.ss, job, w.vec(cfg, job), rt)
        blend = X.Blender(cfg, w.ss, job, w.vec, text, rt, "cpu").rankings(
            0.25, form)
        zero = X.zeroshot_rankings(X.image_side(w.vec, names, job, text),
                                   text.vectors[names["form"]], text.scale,
                                   job)
        check(f"{t}, {cfg['rule']['name']} {cfg['route']}: the winner as the "
              "search ranks it, the blend and names as the text step does",
              list(got) == list(W.RESULTS) and same(got["text_off"], off, job)
              and same(got["text_on"], blend, job)
              and same(got["names_only"], zero, job)
              and not same(got["text_on"], off, job))
        check("... with other names, or another image option, the names "
              "only result differs", all(not same(
                  got["names_only"], X.zeroshot_rankings(
                      X.image_side(w.vec, c, job, text),
                      text.vectors[c["form"]], text.scale, job), job)
                  for c in (dict(names, form=form), dict(
                      names, geometry=cfg["geometry"], tta=cfg["tta"],
                      enhancement=cfg["enhancement"]))))
        alone = W.rankings(w.ss, {"text_off": cfg}, job, kept, None, rt,
                           "cpu")
        check("... and alone where there is no text side",
              list(alone) == ["text_off"] and same(alone["text_off"], off,
                                                   job))
    calls = []

    class Counting:
        views = None

        def __call__(self, cfg, job):
            calls.append(cfg)
            return len(calls)
    kept, a = W.Kept(Counting()), WINNERS["fake"]
    other = copy.copy(jobs["k1"])
    other.pool_keys = list(other.pool_keys)
    got = [kept(c, j) for c, j in (
        (a, jobs["k1"]), (a, jobs["main"]),
        (dict(a, rule={"name": "lda"}, route="direct"), jobs["k5"]),
        (dict(a, centring="none"), jobs["k5"]), (a, jobs["k5"]),
        (a, other))]
    check("vectors made once for every test on a pool, whatever the rule; "
          "again for other processing or another pool",
          got == [1, 1, 1, 2, 1, 3], str(got))


# =============================================================== 8 the run
def script(name):
    s = importlib.util.spec_from_file_location(f"winners_{name}", os.path.join(
        ROOT, *PREFIX, f"{name}.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def bare(x):
    """A JSON document without timings and start and end times."""
    if isinstance(x, dict):
        return {k: bare(v) for k, v in x.items()
                if k not in ("timings", "start", "end")}
    return [bare(v) for v in x] if isinstance(x, list) else x


def tree_of(folder):
    out = {}
    for d, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, folder).replace(os.sep, "/")
            out[rel] = bare(load(p)) if f.endswith(".json") else read(p)
    return out


def test_run(w, tmp):
    print("8 the run, through run.py")
    R = script("run")
    R.git_state = lambda root: git_state(w.root)
    out = os.path.join(tmp, "winners")
    rp = os.path.join(tmp, "run_winners.yaml")
    SW._dump({"spec": w.spec.path, "search_run": os.path.join(
        w.tmp, "world", "run.yaml"), "out": out, "device": "cpu"}, rp)
    inputs = {k: tree_of(w.run[k]) for k in ("out", "out_text")}
    heard = []

    def go(*args, run=rp):
        buf = io.StringIO()
        try:
            with redirect_stdout(buf):
                R.main(["--run", run, *args])
        finally:
            heard.append(buf.getvalue())
        return buf.getvalue()
    none = lambda b: not os.path.exists(os.path.join(out, b))  # noqa: E731
    check("before the choice: scoring refused, nothing written", raises(
        lambda: go("--backbone", "plain"), SystemExit,
        "chosen.json is not in the repository at HEAD") and none("plain"))
    found = W.all_finished(w.spec, w.run)
    chosen, table = W.choose(w.spec, found)
    path, good = w.spec.path, read(w.spec.path)
    write(path, good + b"# a later thought\n")
    commit(w.root, "the rule changed after the searches")
    check("--choose refused when the rule changed after the searches",
          raises(lambda: go("--choose"), SystemExit, "has changed since")
          and not os.path.exists(W.chosen_path(w.spec)))
    cpath = W.chosen_path(w.spec)
    write(cpath, json.dumps(chosen).encode())
    commit(w.root, "the right choice, committed by hand under that rule")
    check("... and so is scoring, though the choice is the right one", raises(
        lambda: go("--backbone", "plain"), SystemExit, "has changed since")
          and none("plain"))
    write(path, good)
    os.remove(cpath)
    commit(w.root, "put back")
    said = go("--choose")
    check("--choose writes chosen.json beside the spec and choice.json in "
          "the results", load(cpath) == chosen
          and {k: v for k, v in load(os.path.join(out, W.TABLE)).items()
               if k != "provenance"} == json.loads(json.dumps(table)))
    best = sorted(BACKBONES, key=lambda b: -found[b]["records"]["text_off"][
        "scores"]["mean_balanced"])
    check("... and says each one's own score", all(
        f"{b:18s} {x['mean_balanced']:.4f} ({x['sd_balanced']:.4f})" in said
        for b in BACKBONES
        for x in [found[b]["records"]["text_off"]["scores"]]))
    check("the three best of the five, worked out here",
          chosen["chosen"] == best[:3] and table["order"] == best
          and said.count("  chosen") == 3, str(best))
    check("uncommitted, the choice stops everything", raises(
        lambda: go("--backbone", "plain"), SystemExit,
        "uncommitted changes") and none("plain"))
    raw = read(cpath)
    doc = load(cpath)
    doc["chosen"] = doc["chosen"][::-1]
    for name, data, text in (
            ("edited by hand", json.dumps(doc).encode(), "not the choice"),
            ("not JSON", b"{", "not JSON")):
        write(cpath, data)
        commit(w.root, name)
        check(f"a committed choice {name}: scoring refused, nothing written",
              raises(lambda: go("--backbone", "plain"), SystemExit, text)
              and none("plain"))
    check("... and --choose will not write over it", raises(
        lambda: go("--choose"), SystemExit, "holds another choice")
          and read(cpath) == b"{")
    write(cpath, json.dumps(doc).encode())
    commit(w.root, "another choice")
    check("... nor over another choice", raises(
        lambda: go("--choose"), SystemExit, "another choice")
          and load(cpath) == doc)
    write(cpath, raw.replace(b"\n", b"\r\n"))
    commit(w.root, "the choice, with Windows line endings")
    check("an unknown backbone: refused", raises(
        lambda: go("--backbone", "b9"), SystemExit, "not one of"))
    # validation differs: the test set stays unread
    real_scores, seen = S._scores, []

    def nudged(*a, **k):
        s, p = real_scores(*a, **k)
        return s[:, ::-1], p

    def spy(*a, **k):
        seen.append(a)
        return real_jobs(*a, **k)
    real_jobs = W.test_jobs
    with patched(S, "_scores", nudged), patched(W, "test_jobs", spy):
        check("validation gives other numbers: refused, the test set unread, "
              "nothing written", raises(
                  lambda: go("--backbone", "plain"), SystemExit,
                  "the test set stays unread") and none("plain")
              and seen == [])
    failing = os.path.join(tmp, "run_failing.yaml")
    SW._dump({**SW._load(rp), "out": os.path.join(tmp, "failing")}, failing)
    with patched(W, "recount_problems", lambda *a, **k: ["planted"]):
        ended = raises(lambda: go("--backbone", "plain", run=failing),
                       SystemExit, "CHECKS FAILED")
    check("a check fails: the command fails, says no score, and names the "
          "failed manifest's file", ended and "area:" not in heard[-1]
          and "complete" not in heard[-1] and os.path.exists(os.path.join(
              tmp, "failing", "plain", W.FAILED)))
    # a whole run, its messages, then killed and resumed copies of it
    order = []
    with patched(W.Backbone, "close", lambda self: (
            order.append(heard.append("") or sys.stdout.getvalue()),
            real_close(self))[1]):
        said = go("--backbone", "fake")
    a = os.path.join(out, "fake")
    man = load(os.path.join(a, W.MANIFEST))
    check("fake: W1-W6 pass, its manifest written", list(man["checks"])
          == list(W.CHECKS) and all(c["passed"] for c in
                                    man["checks"].values())
          and "complete" in said and said.count(": pass") == 6)
    check("nothing that looks like a score is said before the checks", len(
        order) == 1 and "scored" in order[0]
          and not re.search(r"\d\.\d", order[0]), order[0][:200])
    lines = []
    for r in W.RESULTS:
        v = found["fake"]["records"][r]["scores"]
        by_k = lambda x: t[x]["scores"]["macro_balanced"]  # noqa: E731
        t = {x: load(os.path.join(a, "scores", f"{r}_{x}.json"))
             for x in w.spec.tests}
        m = t["main"]["scores"]
        lines += [f"  {r:10} area: validation {v['mean_balanced']:.4f} (SD "
                  f"{v['sd_balanced']:.4f}), test {m['mean_balanced']:.4f} "
                  f"(SD {m['sd_balanced']:.4f})",
                  f"  {'':10} per k: " + ", ".join(
                      f"k={k} {np.mean(by_k(f'k{k}')):.3f} ({n})"
                      for k, n in PER_K.items()),
                  f"  {'':10} k = 100 set: " + ", ".join(
                      f"k={k} {x:.3f} (7)" for k, x in zip(
                          PER_K, np.mean(by_k(W.CURVE), 0)))]
    check("... and the scores after them: validation beside test, each the "
          "record's own", set(lines) <= set(said.splitlines())
          and len(set(lines)) == 9, "\n".join(lines))
    want = {W.MANIFEST, W.VALIDATION} | {
        f"{kind}/{r}_{t}.{ext}" for r in W.RESULTS for t in w.spec.tests
        for kind, ext in (("scores", "json"), ("predictions", "csv.gz"))}
    whole = tree_of(a)
    check("21 scorings: the layout's files and no other",
          set(whole) == want and len(want) == 44)
    check("an area in the main test's records alone", {
        r["test"] for r in (json.loads(read(os.path.join(a, k)))
                            for k in whole if k.startswith("scores/"))
        if any("area" in k or k.startswith(("mean", "sd"))
               for k in r["scores"])} == {"main"})
    check("a closed backbone: refused", raises(
        lambda: go("--backbone", "fake"), SystemExit, "complete")
          and tree_of(a) == whole)
    val = whole[W.VALIDATION]
    check("validation.json holds the stored numbers, all three results",
          {r: x["scores"] for r, x in val["results"].items()}
          == {r: x["scores"] for r, x in found["fake"]["records"].items()})
    jobs = W.test_jobs(w.spec, w.run)
    rec = whole["scores/text_on_main.json"]
    bl = found["fake"]["records"]["text_on"]["config"]
    text = X.Text(w.ss, w.run, "fake", jobs["main"].species)
    direct = X.score_blends(X.Blender(
        WINNERS["fake"], w.ss, jobs["main"], w.vec, text,
        S.job_route(w.ss, w.run, jobs["main"]), "cpu"),
        [(bl["weight"], bl["form"])])[0]
    own, _ = S.score_trial(WINNERS["fake"], w.ss, jobs["main"], w.vec(
        WINNERS["fake"], jobs["main"]), route=S.job_route(
            w.ss, w.run, jobs["main"]))
    check("the main test: the blend as the text step scores it, the winner "
          "as the search does", rec["scores"] == S._lists(direct)
          and whole["scores/text_off_main.json"]["scores"] == S._lists(own)
          and rec["config"] == bl and rec["config_id"] == S.config_id(bl))
    check("each record names its species, queries, job and inputs",
          all((r["species"], r["ks"], r["job"], r["queries_per_draw"])
              == (jobs[r["test"]].species, jobs[r["test"]].ks,
                  jobs[r["test"]].name,
                  [len(d["q_rows"]) for d in jobs[r["test"]].draws])
              for k, r in whole.items() if k.startswith("scores/")))
    prov = rec["provenance"]["inputs_sha256"]
    check("... the choice's, the manifests' and the search's pins among them",
          set(prov) == {*S.PINS, "text_manifest_sha256",
                        "search_manifest_sha256",
                        "text_step_manifest_sha256",
                        "chosen_sha256_normalised"}
          and prov["chosen_sha256_normalised"] == D.hashlib.sha256(
              raw.rstrip(b"\n")).hexdigest().upper()
          and rec["provenance"]["commit"] == git(w.root, "rev-parse",
                                                 "HEAD"))
    check("names only: the same recall at every k of the curve",
          len(set(whole["scores/names_only_k100_curve.json"]["by_k"][
              "recall"]["mean"])) == 1)
    check("the per-k test at k = 100 is the curve's last point: the same "
          "seven species", np.isclose(*(whole[f"scores/text_off_{t}.json"][
              "by_k"]["recall"]["mean"][-1] for t in ("k100", "k100_curve")),
              rtol=0, atol=1e-12))
    check("the search's and the text step's folders untouched",
          inputs == {k: tree_of(w.run[k]) for k in inputs})
    check("no file left open", not held(tmp), str(held(tmp)))
    # killed: in validation, between tests, between a per-crop file and its
    # record; then finished by the same command
    aside = os.path.join(tmp, "whole")
    os.rename(a, aside)
    part, states = S._write_part, []
    for after in (0, 4, 8, 3):
        left = [after]

        def killing(p, data):
            if left[0] == 0:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p + ".part", "wb") as fh:
                    fh.write(data[:10])
                raise Kill
            left[0] -= 1
            return part(p, data)
        with patched(S, "_write_part", killing):
            check(f"killed at write {after + 1} of a run", raises(
                lambda: go("--backbone", "fake"), Kill))
        sc = os.path.join(a, "scores")
        states.append((os.path.exists(os.path.join(a, W.VALIDATION)),
                       len([f for f in os.listdir(sc) if f.endswith(
                           ".json")]) if os.path.isdir(sc) else 0))
    check("... in validation; between a per-crop file and its record; and "
          "after whole scorings, which are kept", states == [
              (False, 0), (True, 1), (True, 5), (True, 6)], str(states))
    done = {f: read(os.path.join(a, "scores", f)) for f in os.listdir(
        os.path.join(a, "scores")) if f.endswith(".json")}
    go("--backbone", "fake")
    check("finished by the same command: what was scored was not scored "
          "again", "15 scorings made" in heard[-1] and all(
              read(os.path.join(a, "scores", f)) == b
              for f, b in done.items()))
    now = tree_of(a)

    def no_files(t):
        return {k: ({x: y for x, y in v.items() if x != "files"}
                    if k == W.MANIFEST else v) for k, v in t.items()}
    check("... and the folder is the uninterrupted run's, timings apart",
          no_files(now) == no_files(whole))
    # another run's records are not carried on
    b = os.path.join(out, "plain")
    with patched(W.Backbone, "write", lambda *x: (_ for _ in ()).throw(
            Kill())):
        raises(lambda: go("--backbone", "plain"), Kill)
    with open(os.path.join(w.root, "note.txt"), "w") as fh:
        fh.write("x")
    commit(w.root, "a change to the code")
    check("half a run from another commit: refused, to be kept aside",
          raises(lambda: go("--backbone", "plain"), SystemExit,
                 "commit differs from this run's; keep this folder aside"))
    os.rename(b, os.path.join(tmp, "plain_aside"))
    return go, out, jobs, found, chosen


real_close = W.Backbone.close


def test_summary(w, tmp, go, out, found, chosen):
    print("8a the summary")
    check("refused until every backbone is closed, naming them", raises(
        lambda: go("--summary"), SystemExit, "b3: its test scoring is not "
        "finished") and raises(lambda: go("--summary"), SystemExit, "b5"))
    for b in BACKBONES:
        if b != "fake":
            go("--backbone", b)
    said = go("--summary")
    mans = {b: load(os.path.join(out, b, W.MANIFEST)) for b in BACKBONES}
    check("the manifests say which three were chosen",
          [b for b in BACKBONES if mans[b]["chosen"]]
          == [b for b in BACKBONES if b in chosen["chosen"]])
    with open(os.path.join(out, "summary.csv"), encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    doc = load(os.path.join(out, "summary.json"))
    # rows by hand: a result has 2 areas on each side; by k, 3 measures at 4
    # ks on validation; 6 measures at 4 + 5 + 5 ks on test: 2 + 12 + 2 + 84
    # = 100; seven results
    check("summary.csv: 100 rows for each of the seven results",
          len(rows) == 700 and list(rows[0]) == W.COLUMNS)

    def row(**want):
        got = [r for r in rows if all(r[k] == v for k, v in want.items())]
        return got[0] if len(got) == 1 else None
    bad = []
    for b in BACKBONES:
        for r in w.spec.results(b):
            v = found[b]["records"][r]["scores"]
            t = load(os.path.join(out, b, "scores", f"{r}_main.json"))[
                "scores"]
            k5 = load(os.path.join(out, b, "scores", f"{r}_k5.json"))
            for at, mean, sd in (
                    (dict(partition="validation", measure="area"),
                     v["mean_balanced"], v["sd_balanced"]),
                    (dict(partition="test", measure="area"),
                     t["mean_balanced"], t["sd_balanced"]),
                    (dict(partition="test", measure="area_per_crop"),
                     t["mean_crop"], t["sd_crop"]),
                    (dict(partition="validation", measure="recall", k="20"),
                     np.mean(v["macro_balanced"], 0)[2],
                     np.std(v["macro_balanced"], 0, ddof=1)[2]),
                    (dict(partition="test", measure="genus", k="5", test="k5",
                          species="73"), np.mean(k5["rank_recall"]["genus"][
                              "summed"]["macro_balanced"]),
                     np.std(k5["rank_recall"]["genus"]["summed"][
                         "macro_balanced"], ddof=1))):
                got = row(backbone=b, result=r, **{"test": "main", **at})
                if got is None or not np.allclose(
                        [float(got["mean"]), float(got["sd"])], [mean, sd],
                        atol=1e-15) or got["chosen"] != str(int(
                            b in chosen["chosen"])):
                    bad.append((b, r, at))
    check("... each the record's own number, validation beside test",
          not bad, str(bad[:2]))
    by = {b: load(os.path.join(out, b, "scores", "text_off_main.json"))[
        "scores"]["mean_balanced"] for b in BACKBONES}
    check("summary.json: the winners' order on validation and on test",
          doc["order_on_test"] == sorted(BACKBONES, key=lambda b: -by[b])
          and doc["order_on_validation"] == sorted(
              BACKBONES, key=lambda b: -found[b]["records"]["text_off"][
                  "scores"]["mean_balanced"])
          and doc["chosen"] == [b for b in BACKBONES
                                if b in chosen["chosen"]]
          and "order on test: " + ", ".join(doc["order_on_test"]) in said
          and said.count("  chosen") == 3)
    check("... and says them, validation beside test", all(
        f"{b:18} {r:10} {v[0]:.4f} ({v[1]:.4f})    {t[0]:.4f} ({t[1]:.4f})"
        in said and v == [found[b]["records"][r]["scores"][k] for k in both]
        and t == [load(os.path.join(out, b, "scores", f"{r}_main.json"))[
            "scores"][k] for k in both]
        for both in [("mean_balanced", "sd_balanced")] for b in BACKBONES
        for r in w.spec.results(b)
        for x in [doc["areas"][b][r]]
        for v, t in [(x["validation"], x["test"])]))
    top = doc["order_on_validation"][0]
    p = os.path.join(out, top, W.MANIFEST)
    data, m = read(p), load(p)
    m["results"]["text_off"]["tests"]["main"]["mean_balanced"] = 0
    dump(p, m)
    _, other = W.summary(w.spec, out)
    write(p, data)
    check("the two orders are separate: the best on validation, last on test",
          other["order_on_validation"] == doc["order_on_validation"]
          and other["order_on_test"] == [b for b in doc["order_on_test"]
                                         if b != top] + [top])
    first = read(os.path.join(out, "summary.csv"))
    go("--summary")
    check("made again, the same bytes",
          read(os.path.join(out, "summary.csv")) == first)
    for name, at, text in (
            ("a file changed since its backbone was closed",
             ("b4", "scores", "text_off_k1.json"), "text_off_k1.json"),):
        p = os.path.join(out, *at)
        data = read(p)
        write(p, data + b" ")
        check(f"refused: {name}", raises(lambda: go("--summary"), SystemExit,
                                         text))
        write(p, data)
    p = os.path.join(out, "b4", W.MANIFEST)
    data, m = read(p), load(p)
    for name, change in (
            ("another spec's", lambda d: d["provenance"].update(
                spec_sha256="0")),
            ("another backbone's", lambda d: d.update(backbone="b5"))):
        x = copy.deepcopy(m)
        change(x)
        dump(p, x)
        check(f"refused: {name} manifest", raises(
            lambda: go("--summary"), SystemExit, "another's"))
    write(p, data)


# ================================================================ 9 checks
def test_checks(w, tmp, out, found, chosen):
    print("9 checks W1-W6")
    src = os.path.join(out, "fake")
    man = load(os.path.join(src, W.MANIFEST))
    prov = {k: v for k, v in man["provenance"].items()
            if k not in ("start", "end")}
    jobs = W.test_jobs(w.spec, w.run)

    def reopened(fn=None, **other):
        """The closed folder reopened, changed by fn and closed again ->
        (the checks that failed, the outcome)."""
        f = os.path.join(tempfile.mkdtemp(dir=tmp), "fake")
        shutil.copytree(src, f)
        os.remove(os.path.join(f, W.MANIFEST))
        if fn:
            fn(f)
        b = W.Backbone(w.spec, w.run, "fake", f, found["fake"], chosen,
                       {**prov, **other}, log=quiet)
        b._jobs = jobs
        r = b.close()
        bad = [x for x, c in r["report"]["checks"].items()
               if not c["passed"]]
        return bad, r, f

    def edit(name, change, rehash=False):
        def fn(f):
            p = os.path.join(f, *name.split("/"))
            d = load(p)
            change(d)
            dump(p, d)
        return fn

    def fails(name, fn, want, text, **other):
        bad, r, f = reopened(fn, **other)
        probs = [p for x in want for p in r["report"]["checks"][x][
            "problems"]]
        check(f"{'/'.join(want)} fails on {name}", bad == want
              and not r["passed"] and os.path.exists(os.path.join(
                  f, W.FAILED)) and not os.path.exists(os.path.join(
                      f, W.MANIFEST)) and any(text in p for p in probs)
              and "results" not in r["report"], f"{bad} {probs[:2]}")
        return f
    bad, r, f = reopened()
    check("control: reopened unchanged, every check passes and the manifest "
          "is the first one", r["passed"] and not bad
          and bare(r["report"]) == bare(man), str(bad))
    k5, main = "scores/text_off_k5.json", "scores/names_only_main.json"
    f = fails("a record made with uncommitted changes", edit(
        k5, lambda d: d["provenance"].update(dirty=True)), ["W1"],
        "uncommitted")
    check("... and the backbone is refused from then on", raises(
        lambda: W.Backbone(w.spec, w.run, "fake", f, found["fake"], chosen,
                           prov, log=quiet).run_tests(), S.SearchError,
        "examine winners_manifest.failed.json"))
    for key in ("commit", "versions", "spec_sha256", "search_spec_sha256",
                "inputs_sha256"):
        fails(f"a record with another {key}", edit(
            main, lambda d: d["provenance"].update({key: "0"})), ["W1"], key)
    fails("a validation record from another commit", edit(
        W.VALIDATION, lambda d: d["provenance"].update(commit="0")), ["W1"],
        "validation.json: commit")
    fails("an array of another shape", edit(k5, lambda d: d["scores"][
        "macro_crop"].pop()), ["W1", "W5"], "macro_crop")
    fails("a recall that is not a number", edit(
        k5, lambda d: d["rank_recall"]["genus"]["ancestors"][
            "species_crop"][0][0].__setitem__(0, float("nan"))),
        ["W1", "W5"], "genus ancestors species_crop")
    fails("a record that is not JSON", lambda f: write(os.path.join(
        f, *k5.split("/")), b"{"), list(W.CHECKS), "unreadable")
    fails("a scoring missing", lambda f: [os.remove(os.path.join(
        f, *p.split("/"))) for p in (k5, "predictions/text_off_k5.csv.gz")],
        ["W1", "W2", "W3", "W4", "W5", "W6"], "unreadable")
    fails("a file that does not belong", lambda f: write(os.path.join(
        f, "scores", "text_off_k7.json"), b"{}"), ["W2"], "extra")
    fails("another number of queries", edit(k5, lambda d: d[
        "queries_per_draw"].__setitem__(3, 1)), ["W2"], "text_off_k5")
    fails("another draws job's name", edit(k5, lambda d: d.update(
        job="main-test")), ["W2"], "text_off_k5")

    def swapped(f):
        a, b = (os.path.join(f, "scores", f"text_{x}_k5.json")
                for x in ("on", "off"))
        x, y = read(a), read(b)
        write(a, y), write(b, x)
    fails("two records in each other's files", swapped, ["W2"],
          "another's file")
    with patched(w.spec, "n_species", {**w.spec.n_species, "main": 70}):
        fails("another number of species than the spec's", None, ["W2"],
              "main")

    def other_config(d):
        d["config"]["weight"] = 0.9
        d["config_id"] = S.config_id(d["config"])
    fails("a configuration that chosen.json does not hold", edit(
        "scores/text_on_k50.json", other_config), ["W3"], "text_on_k50")
    cpath = W.chosen_path(w.spec)
    data = read(cpath)
    doc = load(cpath)
    doc["tied_with_third"] = ["x"]
    dump(cpath, doc)
    commit(w.root, "another choice")
    fails("a choice changed since", None, ["W3"], "not the choice")
    write(cpath, data)
    commit(w.root, "put back")
    fails("a validation number that is not the stored one", edit(
        W.VALIDATION, lambda d: d["results"]["text_on"]["scores"][
            "areas_crop"].__setitem__(2, 0.5)), ["W4"],
        "text_on: areas_crop")
    fails("a validation of another configuration", edit(
        W.VALIDATION, lambda d: d["results"]["text_on"].update(
            config_id="ab")), ["W4"], "another configuration")
    fails("a recall changed", edit(k5, lambda d: d["scores"][
        "species_balanced"][2][0].__setitem__(4, 0.123)), ["W5"],
        "species recall, balanced")
    fails("a mean by k changed", edit(main, lambda d: d["by_k"]["family"][
        "mean"].__setitem__(1, 0.5)), ["W5"], "mean family by k")

    def rows(change, rehash):
        def fn(f):
            p = os.path.join(f, "predictions", "text_off_k5.csv.gz")
            lines = gzip.decompress(read(p)).decode().split("\n")
            change(lines)
            new = gzip.compress("\n".join(lines).encode(), 1, mtime=0)
            write(p, new)
            if rehash:
                edit(k5, lambda d: d["predictions"].update(
                    sha256=D.hashlib.sha256(new).hexdigest()))(f)
        return fn
    fails("a per-crop file with a row less, its hash made to match", rows(
        lambda x: x.pop(5), True), ["W5"], "not the draws'")
    fails("a per-crop file compressed again: other bytes, the same rows",
          rows(lambda x: None, False), ["W6"], "text_off_k5")
    bad, r, f = reopened(lambda f: write(os.path.join(
        f, "scores", "x.json.part"), b"half"))
    check("a .part file left by a kill is cleared, not a fault",
          r["passed"] and not os.path.exists(os.path.join(
              f, "scores", "x.json.part")), str(bad))


# ================================================================ 10 smoke
CLEAN = {"commit": "0" * 40, "dirty": False, "status": []}


def cheap(spec):
    """Stand-in winners that take seconds: prototype and k-NN on plain, and
    the tree-route prototype on fake, with its text side."""
    return [dict(SW.cfg_of(), backbone="plain"),
            dict(SW.cfg_of(rule={"name": "knn", "T": 0.07}),
                 backbone="plain"), WINNERS["fake"]]


def smoke_run_yaml(w, tmp):
    p = os.path.join(tmp, "run_smoke.yaml")
    SW._dump({"spec": w.spec.path, "search_run": os.path.join(
        w.tmp, "world", "run.yaml"), "out": os.path.join(tmp, "winners"),
        "device": "cpu"}, p)
    return p


def test_smoke(w, tmp):
    print("10 the smoke run")
    M = script("smoke")
    real = W.Spec(SPEC, ROOT)
    cfgs = M.configs(real)
    check("the real run: WP25c's eleven on DINOv3 H+, then label propagation "
          "with a blend and names on BioCLIP 2.5 Huge",
          [c["backbone"] for c in cfgs] == ["dinov3_vith16plus"] * 11
          + ["bioclip25_huge"] and cfgs[:11] == M.OLD.configs(
              real.search, ("dinov3_vith16plus",))
          and cfgs[11]["rule"] == {"name": "labelprop", "K": 100}
          and [len(M.results_of(real, c)) for c in cfgs] == [1] * 11 + [3]
          and all(M.results_of(real, cfgs[11])["names_only"][k]
                  == cfgs[11][k] for k in ("geometry", "enhancement", "tta"))
          and M.N_DRAWS == 2 and M.PARTITION == "train")
    dspec = SW._load(os.path.join(w.root, "experiments", "v3_draws",
                                  "spec.yaml"))
    inp = D.v3_inputs(w.run, dspec, w.root)
    d = os.path.join(tmp, "smoke_draws")
    k_max = M.smoke_draws(inp, dspec, d)
    ids = [str(99_990 + i) for i in range(75)]
    check("every species usable in training, to its largest k, by hand",
          k_max == {s: STOPS[i - 69] if i >= 69 else 100 if i % 10 == 0
                    else 50 for i, s in enumerate(ids)})
    inp.heldout = {"Gen0", "Gen23"}                # species 0-2 and 69-71
    check("the held-out genera are kept in, and marked", M.smoke_draws(
        inp, dspec, os.path.join(tmp, "smoke_held")) == k_max
          and [r["species_id"] for r in csv.DictReader(io.StringIO(read(
              os.path.join(tmp, "smoke_held", M.JOB, "species.csv")).decode(
              ))) if r["heldout_genus"] == "1"] == ids[:3] + ids[69:72])
    jobs, got = M.smoke_jobs(w.spec, w.run, d)
    part = {r[0]: r[5] for r in D._csv_rows(os.path.join(
        w.run["split"], "split_crops.csv.gz"), D.SPLIT_COLUMNS)}
    used = {k for sp in got[1].values() for r in sp.values() for _, k in r} \
        | {q[0] for x in got[2].values() for q in x}
    check("its tests: the real ones' sizes, two draws, training crops only",
          {t: j.C for t, j in jobs.items()} == {
              **{f"k{k}": n for k, n in PER_K.items()}, "k100_curve": 7}
          and all(j.n_draws == 2 and len(j.draws) == 2
                  for j in jobs.values())
          and {part[k] for k in used | set(jobs["k1"].pool_keys)}
          == {"train"})
    # the draws by a second route: the order of WP23's formula
    sp = ids[72]                                   # sizes 7 and 12: k = 5
    deps = defaultdict(list)
    for key, (s, grp, pub, p) in inp.recs.items():
        if s == sp and p == "train":
            deps[grp].append((pub, key))
    h = SW.hx
    first = None
    for attempt in range(50):
        o = sorted(deps, key=lambda g: h(f"12345|{M.JOB}|0|{sp}|{attempt}|"
                                         f"{g}"))
        n, took = 0, []
        for g in o:
            if n >= 5:
                break
            took.append(g)
            n += len(deps[g])
        if n >= 5 and sum(len(deps[g]) for g in o if g not in took) >= 10:
            first = took
            break
    refs = sorted((x for g in first for x in deps[g]), key=lambda x: h(
        f"12345|{M.JOB}|0|{sp}|refs|{x[0]}"))[:5]
    check("a species' references in draw 0 rebuilt from WP23's formula, with "
          "this job's own name", [k for _, k in sorted(got[1][0][sp])]
          == [k for _, k in refs])
    with patched(w.spec, "n_species", {**w.spec.n_species,
                                       "per_k": {**PER_K, 5: 74}}):
        check("refused: fewer species than the real test", raises(
            lambda: M.smoke_jobs(w.spec, w.run, d), M.SmokeError,
            "k5: 73 of 74"))
    rp, n = smoke_run_yaml(w, tmp), [0]
    M.git_state = lambda root: dict(CLEAN)
    M.configs = cheap

    def go(out=None):
        n[0] += 1
        out = out or os.path.join(tmp, f"smoke{n[0]}")
        buf, code = io.StringIO(), None
        try:
            with redirect_stdout(buf):
                M.main(["--out", out, "--run", rp])
        except SystemExit as e:
            code = e.code
        return code, buf.getvalue(), out
    code, said, out = go()
    rep = load(os.path.join(out, "smoke_report.json"))
    check("the whole script on the world: exit 0, three of three",
          code == 0 and rep["passed"] is True and "ALL OK" in said
          and [e["ok"] for e in rep["configurations"]] == [True] * 3,
          said[-300:])
    check("only the draws and the report written",
          {os.path.relpath(os.path.join(x, f), out).replace(os.sep, "/")
           for x, _, fs in os.walk(out) for f in fs} == {
               "smoke_report.json", f"draws/{M.JOB}/draws.csv.gz",
               f"draws/{M.JOB}/species.csv"})
    words = set(re.findall(r'"([a-z_0-9]+)":', json.dumps(rep)))
    check("no score in the report", not words & {
        "scores", "by_k", "recall", "top3", "areas_balanced", "rank_recall",
        "macro_balanced"} and "identical_results" in words)
    real_numbers, k = W.numbers, [0]

    def drifting(*a):
        s, rank, byk = real_numbers(*a)
        k[0] += 1
        if k[0] == 9:                  # the second scoring's second test
            byk["top3"]["sd"][0] += 1e-13
        return s, rank, byk
    with patched(W, "numbers", drifting):
        code, said, o = go()
    e = load(os.path.join(o, "smoke_report.json"))["configurations"]
    check("a second scoring that differs in one last digit: FAILED",
          code == 1 and [x["identical_results"] for x in e]
          == [False, True, True] and "FAILED" in said)

    def wrong(*a):
        s, rank, byk = real_numbers(*a)
        s["macro_balanced"][0][0] += 0.01
        return s, rank, byk
    with patched(W, "numbers", wrong):
        code, said, o = go()
    e = load(os.path.join(o, "smoke_report.json"))["configurations"]
    check("a recount that differs: the configuration fails, no number named",
          code == 1 and not any(x["ran"] for x in e)
          and all("W5" in x["error"] and not re.search(
              r"\d\.\d", x["error"]) for x in e))
    with patched(M.OLD, "check_training_only", lambda j, r: ["1 crops"]):
        code, _, o = go()
        check("a crop outside training: not run", "not training crops" in
              str(code) and not os.path.exists(os.path.join(
                  o, "smoke_report.json")))
    for name, o in (("the winners' results", os.path.join(tmp, "winners",
                                                          "s")),
                    ("the search's", os.path.join(w.run["out"], "s")),
                    ("the text step's", os.path.join(w.run["out_text"],
                                                     "s")),
                    ("the draws", os.path.join(w.run["draws"], "s"))):
        code, _, _ = go(o)
        check(f"refused: --out inside {name} folder", "lies inside" in str(
            code) and not os.path.exists(o))
    M.git_state = lambda root: {"dirty": True, "status": [" M x"]}
    check("refused: uncommitted changes", "uncommitted" in str(go()[0]))
    check("no file left open", not held(tmp), str(held(tmp)))


# ================================================================== 11 GPU
def smoke_child(rp, out):
    """smoke.py's main on cuda:0, in a process where nothing has touched
    CUDA, as in a real run."""
    import torch
    M = script("smoke")
    M.git_state = lambda root: dict(CLEAN)
    M.configs = cheap
    before, code = torch.cuda.is_initialized(), None
    try:
        with redirect_stdout(io.StringIO()):
            M.main(["--out", out, "--run", rp, "--device", "cuda:0"])
    except SystemExit as e:
        code = e.code
    dump(out + ".child.json", {"before": before, "code": code})


def test_gpu(w, tmp):
    import torch
    print("11 GPU (cuda:0, a fresh process)")
    if not torch.cuda.is_available():
        print("  SKIP  no GPU here")
        return
    out = os.path.join(tmp, "smoke_gpu")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), CHILD,
                        smoke_run_yaml(w, tmp), out], capture_output=True,
                       text=True, timeout=3600)
    child = load(out + ".child.json") if os.path.exists(
        out + ".child.json") else {}
    p = os.path.join(out, "smoke_report.json")
    e = load(p)["configurations"] if os.path.exists(p) else []
    check("the smoke run on the GPU: exit 0, every configuration ran, "
          "finite, identical twice, its memory recorded",
          child == {"before": False, "code": 0} and len(e) == 3
          and all(x["ok"] and x["peak_gpu_bytes"] > 0 for x in e),
          (r.stderr or "")[-300:] or str([x["error"] for x in e]))


def main():
    tmp = tempfile.mkdtemp(prefix="winners_")
    try:
        w = guarded("the world", lambda: World(tmp))
        check("the world builds: five searches and a text step closed",
              w is not None)
        if w is None:
            return
        guarded("1 spec", lambda: test_spec(w, tmp))
        guarded("2 git", lambda: test_git(w, tmp))
        guarded("3 choose", lambda: test_choose(w))
        guarded("4 finished", lambda: test_finished(w, tmp))
        jobs = guarded("5 jobs", lambda: test_jobs(w, tmp))
        check("the jobs were made", jobs is not None)
        if jobs:
            made = guarded("6 numbers", lambda: test_numbers(w, jobs))
            check("the numbers were made", made is not None)
            if made:
                with recounted_once():
                    guarded("6a recount", lambda: test_recount(made))
            guarded("7 rankings", lambda: test_rankings(w, jobs))
        ran = guarded("8 the run", lambda: test_run(w, tmp))
        check("the run finished", ran is not None)
        if ran:
            go, out, _, found, chosen = ran
            guarded("8a summary", lambda: test_summary(w, tmp, go, out,
                                                       found, chosen))
            with recounted_once():
                guarded("9 checks", lambda: test_checks(w, tmp, out, found,
                                                        chosen))
        guarded("10 smoke", lambda: test_smoke(w, tmp))
        guarded("11 GPU", lambda: test_gpu(w, tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
        sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    if CHILD in sys.argv:
        smoke_child(*sys.argv[sys.argv.index(CHILD) + 1:])
    else:
        main()
