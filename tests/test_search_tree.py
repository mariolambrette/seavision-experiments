#!/usr/bin/env python3
"""Checks of the v3 tree route, probabilities and rank recall
(evaluate/classify.py "v3 tree route", evaluate/search.py, evaluate/
metrics.py "v3 rank recall"; schedule WP25b, code part 2; project doc "WP25
config decisions", decisions 9, 10 and 14), with every answer worked out by
hand or by a second, independent implementation.

  1  spec          the real spec loads, its route ranks from the tree spec;
                   every WP25b field this part implements, changed, refused
  2  route tree    children, nodes with a choice and one-child nodes,
                   priors (each class's product exactly 1/C), taxa, by hand
                   on a five-class tree; paths that are not a tree refused
  3  node rules    prototype with its log prior and T; LDA at k = 1 nearest
                   prototype at T = 0.07, at k >= 5 scikit-learn's posterior
                   with the priors passed; probe; soft k-NN with all of a
                   node's references when fewer than 20; the MLP's seed with
                   the node; label propagation and zero-shot refused
  4  product       the summed logs by hand = the product of the conditionals;
                   probabilities sum to 1; classifiers only at nodes with a
                   choice, with their references, labels and priors; an
                   excluded child gives minus infinity; unnormalised output
                   refused
  5  ties, top-3   minus infinity ranked last, ties by prototype then index
  6  probabilities prototype softmax(-d^2/2T) by hand, the blend's form at
                   scale 1/T; T = 0.07 for reporting; every rule's
                   log-probabilities on the direct route
  7  rank recall   both readings by hand (they disagree); ties by the
                   species ranking; recall from hits by hand
  8  world         the made-up tree built by WP16's own code (T1-T8, counts
                   by hand); the job's route by hand (30 nodes with a
                   choice; one-child nodes 8, 8 and 9); the tree manifest
                   pinned; configurations; every rule's tree trial equal to
                   a second implementation; seeds per node; rank recall on
                   both routes; the record and the entry script
  9  GPU           where there is one: the tree route's torch rules on
                   cuda:0 in deterministic mode, identical twice, agreeing
                   with the CPU (skipped without a GPU)

    python tests/test_search_tree.py
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stdout
from fractions import Fraction

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

from evaluate import classify as K  # noqa: E402
from evaluate import metrics as M  # noqa: E402
from evaluate import search as S  # noqa: E402
from evaluate import taxonomy as T  # noqa: E402
from search_world import HAND_TREE, build, cfg_of, scheme_paths  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    """True if fn raises exc (with text in its message); any other exception
    counts as False."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return isinstance(e, exc) and (text is None or text in str(e))
    return False


def attempt(fn):
    """fn() -> (value, None), or (None, the error) for any exception,
    SystemExit included (run.py's refusals), so a refusal or a crash is
    reported as a failed check, never as a crash of this file."""
    try:
        return fn(), None
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def guarded(name, fn):
    """Run a group of checks; an exception inside it is a failed check."""
    _, err = attempt(fn)
    if err:
        check(f"{name}: ran to the end", False, err)


def close(a, b, tol=1e-9):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0))


def lse(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


SPEC = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
ROOT_ID = "root:Biota"
# The five-class tree (group 2 onwards): O1 holds F1 (genus G1: s0, s1) and
# A2 (G2: s2); a dissolved placeholder order holds F3 (G3: s3, G4: s4). A2
# sorts before F1 by name but after it by class, so the order of children
# (by lowest class beneath) is visible.
SMALL = [("order:O1", "family:F1", "genus:G1", "species:s0"),
         ("order:O1", "family:F1", "genus:G1", "species:s1"),
         ("order:O1", "family:A2", "genus:G2", "species:s2"),
         ("order:[order of F3]", "family:F3", "genus:G3", "species:s3"),
         ("order:[order of F3]", "family:F3", "genus:G4", "species:s4")]
# 1-d references (k = 1), one per class, and two queries.
X1 = np.array([[0.0], [2.0], [6.0], [10.0], [12.0]])
Y1 = np.arange(5)
Q1 = np.array([[1.0], [11.0]])


# ------------------------------------------------------------------ 1 spec
def test_spec(tmp):
    print("1 spec")
    sp = S.Spec(SPEC, ROOT)
    check("the real spec loads; route ranks read from the tree spec",
          sp.route_ranks == ["order", "family", "genus", "species"]
          and sp.tree_spec["tree"]["route_ranks"] == sp.route_ranks)
    base = yaml.safe_load(open(SPEC, encoding="utf-8"))

    def refused(fn, text=None):
        s = copy.deepcopy(base)
        fn(s)
        p = os.path.join(tmp, "broken.yaml")
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(s, fh, sort_keys=False)
        return raises(lambda: S.Spec(p, ROOT), S.SearchError, text)
    missed = []
    for key in S.IMPLEMENTED_SPACE["tree_route"]:
        if not refused(lambda s: s["search_space"]["tree_route"].__setitem__(
                key, "other"), "search_space.tree_route"):
            missed.append(key)
    check("every tree_route setting changed: refused (15)", not missed
          and len(S.IMPLEMENTED_SPACE["tree_route"]) == 15, str(missed))
    cases = {
        "routes without tree": (lambda s: s["search_space"].__setitem__(
            "routes", ["direct"]), "search_space.routes"),
        "a tree_route setting added": (lambda s: s["search_space"][
            "tree_route"].__setitem__("floor", 1e-6), "tree_route"),
        "prototype T off soft k-NN's grid": (lambda s: s["search_space"]
                                             .__setitem__("prototype_T",
                                                          [0.01, 0.1, 1.0]),
                                             "prototype_T"),
        "reporting T": (lambda s: s["probabilities"].__setitem__(
            "prototype_T_reporting", 0.1), "probabilities"),
        "prototype probabilities": (lambda s: s["probabilities"].__setitem__(
            "prototype", "softmax_of_cos"), "probabilities"),
        "k-NN probabilities": (lambda s: s["probabilities"].__setitem__(
            "knn", "softmax"), "probabilities"),
        "rank recall": (lambda s: s["record"].__setitem__(
            "rank_recall", ["predicted_species_ancestors"]), "rank_recall"),
        "rank recall averaged over taxa": (lambda s: s["record"].__setitem__(
            "rank_recall_averaged", "over_taxa"), "rank_recall_averaged"),
        "a tree spec whose route ranks change": (
            lambda s: s["inputs"].__setitem__("tree_spec",
                                              _bad_tree_spec(tmp)),
            "tree spec"),
    }
    for name, (fn, text) in cases.items():
        check(f"refused: {name}", refused(fn, text))


def _bad_tree_spec(tmp):
    """A copy of the tree spec with route ranks it does not implement,
    written inside a copy of the repository's experiments folder. -> its
    path relative to ROOT is not possible, so an absolute path."""
    t = yaml.safe_load(open(os.path.join(ROOT, "experiments", "v3_tree",
                                         "spec.yaml"), encoding="utf-8"))
    t["tree"]["route_ranks"] = ["family", "genus", "species"]
    p = os.path.join(tmp, "tree_spec_bad.yaml")
    with open(p, "w", encoding="utf-8") as fh:
        yaml.safe_dump(t, fh, sort_keys=False)
    return p


# ------------------------------------------------------------ 2 route tree
def test_route_tree():
    print("2 route tree (five classes, by hand)")
    rt = K.RouteTree(SMALL, ROOT_ID)
    check("children by hand, ordered by lowest class beneath", rt.children
          == {ROOT_ID: ["order:O1", "order:[order of F3]"],
              "order:O1": ["family:F1", "family:A2"],
              "order:[order of F3]": ["family:F3"],
              "family:F1": ["genus:G1"], "family:A2": ["genus:G2"],
              "family:F3": ["genus:G3", "genus:G4"],
              "genus:G1": ["species:s0", "species:s1"],
              "genus:G2": ["species:s2"], "genus:G3": ["species:s3"],
              "genus:G4": ["species:s4"]})
    check("nodes with a choice, breadth first: root, O1, F3, G1",
          rt.choice == [ROOT_ID, "order:O1", "family:F3", "genus:G1"])
    check("one-child nodes: [order of F3], F1, A2, G2, G3, G4",
          rt.one_child == ["order:[order of F3]", "family:F1", "family:A2",
                           "genus:G2", "genus:G3", "genus:G4"])
    check("priors: classes beneath each child over the node's",
          close(rt.prior(ROOT_ID), [3 / 5, 2 / 5])
          and close(rt.prior("order:O1"), [2 / 3, 1 / 3])
          and close(rt.prior("family:F3"), [0.5, 0.5])
          and close(rt.prior("genus:G1"), [0.5, 0.5]))
    check("every class's prior is exactly 1/5 (product along its path, "
          "exact fractions)", all(_exact_prior(rt, c) == Fraction(1, 5)
                                  for c in range(5)))
    check("child of each class at a node; -1 off the node",
          rt.child_of[ROOT_ID].tolist() == [0, 0, 0, 1, 1]
          and rt.child_of["order:O1"].tolist() == [0, 0, 1, -1, -1]
          and rt.child_of["genus:G1"].tolist() == [0, 1, -1, -1, -1]
          and rt.child_of["family:F3"].tolist() == [-1, -1, -1, 0, 1])
    tx, names = rt.taxa(2)
    tf, nf = rt.taxa(1)
    check("taxa at a depth, ordered by lowest class: genera G1-G4; families "
          "F1, A2, F3", tx.tolist() == [0, 0, 1, 2, 3] and names == [
              "genus:G1", "genus:G2", "genus:G3", "genus:G4"]
          and tf.tolist() == [0, 0, 1, 2, 2]
          and nf == ["family:F1", "family:A2", "family:F3"])
    bad = {
        "paths of two lengths": SMALL[:4] + [SMALL[4][:3]],
        "a family under two orders": SMALL + [("order:O2", "family:F1",
                                               "genus:G9", "species:s9")],
        "a node at two depths": SMALL + [("order:O1", "family:A2",
                                          "genus:G2", "genus:G1")],
        "two classes on one leaf": SMALL + [SMALL[0]],
        "the root inside a path": SMALL + [(ROOT_ID, "family:F9", "genus:G9",
                                            "species:s9")],
        "no paths": [],
    }
    for name, paths in bad.items():
        check(f"refused: {name}", raises(lambda: K.RouteTree(paths, ROOT_ID),
                                         K.ClassifyError))


def _exact_prior(rt, c):
    """The product of the priors along class c's path, in exact
    fractions."""
    f, node = Fraction(1), rt.root
    for nxt in rt.paths[c]:
        kids = rt.children[node]
        f *= Fraction(len(rt.beneath[nxt]), len(rt.beneath[node]))
        assert nxt in kids
        node = nxt
    return f


# ------------------------------------------------------------ 3 node rules
def test_node_rules():
    print("3 node rules")
    # Node O1 at k = 1: F1 holds references 0 and 2 (mean 1), A2 holds 6.
    ref, lab, q = X1[:3], np.array([0, 0, 1]), np.array([[1.0]])
    prior = np.array([2 / 3, 1 / 3])
    got = K.node_log_probabilities("prototype", {"name": "prototype",
                                                 "T": 0.7}, ref, lab, q, 2,
                                   prior, 1, 0)
    z = [-0.0 / 1.4 + math.log(2 / 3), -25.0 / 1.4 + math.log(1 / 3)]
    check("prototype: log softmax(-d^2/2T + log prior), by hand (d^2 = 0, "
          "25; T = 0.7)", close(got, [[z[0] - lse(z), z[1] - lse(z)]],
                                1e-6))
    lda1 = K.node_log_probabilities("lda", {"name": "lda"}, ref, lab, q, 2,
                                    prior, 1, 0)
    check("LDA at k = 1: nearest prototype with the priors at T = 0.07",
          close(lda1, K.prototype_log_probabilities(
              K.nearest_prototype(ref, lab, q, 2), 0.07, prior), 1e-12))
    rng = np.random.default_rng(3)
    R5 = np.vstack([rng.normal(0, 1, (10, 3)), rng.normal(1.5, 1, (5, 3))])
    y5 = np.array([0] * 10 + [1] * 5)
    q5 = rng.normal(0.7, 1, (6, 3))
    pri = np.array([0.3, 0.7])            # unlike the counts' 2/3, 1/3
    lda5 = K.node_log_probabilities("lda", {"name": "lda"}, R5, y5, q5, 2,
                                    pri, 5, 0)
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                    priors=pri).fit(R5, y5)
    sk_default = LinearDiscriminantAnalysis(solver="lsqr",
                                            shrinkage="auto").fit(R5, y5)
    check("LDA at k >= 5: scikit-learn's posterior with the priors passed",
          close(np.exp(lda5), sk.predict_proba(q5), 1e-10))
    check("... the priors passed, not the reference counts (10 against 5)",
          not close(np.exp(lda5), sk_default.predict_proba(q5), 1e-3))
    check("LDA: priors of the wrong length, not summing to 1, or zero, "
          "refused", all(raises(lambda: K.shrinkage_lda(R5, y5, q5, 2,
                                                        priors=bad),
                                K.ClassifyError)
                         for bad in ([1.0], [0.6, 0.6], [1.0, 0.0])))
    pr = K.node_log_probabilities("probe", {"name": "probe", "C": 1.0},
                                  R5, y5, q5, 2, pri, 5, 0)
    check("probe: log-softmax of the probe's logits", close(
        pr, K.log_softmax(K.linear_probe(R5, y5, q5, 2, 1.0)), 1e-12))
    # soft k-NN: A holds references at 0 and 40 degrees, B at 90; the query
    # at 10 degrees. Fewer than 20 references: all three vote.
    ang = np.radians([0.0, 40.0, 90.0])
    Rk = np.stack([np.cos(ang), np.sin(ang)], 1)
    qk = np.array([[np.cos(np.radians(10)), np.sin(np.radians(10))]])
    c = [math.cos(math.radians(x)) for x in (10, 30, 80)]
    w = [math.exp((ci - c[0]) / 0.07) for ci in c]
    want = [math.log((w[0] + w[1]) / sum(w)), math.log(w[2] / sum(w))]
    kn = K.node_log_probabilities("knn", {"name": "knn", "T": 0.07}, Rk,
                                  np.array([0, 0, 1]), qk, 2, None, 5, 0)
    check("soft k-NN: every reference votes when fewer than 20 (by hand; "
          "float32 cosines over T = 0.07)", close(kn, [want], 2e-5))
    kn2 = K.node_log_probabilities("knn", {"name": "knn", "T": 0.07}, Rk,
                                   np.array([0, 0, 1]), qk, 2, None, 5, 0,
                                   knn_neighbours=2)
    check("... and with 2 neighbours B gets no vote: minus infinity",
          kn2[0, 1] == -np.inf and close(kn2[0, 0], 0.0))
    seen = []
    real = K.mlp_on_probe

    def spy(ref_, y_, q_, C_, probe, wf, alpha, seed, dev="cpu"):
        seen.append((seed, wf, alpha, len(ref_)))
        return np.zeros((len(q_), C_))
    K.mlp_on_probe = spy
    try:
        m = K.node_log_probabilities(
            "mlp", {"name": "mlp", "width_fraction": 0.25, "alpha": 1e-4},
            R5, y5, q5, 2, pri, 5, 987654321)
    finally:
        K.mlp_on_probe = real
    check("MLP: the seed given, its settings, the node's references",
          seen == [(987654321, 0.25, 1e-4, 15)] and close(
              m, np.full((6, 2), math.log(0.5))))
    s0 = int.from_bytes(hashlib.sha256(
        b"12345|mlp|main-validation|3|20").digest()[:8], "big")
    s1 = int.from_bytes(hashlib.sha256(
        b"12345|mlp|main-validation|3|20|family:Labridae").digest()[:8],
        "big")
    check("MLP seed: without a node the direct route's, unchanged; with a "
          "node '|{node}' appended", K.mlp_seed(12345, "main-validation", 3,
                                                20) == s0
          and K.mlp_seed(12345, "main-validation", 3, 20,
                         "family:Labridae") == s1 and s0 != s1)
    for name in ("labelprop", "zeroshot", "svm"):
        check(f"no tree route: {name}", raises(
            lambda: K.node_log_probabilities(name, {"name": name}, R5, y5,
                                             q5, 2, pri, 5, 0),
            K.ClassifyError, "no tree route"))


# --------------------------------------------------------------- 4 product
def _small_hand(q, T_):
    """The five classes' probabilities for a 1-d query, as the product of
    the hand conditionals (prototype with priors), never via the code."""
    def cond(d2s, priors):
        z = [-d2 / (2 * T_) + math.log(p) for d2, p in zip(d2s, priors)]
        return [math.exp(v - lse(z)) for v in z]
    root = cond([(q - 8 / 3) ** 2, (q - 11) ** 2], [3 / 5, 2 / 5])
    o1 = cond([(q - 1) ** 2, (q - 6) ** 2], [2 / 3, 1 / 3])
    g1 = cond([(q - 0) ** 2, (q - 2) ** 2], [0.5, 0.5])
    f3 = cond([(q - 10) ** 2, (q - 12) ** 2], [0.5, 0.5])
    return [root[0] * o1[0] * g1[0], root[0] * o1[0] * g1[1],
            root[0] * o1[1], root[1] * f3[0], root[1] * f3[1]]


def test_product():
    print("4 the product along the path (summed logs)")
    rt = K.RouteTree(SMALL, ROOT_ID)
    calls = []

    def proto(node, ref, lab, query, n, prior):
        calls.append((node, ref[:, 0].tolist(), lab.tolist(),
                      np.round(prior, 12).tolist()))
        return K.prototype_log_probabilities(
            K.nearest_prototype(ref, lab, query, n), 0.7, prior)
    got = K.tree_log_scores(rt, proto, X1, Y1, Q1)
    want = [_small_hand(1.0, 0.7), _small_hand(11.0, 0.7)]
    check("exp(summed logs) = the product of the conditionals, by hand",
          close(np.exp(got), want, 1e-6))
    check("for query 1: s0 and s1 equal (G1 splits them evenly)",
          close(got[0, 0], got[0, 1], 1e-9))
    check("probabilities sum to 1 over the classes", close(
        np.exp(got).sum(1), [1, 1], 1e-12))
    check("classifiers only at the nodes with a choice, with their "
          "references, child labels and priors (one-child nodes fit nothing)",
          calls == [(ROOT_ID, [0, 2, 6, 10, 12], [0, 0, 0, 1, 1],
                     np.round([0.6, 0.4], 12).tolist()),
                    ("order:O1", [0, 2, 6], [0, 0, 1],
                     np.round([2 / 3, 1 / 3], 12).tolist()),
                    ("family:F3", [10, 12], [0, 1], [0.5, 0.5]),
                    ("genus:G1", [0, 2], [0, 1], [0.5, 0.5])], str(calls))

    def excl(node, ref, lab, query, n, prior):
        out = np.full((len(query), n), math.log(1 / n))
        if node == "order:O1":
            out[:] = [0.0, -np.inf]                     # A2 gets nothing
        return out
    ex = K.tree_log_scores(rt, excl, X1, Y1, Q1)
    check("a child given probability zero: minus infinity for every class "
          "beneath it, and only those", (ex[:, 2] == -np.inf).all()
          and np.isfinite(np.delete(ex, 2, 1)).all())
    for name, fn in (
            ("raw scores (not normalised)", lambda nd, r, la, qq, n, p:
             K.nearest_prototype(r, la, qq, n)),
            ("NaN", lambda nd, r, la, qq, n, p: np.full((len(qq), n),
                                                        np.nan)),
            ("plus infinity", lambda nd, r, la, qq, n, p: np.full(
                (len(qq), n), np.inf)),
            ("a wrong shape", lambda nd, r, la, qq, n, p: np.zeros(
                (len(qq), n + 1)))):
        check(f"a node giving {name}: refused", raises(
            lambda: K.tree_log_scores(rt, fn, X1, Y1, Q1), K.ClassifyError))


# ------------------------------------------------------------ 5 ties, top-3
def test_ties():
    print("5 ties and top-3 (minus infinity)")
    s = np.array([[0.0, -np.inf, -np.inf], [-np.inf, -np.inf, -1.0],
                  [-np.inf, -2.0, -np.inf]])
    p = np.array([[0.0, 1.0, 2.0], [5.0, 1.0, 0.0], [3.0, 0.0, 3.0]])
    check("minus infinity last; its ties by prototype, then lowest index",
          K.ranked(s, p, neg_inf=True).tolist() == [[0, 2, 1], [2, 0, 1],
                                                    [1, 0, 2]])
    check("top-3 from the same scores", K.ranked(s, p, top=2, neg_inf=True)
          .tolist() == [[0, 2], [2, 0], [1, 0]])
    check("the direct route still refuses minus infinity", raises(
        lambda: K.ranked(s, p), K.ClassifyError))
    check("NaN and plus infinity refused on the tree route too",
          raises(lambda: K.ranked([[np.nan, 0.0]], [[0.0, 0.0]],
                                  neg_inf=True), K.ClassifyError)
          and raises(lambda: K.ranked([[np.inf, 0.0]], [[0.0, 0.0]],
                                      neg_inf=True), K.ClassifyError)
          and raises(lambda: K.ranked([[0.0, 0.0]], [[-np.inf, 0.0]],
                                      neg_inf=True), K.ClassifyError))


# ---------------------------------------------------------- 6 probabilities
def test_probabilities():
    print("6 probabilities (decision 10)")
    s = np.array([[-1.0, -4.0]])
    a = -math.log(1 + math.exp(-3))
    check("prototype: softmax(-d^2/2T) by hand (T = 0.5)", close(
        K.prototype_log_probabilities(s, 0.5), [[a, -3 + a]], 1e-12))
    z = [-1 + math.log(0.25), -4 + math.log(0.75)]
    check("... with a prior, by hand", close(
        K.prototype_log_probabilities(s, 0.5, [0.25, 0.75]),
        [[z[0] - lse(z), z[1] - lse(z)]], 1e-12))
    check("= the blend's prototype form at scale 1/T", close(
        np.exp(K.prototype_log_probabilities(s, 0.07)),
        K.probabilities("prototype", s, 1 / 0.07), 1e-12))
    check("T a positive float; a prior per class", all(raises(
        fn, K.ClassifyError) for fn in (
            lambda: K.prototype_log_probabilities(s, 0.0),
            lambda: K.prototype_log_probabilities(s, 1),
            lambda: K.prototype_log_probabilities(s, 0.5, [1.0]),
            lambda: K.prototype_log_probabilities(s, 0.5, [0.0, 1.0]))))
    check("k-NN: log of the normalised votes; no vote minus infinity",
          close(K.vote_log_probabilities([[3.0, 1.0, 0.0]])[:, :2],
                [[math.log(0.75), math.log(0.25)]], 1e-12)
          and K.vote_log_probabilities([[3.0, 1.0, 0.0]])[0, 2] == -np.inf)
    check("k-NN: a row without votes, or a negative vote, refused",
          raises(lambda: K.vote_log_probabilities([[0.0, 0.0]]),
                 K.ClassifyError)
          and raises(lambda: K.vote_log_probabilities([[1.0, -0.5]]),
                     K.ClassifyError))
    check("reporting T = 0.07, the spec's", S.T_REPORT == 0.07 ==
          S.IMPLEMENTED_PROBABILITIES["prototype_T_reporting"]
          and S.LDA_K1_T == 0.07)
    neg = np.array([[-0.1, -0.5, -2.0]])
    f = S.species_log_probabilities
    check("direct route: prototype at T = 0.07; LDA at k = 1 the same; "
          "LDA, probe, MLP log-softmax", close(
              f(cfg_of(rule={"name": "prototype"}), neg, 5),
              K.prototype_log_probabilities(neg, 0.07), 1e-12)
          and close(f(cfg_of(rule={"name": "lda"}), neg, 1),
                    K.prototype_log_probabilities(neg, 0.07), 1e-12)
          and close(f(cfg_of(rule={"name": "lda"}), neg, 5),
                    K.log_softmax(neg), 1e-12)
          and close(f(cfg_of(rule={"name": "mlp", "width_fraction": 1.0,
                                   "alpha": 1e-4}), neg, 20),
                    K.log_softmax(neg), 1e-12))
    v = np.array([[2.0, 0.0, 2.0], [0.0, 0.0, 0.0]])
    lpv = f(cfg_of(rule={"name": "labelprop", "K": 30}),
            np.array([[2.0, -0.5, 2.0], [0.0, 0.0, 0.0]]), 5)
    check("direct route: label propagation negatives clipped, then "
          "row-normalised, an all-zero row uniform; k-NN's votes",
          close(np.exp(lpv), [[0.5, 0, 0.5], [1 / 3] * 3], 1e-12)
          and close(np.exp(f(cfg_of(rule={"name": "knn", "T": 0.07}),
                             v[:1], 5)), [[0.5, 0, 0.5]], 1e-12))
    tr = np.array([[-0.2, -np.inf, -1.7]])
    check("tree route: its summed logs as they are", f(cfg_of(
        rule={"name": "prototype", "T": 0.7}, route="tree"), tr, 5)
          .tolist() == tr.tolist())


# ------------------------------------------------------------ 7 rank recall
def test_rank_recall():
    print("7 rank recall (decision 9d), by hand")
    # 9d's example: genus A holds class 0 at 0.40, genus B classes 1 and 2
    # at 0.30 each. The predicted species is A's; B holds 0.60.
    lp = np.log([[0.40, 0.30, 0.30]])
    summed, anc = M.rank_predictions(lp, np.array([[0, 1, 2]]),
                                     np.array([0, 1, 1]))
    check("9d's example: summed reads B, ancestors read A",
          summed.tolist() == [1] and anc.tolist() == [0])
    with np.errstate(divide="ignore"):
        lp = np.log([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0]])
    summed, _ = M.rank_predictions(lp, np.array([[0, 1, 2], [1, 0, 2]]),
                                   np.array([0, 1, 1]))
    check("an exact tie (0.5 each) to the taxon whose best species ranks "
          "first", summed.tolist() == [0, 1])
    lp = np.log([[0.4, 0.4, 0.2]])
    _, anc = M.rank_predictions(lp, np.array([[1, 0, 2]]),
                                np.array([0, 1, 1]))
    check("ancestors: the taxon of the ranking's first species (ties "
          "already broken), not of the lowest index", anc.tolist() == [1])
    lp = np.array([[0.0, -np.inf, -np.inf]])
    summed, anc = M.rank_predictions(lp, np.array([[0, 2, 1]]),
                                     np.array([1, 0, 0]))
    check("minus infinity: no probability", summed.tolist() == [1]
          and anc.tolist() == [1])
    good = (np.log([[0.4, 0.3, 0.3]]), np.array([[0, 1, 2]]),
            np.array([0, 1, 1]))
    for name, args in (
            ("a ranking that is not every class once",
             (good[0], np.array([[0, 0, 2]]), good[2])),
            ("taxa with a gap", (good[0], good[1], np.array([0, 2, 2]))),
            ("NaN", (np.array([[np.nan, 0, 0]]), good[1], good[2])),
            ("shapes", (good[0], good[1][:, :2], good[2]))):
        check(f"refused: {name}", raises(lambda: M.rank_predictions(*args),
                                         M.MetricsError))
    # class 0: deployment a (hits 1, 0), b (hit 1); class 1: d (hit 0)
    hit, true = np.array([1, 0, 1, 0]), np.array([0, 0, 0, 1])
    dep = np.array(["a", "a", "b", "d"])
    check("recall from hits: balanced (0.5 + 1)/2 = 0.75; per crop 2/3; a "
          "class without queries NaN",
          close(M.hit_recall(hit, true, dep, 3)[:2], [0.75, 0.0])
          and np.isnan(M.hit_recall(hit, true, dep, 3)[2])
          and close(M.hit_recall(hit, true, dep, 3, "crop")[:2], [2 / 3, 0]))
    check("refused: hits not 0 or 1", raises(
        lambda: M.hit_recall([0.5, 1, 1, 1], true, dep, 3), M.MetricsError))
    # class 0: deployment a (3 queries), b (1 query); class 1: c (1 query)
    t3, d3 = np.array([0, 0, 0, 0, 1]), np.array(["a", "a", "a", "b", "c"])
    res = {(0, 1): (np.array([1, 1, 1, 1, 1]), t3, d3),
           (0, 5): (np.array([1, 1, 1, 0, 0]), t3, d3),
           (1, 1): (np.array([0, 0, 0, 0, 0]), t3, d3),
           (1, 5): (np.array([0, 0, 0, 1, 1]), t3, d3)}
    sc = M.score_hits(res, [1, 5], 2, 2)
    check("score_hits by hand, balanced: macro 1, 0.25 / 0, 0.75; areas "
          "(ln-k trapezoid) 0.625, 0.375",
          close(sc["macro_balanced"], [[1, 0.25], [0, 0.75]])
          and close(sc["areas_balanced"], [0.625, 0.375])
          and close(sc["mean_balanced"], 0.5))
    check("... per crop: class 0 at k = 5 is 3/4 and 1/4; macro 0.375, "
          "0.625", close(sc["species_crop"][:, 1, 0], [0.75, 0.25])
          and close(sc["macro_crop"][:, 1], [0.375, 0.625]))


# ------------------------------------------------------------------ 8 world
def _tree_by_hand(paths, X, rows, y, Q, node_rule):
    """A second implementation of the tree route: nodes from path prefixes,
    priors from counts, the product as summed logs. node_rule(node, ref,
    lab, query, n, prior) -> log-probabilities."""
    C = len(paths)
    groups = {(): list(range(C))}
    for c, p in enumerate(paths):
        for i in range(1, len(p)):
            groups.setdefault(p[:i], []).append(c)
    out = np.zeros((len(Q), C))
    for prefix, classes in sorted(groups.items(), key=lambda g: (len(g[0]),
                                                                 g[1][0])):
        i = len(prefix)
        if i == len(paths[0]):
            continue
        kids = []
        for c in classes:
            if paths[c][i] not in kids:
                kids.append(paths[c][i])
        if len(kids) < 2:
            continue
        idx = {c: kids.index(paths[c][i]) for c in classes}
        prior = np.array([sum(paths[c][i] == k for c in classes)
                          for k in kids]) / len(classes)
        m = np.array([int(v) in idx for v in y])
        lab = np.array([idx[int(v)] for v in y[m]])
        lp = node_rule(prefix[-1] if prefix else ROOT_ID, X[rows][m], lab, Q,
                       len(kids), prior)
        for c in classes:
            out[:, c] += lp[:, idx[c]]
    return out


def _hand_rule(name, rule, k, job, d):
    def own_lsm(x):
        x = np.asarray(x, np.float64)
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))

    def fn(node, ref, lab, q, n, prior):
        if name == "prototype" or (name == "lda" and k == 1):
            t = rule.get("T", 0.07)
            d2 = np.asarray(K.nearest_prototype(ref, lab, q, n), np.float64)
            return own_lsm(d2 / (2 * t) + np.log(prior))
        if name == "lda":
            from sklearn.discriminant_analysis import \
                LinearDiscriminantAnalysis
            sk = LinearDiscriminantAnalysis(  # float64, as the spec says
                solver="lsqr", shrinkage="auto", priors=prior).fit(
                    np.asarray(ref, np.float64), lab)
            with np.errstate(divide="ignore"):
                return np.log(sk.predict_proba(np.asarray(q, np.float64)))
        if name == "probe":
            return own_lsm(K.linear_probe(ref, lab, q, n, rule["C"]))
        if name == "mlp":
            seed = int.from_bytes(hashlib.sha256(
                f"12345|mlp|{job.name}|{d}|{k}|{node}".encode()).digest()[:8],
                "big")
            pr = K.probe_fit(ref, lab, n, 1.0)
            return own_lsm(K.mlp_on_probe(ref, lab, q, n, pr,
                                          rule["width_fraction"],
                                          rule["alpha"], seed))
        if name == "knn":
            v = K.soft_knn(ref, lab, q, n, rule["T"], 20)
            with np.errstate(divide="ignore"):
                return np.log(v / v.sum(1, keepdims=True))
        raise ValueError(name)
    return fn


def _two_draws(job):
    j = copy.copy(job)
    j.draws, j.n_draws = job.draws[:2], 2
    return j


def test_world(tmp):
    print("8 world: a made-up tree built by WP16's own code")
    run, root, nfix = build(os.path.join(tmp, "world"))
    man = json.load(open(os.path.join(run["taxonomy"], T.MANIFEST),
                         encoding="utf-8"))
    check("the tree built by WP16's code: T1-T8 pass; counts as worked out "
          "by hand", nfix == 69 and all(man["checks"].values())
          and man["counts"] == HAND_TREE, str(man["counts"])[:120])
    got, err = attempt(lambda: _route(run, root))
    check("the job's route loads (tree manifest pinned, every species "
          "placed, a tree)", err is None, err or "")
    if err:
        return
    spec, job, rt = got
    check("the job's route: each species' path by hand (dissolved "
          "placeholders as filled order nodes)", rt.paths == scheme_paths())
    lv = {p: sum(1 for n in rt.one_child if n.startswith(p + ":"))
          for p in ("order", "family", "genus")}
    check("30 nodes with a choice (root, 3 orders, 7 families, 19 genera); "
          "one-child nodes 8, 8, 9 by level",
          len(rt.choice) == 30 and lv == {"order": 8, "family": 8,
                                          "genus": 9}
          and sum(1 for n in rt.choice if n.startswith("order:")) == 3
          and sum(1 for n in rt.choice if n.startswith("family:")) == 7)
    check("every species' prior exactly 1/69", all(
        _exact_prior(rt, c) == Fraction(1, 69) for c in range(69)))
    check("taxa: 11 order-level nodes, 15 families, 28 genera",
          [len(rt.taxa(i)[1]) for i in range(3)] == [11, 15, 28])
    guarded("8 pins", lambda: test_world_pins(spec, run, job, tmp))
    guarded("8 configurations", lambda: test_world_configs(spec))
    guarded("8 trials", lambda: test_world_trials(spec, run, job, rt, tmp))
    guarded("8 rank recall", lambda: test_world_ranks(spec, run, job, rt))
    guarded("8 record", lambda: test_world_record(spec, run, job, rt, root,
                                                  tmp))


def _route(run, root):
    spec = S.Spec(run["spec"], root)
    job = S.Job(spec, run, spec.job)
    return spec, job, S.job_route(spec, run, job)


def test_world_pins(spec, run, job, tmp):
    pins = S.check_pins(spec, run)
    check("the tree manifest pinned and checked with the other inputs",
          pins.get("tree_manifest_sha256") == spec.raw["inputs"][
              "tree_manifest_sha256"])
    bad = dict(run, taxonomy=os.path.join(tmp, "taxonomy_changed"))
    shutil.copytree(run["taxonomy"], bad["taxonomy"])
    with open(os.path.join(bad["taxonomy"], T.MANIFEST), "a") as fh:
        fh.write(" ")
    check("a changed manifest: refused by the pins and by job_route",
          raises(lambda: S.check_pins(spec, bad), S.SearchError,
                 T.MANIFEST)
          and raises(lambda: S.job_route(spec, bad, job), S.SearchError,
                     "pinned"))
    bad = dict(run, taxonomy=os.path.join(tmp, "taxonomy_tampered"))
    shutil.copytree(run["taxonomy"], bad["taxonomy"])
    with open(os.path.join(bad["taxonomy"], "nodes.csv"), "ab") as fh:
        fh.write(b"genus:X,genus,X,family:Fam01,0,,,\n")
    check("a tree file differing from its manifest: refused (read only "
          "through taxonomy.load)", raises(
              lambda: S.job_route(spec, bad, job), S.SearchError,
              "differs"))
    other = copy.copy(job)
    other.species = job.species[:-1] + ["123"]
    check("a class not a species of the tree: refused", raises(
        lambda: S.job_route(spec, run, other), S.SearchError,
        "not a species node"))


def test_world_configs(spec):
    tree = dict(route="tree")
    ok = [cfg_of(rule={"name": "prototype", "T": t}, **tree)
          for t in (0.007, 0.07, 0.7)] + [
        cfg_of(rule=r, **tree) for r in (
            {"name": "lda"}, {"name": "probe", "C": 0.1},
            {"name": "mlp", "width_fraction": 1.0, "alpha": 1e-3},
            {"name": "knn", "T": 0.7})]
    check("accepted on the tree route: prototype with each T, LDA, probe, "
          "MLP, k-NN", all(S.check_config(c, spec) for c in ok))
    want = ('{"backbone":"fake","centring":"survey","enhancement":"none",'
            '"geometry":"square_m10","readout":"cls@2","route":"tree",'
            '"rule":{"T":0.07,"name":"prototype"},"scaling":"whitening",'
            '"tta":"mirror"}')
    check("its canonical JSON by hand", S.canonical(ok[1]) == want)
    bad = {
        "prototype on the tree without T": (cfg_of(**tree), "takes exactly"),
        "prototype on the direct route with T": (
            cfg_of(rule={"name": "prototype", "T": 0.07}), "takes exactly"),
        "T off the grid": (cfg_of(rule={"name": "prototype", "T": 0.5},
                                  **tree), "not in the spec"),
        "T as a whole number": (cfg_of(rule={"name": "prototype", "T": 1},
                                       **tree), "must be float"),
        "T for LDA": (cfg_of(rule={"name": "lda", "T": 0.07}, **tree),
                      "takes exactly"),
        "label propagation on the tree": (cfg_of(
            rule={"name": "labelprop", "K": 30}, **tree), "no tree route"),
        "zero-shot on the tree (text)": (cfg_of(
            rule={"name": "zeroshot", "form": "common"}, **tree), "text"),
        "an unknown route": (cfg_of(route="graph"), "route"),
    }
    for name, (cfg, text) in bad.items():
        check(f"refused: {name}", raises(lambda: S.check_config(cfg, spec),
                                         S.SearchError, text))


def test_world_trials(spec, run, job, rt, tmp):
    X = S.Vectors(spec, run)(cfg_of(), job)
    paths = scheme_paths()
    # prototype and soft k-NN: every draw and k, against the second
    # implementation scored by hand
    for rule in ({"name": "prototype", "T": 0.07},
                 {"name": "knn", "T": 0.007}):
        cfg = cfg_of(rule=rule, route="tree")
        got, _ = S.score_trial(cfg, spec, job, X, route=rt)
        res = {}
        for d, dr in enumerate(job.draws):
            for k in job.ks:
                rows, y = dr["refs"][k]
                Q = X[dr["q_rows"]]
                sc = _tree_by_hand(paths, X, rows, y, Q,
                                   _hand_rule(rule["name"], rule, k, job, d))
                pr = K.nearest_prototype(X[rows], y, Q, job.C)
                res[(d, k)] = (K.ranked(sc, pr, top=3, neg_inf=True),
                               dr["q_true"], dr["q_dep"])
        want = M.score_configuration(res, job.ks, job.n_draws, job.C)
        check(f"{rule['name']} tree trial = the second implementation, "
              "scored as decision 5 (every draw and k)",
              all(np.array_equal(got[k], want[k]) for k in want),
              f"area {got['mean_balanced']:.3f}")
        check(f"{rule['name']} on the tree: above chance",
              got["mean_balanced"] > 5 / 69)
    S_knn, _ = S._scores(cfg_of(rule={"name": "knn", "T": 0.007},
                                route="tree"), spec, job, X, 0, 50,
                         route=rt)
    check("soft k-NN at T = 0.007: some species excluded (minus infinity), "
          "every query keeps a finite best", (S_knn == -np.inf).any()
          and np.isfinite(S_knn.max(1)).all())
    # LDA, probe, MLP: one draw at k = 1 and 5 against the second
    # implementation (their fits are slower)
    for rule in ({"name": "lda"}, {"name": "probe", "C": 10.0},
                 {"name": "mlp", "width_fraction": 0.25, "alpha": 1e-3}):
        cfg = cfg_of(rule=rule, route="tree")
        ok = True
        for k in (1, 5):
            sc, _ = S._scores(cfg, spec, job, X, 1, k, route=rt)
            dr = job.draws[1]
            rows, y = dr["refs"][k]
            want = _tree_by_hand(paths, X, rows, y, X[dr["q_rows"]],
                                 _hand_rule(rule["name"], rule, k, job, 1))
            # compared as probabilities: scikit-learn's binary posterior,
            # 1 - expit(s), rounds to exactly 0 once the log-odds pass ~37,
            # where the code's log-softmax of the decision keeps the value
            ok &= close(np.exp(sc), np.exp(want), 1e-12) and np.array_equal(
                sc.argmax(1), want.argmax(1)) and np.isfinite(sc).all()
        check(f"{rule['name']} tree scores = the second implementation "
              "(draw 1, k = 1 and 5)", ok)
    seen = []
    real = K.mlp_on_probe

    def spy(ref, y, q, C, probe, wf, alpha, seed, dev="cpu"):
        seen.append(seed)
        return np.zeros((len(q), C))
    K.mlp_on_probe = spy
    try:
        S._scores(cfg_of(rule={"name": "mlp", "width_fraction": 0.25,
                               "alpha": 1e-4}, route="tree"), spec, job, X,
                  2, 20, route=rt)
    finally:
        K.mlp_on_probe = real
    want = [int.from_bytes(hashlib.sha256(
        f"12345|mlp|main-validation|2|20|{n}".encode()).digest()[:8], "big")
        for n in rt.choice]
    check("MLP seeds: one per node with a choice, the node appended "
          "(rebuilt independently)", seen == want and len(set(seen)) == 30)
    j2 = _two_draws(job)
    a, _ = S.score_trial(cfg_of(rule={"name": "probe", "C": 1.0},
                                route="tree"), spec, j2, X, route=rt)
    b, _ = S.score_trial(cfg_of(rule={"name": "probe", "C": 1.0},
                                route="tree"), spec, j2, X, route=rt)
    check("a tree trial twice: identical", all(np.array_equal(a[k], b[k])
                                               for k in a))
    d, _ = S.score_trial(cfg_of(rule={"name": "prototype"}), spec, j2, X)
    t, _ = S.score_trial(cfg_of(rule={"name": "prototype", "T": 0.07},
                                route="tree"), spec, j2, X, route=rt)
    check("the routes differ (the tree is in use)", not np.array_equal(
        d["species_balanced"], t["species_balanced"]))
    check("the tree route without its tree: refused", raises(
        lambda: S.score_trial(cfg_of(rule={"name": "prototype", "T": 0.07},
                                     route="tree"), spec, j2, X),
        S.SearchError, "needs the tree"))


def test_world_ranks(spec, run, job, rt):
    X = S.Vectors(spec, run)(cfg_of(), job)
    j2 = _two_draws(job)
    tx = [rt.taxa(i)[0] for i in range(3)]
    for cfg in (cfg_of(rule={"name": "prototype"}),
                cfg_of(rule={"name": "knn", "T": 0.07}),
                cfg_of(rule={"name": "prototype", "T": 0.7}, route="tree")):
        tag = f"{cfg['rule']['name']}, {cfg['route']}"
        got = S.rank_scores(cfg, spec, j2, X, rt)
        sp, _ = S.score_trial(cfg, spec, j2, X, route=rt)
        anc = [got[r]["ancestors"]["species_balanced"]
               for r in ("genus", "family", "order")]
        check(f"{tag}: ancestors' reading nested, species <= genus <= "
              "family <= order, species by species",
              (sp["species_balanced"] <= anc[0] + 1e-15).all()
              and (anc[0] <= anc[1] + 1e-15).all()
              and (anc[1] <= anc[2] + 1e-15).all())
        filled = [c for c, p in enumerate(scheme_paths())
                  if p[0].startswith("order:[")]
        check(f"{tag}: for the 27 species in dissolved placeholders, order "
              "recall = family recall (ancestors)", len(filled) == 27
              and np.array_equal(anc[2][..., filled], anc[1][..., filled]))
        # summed reading for draw 0, k = 5 by hand from the scores
        S_, P_ = S._scores(cfg, spec, j2, X, 0, 5, route=rt)
        lp = S.species_log_probabilities(cfg, S_, 5)
        p = np.exp(lp)
        dr = j2.draws[0]
        ok = True
        for i, r in enumerate(("order", "family", "genus")):
            tot = np.stack([p[:, tx[i] == t].sum(1)
                            for t in range(tx[i].max() + 1)], 1)
            pred = tot.argmax(1)
            hit = (pred == tx[i][dr["q_true"]]).astype(int)
            want = M.hit_recall(hit, dr["q_true"], dr["q_dep"], 69)
            ok &= np.array_equal(got[r]["summed"]["species_balanced"][0, 1],
                                 want)
        check(f"{tag}: summed reading by hand (draw 0, k = 5)", ok)
        check(f"{tag}: both weightings, areas per draw, means", all(
            set(got[r][x]) >= {"species_crop", "areas_balanced",
                               "areas_crop", "mean_balanced"}
            and np.shape(got[r][x]["areas_balanced"]) == (2,)
            for r in got for x in got[r]))


def test_world_record(spec, run, job, rt, root, tmp):
    vec = S.Vectors(spec, run)
    folder = os.path.join(tmp, "tree_record", "fake")
    cfg = cfg_of(rule={"name": "prototype", "T": 0.007}, route="tree")
    reads = []

    def spy(c, j):
        reads.append(c)
        return vec(c, j)
    check("run_trial: the tree route without its tree refused before "
          "anything is read", raises(lambda: S.run_trial(
              cfg, "search", spec, job, spy, folder, {}), S.SearchError,
              "needs the tree") and not reads
          and not os.path.exists(folder))
    rec, reused = S.run_trial(cfg, "search", spec, job, vec, folder,
                              {"commit": "test"}, "cpu", rt)
    again, reused2 = S.run_trial(cfg, "search", spec, job, vec, folder,
                                 {"commit": "test"}, "cpu", rt)
    check("a tree trial recorded with its T, then reused", not reused
          and reused2 and again["trial"] == rec["trial"] == 0
          and rec["config"]["rule"] == {"name": "prototype", "T": 0.007}
          and rec["config_id"] == S.config_id(cfg))
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_search"))
    import importlib
    R = importlib.import_module("run")
    run2 = dict(run, out=os.path.join(tmp, "entry_tree"))
    rp = os.path.join(tmp, "run_tree.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(run2, fh)
    cp = os.path.join(tmp, "tree_cfg.json")
    with open(cp, "w") as fh:
        json.dump(cfg_of(rule={"name": "prototype", "T": 0.7},
                         route="tree"), fh)
    real_gs = R.git_state
    R.git_state = lambda r: {"commit": "abc", "dirty": False, "status": [],
                             "diff": None}
    try:
        out = io.StringIO()
        with redirect_stdout(out):
            R.main(["--run", rp, "--config", cp])
        recs = S.read_records(os.path.join(run2["out"], "fake"))
        check("run.py scores a tree-route configuration (the tree read and "
              "pinned)", len(recs) == 1 and recs[0]["config"]["route"]
              == "tree" and "tree_manifest_sha256" in recs[0][
                  "provenance"]["inputs_sha256"])
    finally:
        R.git_state = real_gs


# ------------------------------------------------------------------- 9 GPU
def test_gpu(tmp):
    print("9 GPU (cuda:0, deterministic mode)")
    if not torch.cuda.is_available():
        print("  SKIP  no GPU here")
        return
    K.deterministic()
    rng = np.random.default_rng(11)
    paths = scheme_paths()
    rt = K.RouteTree(paths, ROOT_ID)
    C = len(paths)
    y = np.repeat(np.arange(C), 5)
    centres = rng.normal(size=(C, 16))
    R = centres[y] + 0.5 * rng.normal(size=(len(y), 16))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    Q = centres[rng.integers(0, C, 40)] + 0.5 * rng.normal(size=(40, 16))
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    rules = {"prototype": ({"name": "prototype", "T": 0.07}, 1e-4),
             "probe": ({"name": "probe", "C": 1.0}, None),
             "mlp": ({"name": "mlp", "width_fraction": 0.25, "alpha": 1e-4},
                     None),
             "knn": ({"name": "knn", "T": 0.07}, 1e-4)}
    for name, (rule, tol) in rules.items():
        def run(dev):
            return K.tree_log_scores(rt, lambda node, ref, lab, q, n, pr:
                                     K.node_log_probabilities(
                                         name, rule, ref, lab, q, n, pr, 5,
                                         K.mlp_seed(12345, "j", 0, 5, node),
                                         dev), R, y, Q)
        try:
            a, b, c = run("cuda:0"), run("cuda:0"), run("cpu")
            same = np.array_equal(a, b)
            fin = np.isfinite(c)
            near = ((np.abs(a[fin] - c[fin]) <= tol).all() if tol
                    else (a.argmax(1) == c.argmax(1)).all())
            err = ""
        except RuntimeError as e:      # an op with no deterministic version
            same = near = False
            err = str(e)[:100]
        check(f"tree route, {name}: runs, identical twice, agrees with the "
              "CPU", same and near, err)


def main():
    tmp = tempfile.mkdtemp(prefix="search_tree_")
    try:
        guarded("1 spec", lambda: test_spec(tmp))
        guarded("2 route tree", test_route_tree)
        guarded("3 node rules", test_node_rules)
        guarded("4 product", test_product)
        guarded("5 ties", test_ties)
        guarded("6 probabilities", test_probabilities)
        guarded("7 rank recall", test_rank_recall)
        guarded("8 world", lambda: test_world(tmp))
        guarded("9 GPU", lambda: test_gpu(tmp))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
