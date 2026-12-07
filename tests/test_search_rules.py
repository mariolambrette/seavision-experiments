#!/usr/bin/env python3
"""Checks of the v3 classifier rules (evaluate/classify.py, "v3 rules";
schedule WP25, code part 3; project doc "WP25 config decisions", decision 4),
on made-up data with known answers.

  1  prototype     minus squared distance to the class mean, by hand; not
                   WP8's rule (a case where the two disagree); refusals
  2  LDA           scikit-learn with the spec's settings, equal priors even
                   when counts differ; nearest prototype at k = 1; refusals
  3  probe         as near the optimum as scikit-learn's LogisticRegression
                   at C = 0.1, 1, 10, same predictions; row order
  4  MLP           scikit-learn's MLPClassifier reproduced exactly (float64,
                   probe term and zero start off): weights and passes, one
                   batch and three, stopping early and at the limit; zero
                   start keeps the first layer still at the first step; the
                   seed; width refused when not whole
  5  soft k-NN     votes by hand; only the neighbours vote; no overflow at
                   T = 0.007; 1-NN as T falls, majority as T grows; nearest
                   prototype at k = 1
  6  label prop.   the graph by hand; conjugate gradient = direct solve;
                   iterations matter; a crop cut off from every label scores
                   zero and falls to nearest prototype; refusals
  7  text, blend   zero-shot cosines and probabilities by hand; prototype
                   probabilities match the text form at k = 1; each rule's
                   probabilities; the blend by hand; refusals
  8  ties          exact ties by nearest prototype, then lowest index
  9  determinism   every torch rule twice, identical, in deterministic mode
 10  GPU           where there is one: every torch rule on cuda:0 in
                   deterministic mode, identical twice, agreeing with the CPU
                   (skipped without a GPU)

    python tests/test_search_rules.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch  # noqa: E402

from evaluate import classify as K  # noqa: E402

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


def close(a, b, tol=1e-6):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0))


def unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def world(seed, C=4, per=6, d=8, nq=30, spread=0.6):
    """Unit vectors around C class centres: refs (per class), labels,
    queries and their labels."""
    rng = np.random.default_rng(seed)
    centre = rng.normal(size=(C, d))
    y = np.repeat(np.arange(C), per)
    ref = unit(centre[y] + spread * rng.normal(size=(len(y), d)))
    qy = rng.integers(0, C, nq)
    q = unit(centre[qy] + spread * rng.normal(size=(nq, d)))
    return ref.astype(np.float32), y, q.astype(np.float32), qy


def angle(deg):
    r = np.deg2rad(deg)
    return [np.cos(r), np.sin(r)]


# ------------------------------------------------------------ 1 prototype
def test_prototype():
    print("1 prototype")
    ref = np.array([[0, 0], [2, 0], [0, 2], [0, -2], [0, -4]], np.float32)
    y = np.array([0, 0, 1, 2, 2])
    q = np.array([[1, 1], [0, 0]], np.float32)
    check("minus squared distance to the class mean, by hand",
          close(K.nearest_prototype(ref, y, q, 3),
                [[-1, -2, -17], [-1, -4, -9]], 1e-5))
    # unit references: class 0 at +-60 deg (mean (0.5, 0), short), class 1
    # at 50 deg; a query at 20 deg is nearer class 1's mean but closer in
    # angle to class 0's re-normalised mean (WP8's rule)
    ref = np.array([angle(60), angle(-60), angle(50)], np.float32)
    y = np.array([0, 0, 1])
    q = np.array([angle(20)], np.float32)
    v3 = K.nearest_prototype(ref, y, q, 2).argmax(1)[0]
    wp8 = K.prototype_scores(ref, y, q, 2, "cpu").argmax(1)[0]
    check("the class mean, not re-normalised (WP8's rule disagrees here)",
          v3 == 1 and wp8 == 0, f"v3 {v3}, WP8 {wp8}")
    check("a class without references refused", raises(
        lambda: K.nearest_prototype(ref, np.array([0, 0, 0]), q, 2),
        K.ClassifyError, "without references"))
    check("labels outside the classes refused", raises(
        lambda: K.nearest_prototype(ref, np.array([0, 1, 2]), q, 2),
        K.ClassifyError))
    check("non-integer labels refused", raises(
        lambda: K.nearest_prototype(ref, np.array([0.0, 0, 1]), q, 2),
        K.ClassifyError))


# ------------------------------------------------------------------ 2 LDA
def test_lda():
    print("2 LDA")
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    ref, y, q, _ = world(1, C=4, per=8, d=6)
    keep = np.r_[0:8, 8:12, 16:24, 24:27]           # unequal counts 8,4,8,3
    r2, y2 = ref[keep], y[keep]
    want = LinearDiscriminantAnalysis(
        solver="lsqr", shrinkage="auto", priors=np.full(4, 0.25)
    ).fit(r2.astype(np.float64), y2)
    got = K.shrinkage_lda(r2, y2, q, 4)
    check("scikit-learn lsqr, Ledoit-Wolf shrinkage, equal priors",
          close(got, want.decision_function(q.astype(np.float64)), 1e-9))
    default = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"
                                         ).fit(r2.astype(np.float64), y2)
    check("equal priors are not the default (the test can tell)",
          not close(got, default.decision_function(q.astype(np.float64)),
                    1e-3))
    check("probabilities = scikit-learn's predict_proba", close(
        K.probabilities("lda", got),
        want.predict_proba(q.astype(np.float64)), 1e-9))
    one = np.r_[0, 8, 16, 24]
    check("k = 1: nearest prototype", close(
        K.shrinkage_lda(ref[one], y[one], q, 4),
        K.nearest_prototype(ref[one], y[one], q, 4)))
    mix = np.r_[0, 8, 9, 16, 24]
    check("one reference for some classes only: refused", raises(
        lambda: K.shrinkage_lda(ref[mix], y[mix], q, 4), K.ClassifyError))


# ---------------------------------------------------------------- 3 probe
def test_probe():
    print("3 probe")
    from sklearn.linear_model import LogisticRegression
    # Both solvers stop at max |gradient| <= 1e-4, so each is only near the
    # optimum. Reference: scikit-learn converged tightly (tol 1e-12). The
    # probe must be as close to it as scikit-learn's own fit at the spec's
    # settings (within twice its distance, plus 1e-4), with the same
    # predictions.
    for seed, per, d in ((2, 10, 8), (10, 50, 32)):
        ref, y, q, _ = world(seed, C=4, per=per, d=d, spread=0.9)
        x, xq = ref.astype(np.float64), q.astype(np.float64)
        probs = {}
        for c in (0.1, 1.0, 10.0):
            best = LogisticRegression(C=c, tol=1e-12, max_iter=100000
                                      ).fit(x, y).predict_proba(xq)
            sk = LogisticRegression(C=c, tol=1e-4, max_iter=1000
                                    ).fit(x, y).predict_proba(xq)
            got = K.probabilities("probe", K.linear_probe(ref, y, q, 4, c))
            probs[c] = got
            ours = float(np.abs(got - best).max())
            theirs = float(np.abs(sk - best).max())
            check(f"n = {len(y)}, C = {c}: as near the optimum as "
                  f"scikit-learn ({ours:.1e} against {theirs:.1e})",
                  ours <= 2 * theirs + 1e-4
                  and (got.argmax(1) == best.argmax(1)).all())
        check(f"n = {len(y)}: the penalty matters (C = 0.1 against 10)",
              np.abs(probs[0.1] - probs[10.0]).max() > 0.05)
    perm = np.random.default_rng(0).permutation(len(y))
    check("row order plays no part", close(
        K.probabilities("probe", K.linear_probe(ref[perm], y[perm], q, 4, 1)),
        probs[1.0], 1e-4))


# ------------------------------------------------------------------ 4 MLP
def sklearn_rng(seed, d, h, C):
    """MLPClassifier's random draws, in its order (scikit-learn 1.9.1):
    weights then intercept per layer, then one shuffle per pass."""
    rs = np.random.RandomState(seed)
    b1 = np.sqrt(6.0 / (d + h))
    b2 = np.sqrt(6.0 / (h + C))
    init = {"W1": rs.uniform(-b1, b1, (d, h)), "b1": rs.uniform(-b1, b1, h),
            "W2": rs.uniform(-b2, b2, (h, C)), "b2": rs.uniform(-b2, b2, C)}

    def next_perm(n):
        idx = np.arange(n)
        rs.shuffle(idx)
        return idx
    return init, next_perm


def mlp_parity(n_per, h, alpha, tol, max_iter, seed):
    from sklearn.neural_network import MLPClassifier
    ref, y, _, _ = world(3, C=3, per=n_per, d=5, spread=1.2)
    x = ref.astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = MLPClassifier(hidden_layer_sizes=(h,), alpha=alpha, tol=tol,
                           max_iter=max_iter, random_state=seed).fit(x, y)
    init, nxt = sklearn_rng(seed, 5, h, 3)
    P, passes = K._mlp_train(x, y, 3, None, h, alpha, 0, dtype=torch.float64,
                             init=init, next_perm=nxt, probe_term=False,
                             zero_start=False, max_passes=max_iter, tol=tol)
    want = [sk.coefs_[0], sk.intercepts_[0], sk.coefs_[1], sk.intercepts_[1]]
    diff = max(float(np.abs(p.numpy() - w).max()) for p, w in zip(P, want))
    return diff, passes, sk.n_iter_


def test_mlp():
    print("4 MLP")
    diff, passes, n_iter = mlp_parity(20, 7, 1e-4, 1e-4, 200, 7)
    check(f"MLPClassifier reproduced, one batch (max diff {diff:.1e}, "
          f"passes {passes} vs {n_iter})", diff < 1e-9 and passes == n_iter)
    diff, passes, n_iter = mlp_parity(150, 6, 1e-3, 3e-3, 200, 11)
    check(f"three batches (200, 200, 50), stopping early (max diff "
          f"{diff:.1e}, passes {passes} vs {n_iter})",
          diff < 1e-9 and passes == n_iter < 200)
    diff, passes, n_iter = mlp_parity(20, 7, 1e-5, 1e-12, 15, 5)
    check(f"stopping at the pass limit (passes {passes} vs {n_iter})",
          diff < 1e-9 and passes == n_iter == 15)
    ref, y, q, _ = world(4, C=4, per=6, d=8)
    probe = K.probe_fit(ref, y, 4, 1.0)
    (W1a, b1a, W2a, _), _ = K._mlp_train(ref, y, 4, probe, 8, 1e-4, 99,
                                         max_passes=0)
    (W1b, b1b, W2b, _), _ = K._mlp_train(ref, y, 4, probe, 8, 1e-4, 99,
                                         max_passes=1)
    (W1c, _, _, _), _ = K._mlp_train(ref, y, 4, probe, 8, 0.0, 99,
                                     max_passes=1)
    check("zero start: output layer starts at zero",
          float(W2a.abs().max()) == 0.0)
    # the search's own start, from its seed: weights then intercept, each
    # uniform within +-sqrt(6 / (d + width)) (Glorot, as MLPClassifier)
    g = torch.Generator().manual_seed(99)
    bound = np.sqrt(6.0 / (8 + 8))
    w_ind = (torch.rand((8, 8), generator=g, dtype=torch.float64) * 2 - 1
             ) * bound
    b_ind = (torch.rand((8,), generator=g, dtype=torch.float64) * 2 - 1
             ) * bound
    check("first layer from the seed: weights then intercept, Glorot "
          "uniform (rebuilt independently)",
          close(W1a, w_ind, 1e-7) and close(b1a, b_ind, 1e-7)
          and float(W1a.abs().max()) > 0.9 * bound)
    # with the output layer at zero the loss sends no gradient to the first
    # layer: at the first step its intercept stays still, and its weights
    # move only by the penalty (not at all with alpha = 0)
    check("zero start: first step moves the output layer only (weights "
          "by the penalty alone)", torch.equal(b1a, b1b)
          and torch.equal(W1a, W1c) and not torch.equal(W1a, W1b)
          and float(W2b.abs().max()) > 0)
    plain = K.linear_probe(ref, y, q, 4, 1.0)
    out = K.mlp_on_probe(ref, y, q, 4, probe, 1.0, 1e-4, 99)
    check("trained: a correction to the probe, not the probe itself",
          np.isfinite(out).all() and not close(out, plain, 1e-4))
    (W1, c1, W2, c2), _ = K._mlp_train(ref, y, 4, probe, 8, 1e-4, 99)
    qt = torch.as_tensor(q)
    net = (torch.relu(qt @ W1 + c1) @ W2 + c2).numpy()
    check("scores = the probe's logits + the network", close(out - net,
                                                            plain, 1e-5))
    again = K.mlp_on_probe(ref, y, q, 4, probe, 1.0, 1e-4, 99)
    other = K.mlp_on_probe(ref, y, q, 4, probe, 1.0, 1e-4, 100)
    check("same seed identical, other seed different",
          np.array_equal(out, again) and not np.array_equal(out, other))
    quarter = K.mlp_on_probe(ref, y, q, 4, probe, 0.25, 1e-4, 99)
    check("width d/4 differs from d", not close(quarter, out, 1e-6))
    check("width not a whole number refused", raises(
        lambda: K.mlp_on_probe(ref[:, :6], y, q[:, :6], 4,
                               K.probe_fit(ref[:, :6], y, 4, 1.0), 0.25,
                               1e-4, 99), K.ClassifyError, "whole"))
    s = K.mlp_seed(12345, "main-validation", 3, 20)
    ind = int(hashlib.sha256(b"12345|mlp|main-validation|3|20").hexdigest()
              [:16], 16)
    check("seed: first 8 bytes of the sha256, rebuilt independently",
          s == ind and 0 <= s < 2 ** 64)
    check("seed changes with job, draw and k", len({
        s, K.mlp_seed(12345, "main-test", 3, 20),
        K.mlp_seed(12345, "main-validation", 4, 20),
        K.mlp_seed(12345, "main-validation", 3, 50)}) == 4)


# ------------------------------------------------------------- 5 soft k-NN
def test_knn():
    print("5 soft k-NN")
    ref = np.array([angle(a) for a in (0, 10, 30, 90, 170)], np.float32)
    y = np.array([0, 1, 1, 2, 3])
    q = np.array([angle(5), angle(100)], np.float32)
    T = 0.07
    got = K.soft_knn(ref, y, q, 4, T, neighbours=3)
    cos = unit(q) @ unit(ref).T
    want = np.zeros((2, 4))
    for i in range(2):
        nb = np.argsort(-cos[i], kind="stable")[:3]
        for j in nb:
            want[i, y[j]] += np.exp(cos[i, j] / T)
    check("normalised votes by hand (exp(cos / T), 3 neighbours)", close(
        got / got.sum(1, keepdims=True), want / want.sum(1, keepdims=True),
        1e-6))
    check("only the neighbours vote", got[0, 2] == 0 and got[0, 3] == 0
          and got[1, 0] == 0 and (got[1, 1:] > 0).all())
    scaled = ref * np.array([[1], [3], [0.5], [2], [7]], np.float32)
    check("cosine: reference lengths play no part", close(
        K.soft_knn(scaled, y, q * 4, 4, T, neighbours=3), got, 1e-6))
    rf, yf, qf, _ = world(5, C=5, per=6, d=8)
    tiny = K.soft_knn(rf, yf, qf, 5, 0.007)
    nn1 = yf[np.argmax(unit(qf) @ unit(rf).T, 1)]
    check("T = 0.007: finite, and the nearest neighbour's class",
          np.isfinite(tiny).all() and (tiny.argmax(1) == nn1).all())
    big = K.soft_knn(rf, yf, qf, 5, 1e6)
    counts = np.zeros_like(big)
    for i, row in enumerate(np.argsort(-(unit(qf) @ unit(rf).T), 1,
                                       kind="stable")[:, :20]):
        np.add.at(counts[i], yf[row], 1)
    check("large T: a plain count of the 20 neighbours",
          close(big, counts, 1e-4))
    one = np.r_[0, 6, 12, 18, 24]
    for T in (0.007, 0.07, 0.7):
        ok = (K.soft_knn(rf[one], yf[one], qf, 5, T).argmax(1) ==
              K.nearest_prototype(rf[one], yf[one], qf, 5).argmax(1)).all()
        check(f"k = 1, T = {T}: nearest prototype", ok)


# --------------------------------------------------------- 6 label prop.
def graph_by_hand(pool, Kn, gamma):
    x = unit(pool)
    n = len(x)
    W = np.zeros((n, n))
    for i in range(n):
        sim = x[i] @ x.T
        sim[i] = -np.inf
        for j in np.argsort(-sim, kind="stable")[:Kn]:
            W[i, j] = max(sim[j], 0) ** gamma
    W = W + W.T
    deg = W.sum(1)
    dinv = np.where(deg > 0, 1 / np.sqrt(np.where(deg > 0, deg, 1)), 0)
    return dinv[:, None] * W * dinv[None, :]


def test_labelprop():
    print("6 label propagation")
    rng = np.random.default_rng(6)
    pool = unit(rng.normal(size=(12, 5))).astype(np.float32)
    g = K.LabelGraph(pool, 3, 3)
    S = graph_by_hand(pool, 3, 3)
    check("graph by hand: K nearest, max(cos, 0)^3, symmetrised, "
          "D^-1/2 W D^-1/2", close(g.S.numpy(), S, 1e-6))
    check("no self-links", float(g.S.diagonal().abs().max()) == 0.0)
    g1 = K.LabelGraph(pool, 3, 1)
    check("gamma is used", not close(g1.S.numpy(), S, 1e-3))
    refs, y = np.array([0, 4, 8]), np.array([0, 1, 2])
    qn = np.arange(12)
    Y = np.zeros((12, 3))
    Y[refs, y] = 1
    direct = np.linalg.solve(np.eye(12) - 0.99 * S, Y)
    z = g.propagate(refs, y, qn, 3)
    check("20 conjugate-gradient iterations = the direct solve",
          close(z, direct, 1e-3 * np.abs(direct).max()))
    z2 = g.propagate(refs, y, qn, 3, iters=2)
    check("the iteration count is used", not close(z2, direct, 1e-2))
    check("alpha is used", not close(g.propagate(refs, y, qn, 3, alpha=0.5),
                                     direct, 1e-2))
    # two clusters pointing opposite ways: no positive link between them
    a = unit(np.array([[1, 0.1, 0], [1, -0.1, 0], [1, 0, 0.1], [1, 0, -0.1]]))
    pool2 = np.vstack([a, -a]).astype(np.float32)
    g2 = K.LabelGraph(pool2, 4, 3)       # 4th neighbour: the other cluster
    z3 = g2.propagate(np.array([0, 1]), np.array([0, 1]),
                      np.array([2, 5]), 2)
    check("a crop cut off from every label scores zero",
          (z3[1] == 0).all() and (z3[0] > 0).all())
    proto = K.nearest_prototype(pool2[[0, 1]], np.array([0, 1]),
                                pool2[[2, 5]], 2)
    check("its tie falls to nearest prototype", K.ranked(z3, proto)[1, 0]
          == proto[1].argmax())
    check("K >= nodes refused", raises(lambda: K.LabelGraph(pool, 12),
                                       K.ClassifyError))
    check("repeated reference node refused", raises(
        lambda: g.propagate(np.array([0, 0]), np.array([0, 1]), qn, 2),
        K.ClassifyError, "distinct"))
    check("node outside the graph refused", raises(
        lambda: g.propagate(refs, y, np.array([12]), 3), K.ClassifyError))


# ------------------------------------------------------- 7 text and blend
def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def test_text_blend():
    print("7 zero-shot, probabilities, blend")
    q = np.array([[3, 4], [0, 2]], np.float32)
    t = np.array([[1, 0], [0, 5], [-1, -1]], np.float32)
    zs = K.zero_shot(q, t)
    want = unit(q) @ unit(t).T
    check("zero-shot: cosines, both sides normalised", close(zs, want))
    check("zero-shot probabilities: softmax(scale * cos)", close(
        K.probabilities("zeroshot", zs, 100.0), softmax(100 * want)))
    ref, y, qq, _ = world(7, C=4, per=1, d=6)
    proto = K.nearest_prototype(ref, y, qq, 4)
    check("k = 1, unit vectors: prototype probabilities = softmax(scale * "
          "cos)", close(K.probabilities("prototype", proto, 50.0),
                        softmax(50 * (unit(qq) @ unit(ref).T)), 1e-4))
    v = np.array([[3.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    check("k-NN: votes over their total; all zero uniform",
          close(K.probabilities("knn", v), [[0.75, 0.25, 0], [1 / 3] * 3]))
    check("label propagation: negatives clipped, then over the total",
          close(K.probabilities("labelprop", [[2.0, -0.5, 2.0]]),
                [[0.5, 0, 0.5]]))
    check("probe and MLP: softmax", close(
        K.probabilities("mlp", [[1.0, 2.0]]), softmax(np.array([[1.0, 2.0]]))))
    pi = np.array([[0.6, 0.4], [0.1, 0.9]])
    pt = np.array([[0.2, 0.8], [0.5, 0.5]])
    check("blend by hand (w = 0.25)", close(K.blend(pi, pt, 0.25),
                                            [[0.5, 0.5], [0.2, 0.8]]))
    check("w = 0 is the image rule, w = 1 the text",
          close(K.blend(pi, pt, 0), pi) and close(K.blend(pi, pt, 1), pt))
    check("refusals: no scale, weight outside [0, 1], shapes, unknown rule",
          raises(lambda: K.probabilities("zeroshot", zs), K.ClassifyError)
          and raises(lambda: K.probabilities("prototype", proto),
                     K.ClassifyError)
          and raises(lambda: K.blend(pi, pt, 1.5), K.ClassifyError)
          and raises(lambda: K.blend(pi, pt[:1], 0.5), K.ClassifyError)
          and raises(lambda: K.probabilities("svm", v), K.ClassifyError))
    check("non-finite scores refused", raises(
        lambda: K.probabilities("probe", [[np.nan, 1.0]]), K.ClassifyError))


# ---------------------------------------------------------------- 8 ties
def test_ties():
    print("8 ties")
    s = np.array([[1.0, 1.0, 0.0], [2.0, 2.0, 2.0], [0.0, 3.0, 1.0]])
    p = np.array([[0.0, 5.0, 9.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    check("ties by prototype, then lowest index; else by score",
          K.ranked(s, p).tolist() == [[1, 0, 2], [0, 1, 2], [1, 2, 0]])
    check("top n", K.ranked(s, p, top=2).tolist() == [[1, 0], [0, 1], [1, 2]])
    check("NaN refused", raises(lambda: K.ranked([[np.nan, 1.0]],
                                                 [[0.0, 0.0]]),
                                K.ClassifyError))
    check("shapes refused", raises(lambda: K.ranked(s, p[:2]),
                                   K.ClassifyError))


# ---------------------------------------------------------- 9 determinism
def test_determinism():
    print("9 determinism")
    K.deterministic()
    check("deterministic mode on, TF32 off",
          torch.are_deterministic_algorithms_enabled()
          and torch.backends.fp32_precision == "ieee"
          and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8")
    ref, y, q, _ = world(8, C=4, per=6, d=8)
    pool = np.vstack([ref, q])
    probe = K.probe_fit(ref, y, 4, 1.0)
    runs = {
        "prototype": lambda: K.nearest_prototype(ref, y, q, 4),
        "probe": lambda: K.linear_probe(ref, y, q, 4, 1.0),
        "mlp": lambda: K.mlp_on_probe(ref, y, q, 4, probe, 0.25, 1e-4, 3),
        "knn": lambda: K.soft_knn(ref, y, q, 4, 0.07),
        "labelprop": lambda: K.LabelGraph(pool, 5).propagate(
            np.arange(len(ref)), y, np.arange(len(ref), len(pool)), 4),
    }
    for name, fn in runs.items():
        try:
            same = np.array_equal(fn(), fn())
            err = ""
        except RuntimeError as e:      # an op with no deterministic version
            same, err = False, str(e)[:80]
        check(f"{name}: identical twice in deterministic mode", same, err)


# ------------------------------------------------------------------ 10 GPU
def test_gpu():
    print("10 GPU (cuda:0; deterministic mode, set in 9)")
    if not torch.cuda.is_available():
        print("  SKIP  no GPU here")
        return
    dev = "cuda:0"
    ref, y, q, _ = world(8, C=4, per=6, d=8)
    pool = np.vstack([ref, q])
    probe_c = K.probe_fit(ref, y, 4, 1.0)
    probe_g = K.probe_fit(ref, y, 4, 1.0, dev)
    nodes = (np.arange(len(ref)), y, np.arange(len(ref), len(pool)), 4)
    runs = {   # name: (cpu, gpu, how close to the CPU)
        "prototype": (lambda d: K.nearest_prototype(ref, y, q, 4, d), 1e-5),
        "probe": (lambda d: K.linear_probe(ref, y, q, 4, 1.0, d), None),
        "mlp": (lambda d: K.mlp_on_probe(ref, y, q, 4, probe_g if d != "cpu"
                                         else probe_c, 0.25, 1e-4, 3, d),
                None),
        "knn": (lambda d: K.soft_knn(ref, y, q, 4, 0.07, dev=d), 1e-5),
        "labelprop": (lambda d: K.LabelGraph(pool, 5, dev=d).propagate(
            *nodes), 1e-4),
    }
    for name, (fn, tol) in runs.items():
        try:
            a, b, c = fn(dev), fn(dev), fn("cpu")
            same = np.array_equal(a, b)
            near = (close(a, c, tol * max(1, np.abs(c).max())) if tol
                    else (a.argmax(1) == c.argmax(1)).all())
            err = ""
        except RuntimeError as e:      # an op with no deterministic version
            same = near = False
            err = str(e)[:100]
        check(f"{name}: runs, identical twice, agrees with the CPU",
              same and near, err)


def main():
    test_prototype()
    test_lda()
    test_probe()
    test_mlp()
    test_knn()
    test_labelprop()
    test_text_blend()
    test_ties()
    test_determinism()
    test_gpu()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
