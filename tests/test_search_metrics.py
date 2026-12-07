#!/usr/bin/env python3
"""Checks of the v3 scoring (evaluate/metrics.py, "v3 scoring"; schedule
WP25, code part 4; project doc "WP25 config decisions", decisions 1, 5, 6),
on made-up numbers with known answers.

  1  area         weights recomputed from the ks equal the committed spec's;
                  sum to 1; a constant curve scores itself; by hand; refusals
  2  recall       balanced by deployment and per crop, by hand (one species
                  with query deployments of 2 and 300 crops); a deployment
                  shared by two species counts within each; top 3 by hand; a
                  class with no queries; refusals
  3  macro        a perfect classifier scores 1, a one-class classifier 1/C,
                  both weightings; missing classes refused unless allowed
  4  one config   everything decision 5 stores, by hand on two draws and two
                  ks; refusals
  5  tie rule     2 SE of the paired differences, SD with n - 1 (cases either
                  side of each boundary); identical tied, a constant shortfall
                  not; the winner the highest mean, equal means the earliest;
                  a repeated configuration counted once, and refused if its
                  areas differ; the best three and those tied with the third

    python tests/test_search_metrics.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import metrics as M  # noqa: E402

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


def close(a, b, tol=1e-12):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0,
                                                   equal_nan=True))


# ----------------------------------------------------------------- 1 area
def test_area():
    print("1 area")
    spec = yaml.safe_load(open(os.path.join(
        ROOT, "experiments", "v3_search", "spec.yaml"), encoding="utf-8"))
    ks = spec["score"]["ks"]
    w = M.area_weights(ks)
    check("weights recomputed = the committed spec's (4 places)",
          ks == [1, 5, 20, 50] and np.round(w, 4).tolist()
          == spec["score"]["area"]["weights"], str(np.round(w, 4)))
    check("they sum to 1", abs(w.sum() - 1) < 1e-15)
    check("a constant curve scores itself", close(M.area([0.4] * 4, ks), 0.4))
    r = np.array([0.2, 0.5, 0.7, 0.8])
    hand = (np.log(5) * (0.2 + 0.5) / 2 + np.log(4) * (0.5 + 0.7) / 2
            + np.log(2.5) * (0.7 + 0.8) / 2) / np.log(50)
    check("trapezoid on ln k / ln 50, by hand", close(M.area(r, ks), hand))
    check("rows of curves at once", close(M.area(np.vstack([r, r * 0 + 1]),
                                                 ks), [hand, 1.0]))
    check("refused: unsorted, repeated, below 1, one k, wrong length",
          raises(lambda: M.area_weights([5, 1]), M.MetricsError)
          and raises(lambda: M.area_weights([1, 1, 5]), M.MetricsError)
          and raises(lambda: M.area_weights([0.5, 5]), M.MetricsError)
          and raises(lambda: M.area_weights([5]), M.MetricsError)
          and raises(lambda: M.area(r[:3], ks), M.MetricsError))


# --------------------------------------------------------------- 2 recall
def world():
    """Five classes. Species 0: deployment A, 2 queries, both right;
    deployment B, 300 queries, 30 right. Species 1: deployment A again
    (shared), 4 queries, 1 right; deployment C, 6 queries, 6 right. Species
    2-4: no queries. Top 3: a right query [true, 3, 4]; a wrong one of
    species 0 [3, 4, 2] (never right); of species 1 [3, 1, 4] (right second)."""
    rows, true, dep = [], [], []
    for sp, d, n, k in [(0, "A", 2, 2), (0, "B", 300, 30), (1, "A", 4, 1),
                        (1, "C", 6, 6)]:
        for i in range(n):
            if i < k:
                rows.append([sp, 3, 4])
            else:
                rows.append([3, 4, 2] if sp == 0 else [3, 1, 4])
            true.append(sp)
            dep.append(d)
    return np.array(rows), np.array(true), np.array(dep)


def test_recall():
    print("2 recall")
    ranked, true, dep = world()
    nan = [np.nan] * 3
    b = M.species_recall(ranked, true, dep, 5)
    c = M.species_recall(ranked, true, dep, 5, weighting="crop")
    check("balanced by deployment, by hand: (1 + 0.1) / 2 and (0.25 + 1) / 2",
          close(b, [0.55, 0.625] + nan))
    check("per crop, by hand: 32 / 302 and 7 / 10",
          close(c, [32 / 302, 0.7] + nan))
    check("a shared deployment counts within each species",
          close(M.species_recall(ranked[true == 1], true[true == 1],
                                 dep[true == 1], 5), [np.nan, 0.625] + nan))
    t3 = M.species_recall(ranked, true, dep, 5, top=3)
    check("top 3 by hand: species 1 right in every query, species 0 as top 1",
          close(t3, [0.55, 1.0] + nan))
    later = ranked.copy()
    later[:, 1:] = 0
    check("top 1 reads only the first column", close(
        M.species_recall(later, true, dep, 5), b))
    check("refused: lengths, classes, weighting, too few columns, empty",
          raises(lambda: M.species_recall(ranked, true[:-1], dep, 5),
                 M.MetricsError)
          and raises(lambda: M.species_recall(ranked, true + 4, dep, 5),
                     M.MetricsError)
          and raises(lambda: M.species_recall(ranked, true.astype(float),
                                              dep, 5), M.MetricsError)
          and raises(lambda: M.species_recall(ranked, true, dep, 5,
                                              weighting="video"),
                     M.MetricsError)
          and raises(lambda: M.species_recall(ranked[:, :1], true, dep, 5,
                                              top=3), M.MetricsError)
          and raises(lambda: M.species_recall(ranked[:0], true[:0], dep[:0],
                                              5), M.MetricsError))
    check("ranked classes outside the classes refused", raises(
        lambda: M.species_recall(ranked, true, dep, 3), M.MetricsError,
        "ranked"))


# ---------------------------------------------------------------- 3 macro
def test_macro():
    print("3 macro")
    rng = np.random.default_rng(0)
    true = rng.integers(0, 5, 200)
    dep = rng.integers(0, 7, 200).astype(str)
    true[:5] = np.arange(5)                     # every class has queries
    perfect = np.stack([true, (true + 1) % 5, (true + 2) % 5], 1)
    one = np.zeros_like(perfect)
    one[:, 1], one[:, 2] = 1, 2
    for wt in ("deployment", "crop"):
        check(f"{wt}: perfect 1, one class 1/5", close(
            M.macro_recall(M.species_recall(perfect, true, dep, 5,
                                            weighting=wt)), 1.0)
              and close(M.macro_recall(M.species_recall(one, true, dep, 5,
                                                        weighting=wt)), 0.2))
    check("every class counts equally", close(
        M.macro_recall([1.0, 0.0, 0.5]), 0.5))
    check("a class without queries refused, unless allowed",
          raises(lambda: M.macro_recall([1.0, np.nan]), M.MetricsError)
          and close(M.macro_recall([1.0, np.nan, 0.0], allow_missing=True),
                    0.5)
          and raises(lambda: M.macro_recall([np.nan], allow_missing=True),
                     M.MetricsError))


# ----------------------------------------------------------- 4 one config
def config_world():
    """Four classes, all with queries. Species 0: deployment A, 2 queries,
    both right; B, 300 queries, 30 right; a wrong query's top 3 never holds
    it. Species 1-3: one deployment each, 5 queries, all right."""
    rows, true, dep = [], [], []
    for sp, d, n, k in [(0, "A", 2, 2), (0, "B", 300, 30), (1, "D", 5, 5),
                        (2, "E", 5, 5), (3, "F", 5, 5)]:
        for i in range(n):
            rows.append([sp, (sp + 1) % 4, (sp + 2) % 4] if i < k
                        else [1, 2, 3])
            true.append(sp)
            dep.append(d)
    return np.array(rows), np.array(true), np.array(dep)


def test_configuration():
    print("4 one configuration")
    ranked, true, dep = config_world()
    r0 = (ranked, true, dep)
    perfect = (np.stack([true, (true + 1) % 4, (true + 2) % 4], 1), true, dep)
    ks = [1, 5]
    res = {(0, 1): r0, (0, 5): perfect, (1, 1): perfect, (1, 5): perfect}
    out = M.score_configuration(res, ks, 2, 4)
    sb0 = [0.55, 1, 1, 1]                      # by hand
    sc0 = [32 / 302, 1, 1, 1]
    check("species recall in place, by hand", close(
        out["species_balanced"][0, 0], sb0)
          and close(out["species_crop"][0, 0], sc0)
          and close(out["species_balanced"][1], np.ones((2, 4))))
    m0, c0 = np.mean(sb0), np.mean(sc0)
    check("macro recall per draw and k", close(
        out["macro_balanced"], [[m0, 1], [1, 1]])
          and close(out["macro_crop"], [[c0, 1], [1, 1]]))
    a0 = (m0 + 1) / 2            # two ks: equal weights
    check("areas per draw, both weightings", close(
        out["areas_balanced"], [a0, 1.0])
          and close(out["areas_crop"], [(c0 + 1) / 2, 1.0]))
    check("mean and SD (n - 1)", close(out["mean_balanced"], (a0 + 1) / 2)
          and close(out["sd_balanced"], abs(1 - a0) / np.sqrt(2))
          and close(out["sd_crop"], abs(1 - (c0 + 1) / 2) / np.sqrt(2)))
    check("top-3 macro recall, balanced by deployment (by hand; per crop "
          "would differ)", close(out["top3_balanced"], [[m0, 1], [1, 1]])
          and not close(m0, c0, 1e-3))
    check("a missing (draw, k) refused", raises(
        lambda: M.score_configuration({(0, 1): r0}, ks, 2, 4),
        M.MetricsError))
    check("an extra (draw, k) refused", raises(
        lambda: M.score_configuration({**res, (2, 1): r0}, ks, 2, 4),
        M.MetricsError))


# ------------------------------------------------------------- 5 tie rule
def pattern(mean):
    """Ten paired differences with the given mean and SD (n - 1) of
    sqrt(10/9), so SE = 1/3 exactly (and SD with n would be 1)."""
    return mean + np.array([1.0, -1.0] * 5)


def test_ties():
    print("5 tie rule")
    best = np.linspace(0.50, 0.59, 10)
    for m, want, why in [(0.65, True, "1.95 SE"), (0.70, False, "2.1 SE"),
                         (0.72, False, "2.16 SE: 2.26 would tie")]:
        check(f"mean difference at {why}: tied = {want}",
              M.paired_tie(best, best - pattern(m)) is want)
    check("SD with n - 1: 1.95 SE ties (with n it would be 2.06, not)",
          M.paired_tie(best, best - pattern(0.65)))
    check("identical in every draw: tied", M.paired_tie(best, best.copy()))
    check("a constant shortfall: not tied",
          not M.paired_tie(best, best - 0.001))
    check("refused: unpaired or one draw",
          raises(lambda: M.paired_tie(best, best[:9]), M.MetricsError)
          and raises(lambda: M.paired_tie(best[:1], best[:1]),
                     M.MetricsError))

    def trial(order, cid, areas):
        return {"order": order, "id": cid, "areas": list(areas)}
    a = best
    trials = [
        trial(0, "a", a),
        trial(1, "b", a - pattern(0.65) * 0.01),      # tied (1.95 SE)
        trial(2, "c", a - pattern(0.70) * 0.01),      # not tied (2.1 SE)
        trial(3, "d", a + 0.02),                      # the winner
        trial(4, "a", a),                             # a repeat of trial 0
        trial(5, "e", a + 0.02 - pattern(0.5) * 0.01),  # tied with d
    ]
    win, tied = M.select(trials)
    check("winner: the highest mean", win["order"] == 3, str(win["order"]))
    check("ties with the winner by the paired rule", [t["order"] for t in
                                                      tied] == [5])
    kept, tied3 = M.best_n(trials, 3)
    check("best three by mean; a repeat counted once (earliest kept)",
          [t["order"] for t in kept] == [3, 5, 0], str([t["order"] for t in
                                                        kept]))
    check("tied with the third: reported", [t["order"] for t in tied3]
          == [1], str([t["order"] for t in tied3]))
    shuffled = trials[::-1]
    check("input order plays no part", M.select(shuffled)[0]["order"] == 3
          and [t["order"] for t in M.best_n(shuffled, 3)[0]] == [3, 5, 0])
    eq = [trial(7, "x", a[::-1]), trial(6, "y", a)]
    check("equal means: the earliest trial", M.select(eq)[0]["order"] == 6
          and float(np.mean(a)) == float(np.mean(a[::-1])))
    check("a repeat with different areas refused", raises(
        lambda: M.select([trial(0, "a", a), trial(1, "a", a + 1e-9)]),
        M.MetricsError, "different areas")
          and raises(lambda: M.select([trial(1, "a", a + 1e-9),
                                       trial(0, "a", a)]), M.MetricsError,
                     "different areas"))
    check("refused: wrong number of draws, non-finite, too few configs",
          raises(lambda: M.select([trial(0, "a", a[:9])]), M.MetricsError)
          and raises(lambda: M.select([trial(0, "a", [np.nan] * 10)]),
                     M.MetricsError)
          and raises(lambda: M.best_n(trials[:2], 3), M.MetricsError))


def main():
    test_area()
    test_recall()
    test_macro()
    test_configuration()
    test_ties()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
