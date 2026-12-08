"""Scoring. WP8 (below, unchanged): macro recall at each taxonomic level,
constrained and unconstrained. v3 (schedule WP25; the section "v3 scoring"
further down): the search's score, area and tie rule.

WP8: macro recall at each taxonomic level, constrained and unconstrained.

Every level is read off ONE classifier over species (decided 5 October
2026): the predicted label at a level is that level's ancestor of the
best-scoring candidate species. A deployed classifier works at species, so
this is how its genus and family calls would actually arise. No pooled genus
or family prototypes.

  level    constrained (parent known)              unconstrained
  species  candidates = species of the query's     all evaluable species
           genus
  genus    candidates = species of the query's     all evaluable species,
           family; answer = genus of the best      answer = genus of the best
  family   candidates = species of the query's     all evaluable species,
           order; answer = family of the best      answer = family of the best

A constrained task is only scored for queries whose parent holds at least two
children among the evaluable species (a genus with two species, a family
with two genera, an order with two families) -- otherwise it is trivial.
Queries whose lineage lacks the rank are left out of that level's tasks.

Macro recall = mean over the true classes AT THAT LEVEL of per-class recall.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

LEVELS = [("species", "genus"), ("genus", "family"), ("family", "order")]


class Taxonomy:
    """Lineage lookups for the evaluable species of one pool."""

    def __init__(self, species, lineage):
        """species: ordered list; lineage: species -> {genus, family, order}"""
        self.species = list(species)
        self.lin = {s: {"species": s, **lineage[s]} for s in self.species}
        self.idx = {s: i for i, s in enumerate(self.species)}
        # children per parent, counted over evaluable species only
        self.kids = {}
        for lv, parent in LEVELS:
            k = defaultdict(set)
            for s in self.species:
                if self.lin[s][lv] and self.lin[s][parent]:
                    k[self.lin[s][parent]].add(self.lin[s][lv])
            self.kids[lv] = k

    def label_array(self, level):
        return np.array([self.lin[s][level] for s in self.species],
                        dtype=object)


def macro(true, pred):
    per = defaultdict(list)
    for t, p in zip(true, pred):
        per[t].append(t == p)
    if not per:
        return float("nan"), 0
    return float(np.mean([np.mean(v) for v in per.values()])), len(per)


def score_all(scores, query_species, tax):
    """scores [nq, n_species]; query_species: list of species names.
    -> list of dicts: level, mode, macro_recall, n_classes, n_queries"""
    out = []
    best_all = scores.argmax(1)
    for lv, parent in LEVELS:
        lab = tax.label_array(lv)
        par = tax.label_array(parent)
        q_lab = np.array([tax.lin[s][lv] for s in query_species], dtype=object)
        q_par = np.array([tax.lin[s][parent] for s in query_species],
                         dtype=object)
        # unconstrained: best over all species, read at this level
        ok = q_lab != ""
        r, n = macro(q_lab[ok], lab[best_all][ok])
        out.append({"level": lv, "mode": "unconstrained", "macro_recall": r,
                    "n_classes": n, "n_queries": int(ok.sum())})
        # constrained: candidates share the query's parent
        elig = np.array([bool(a) and bool(p) and len(tax.kids[lv][p]) >= 2
                         for a, p in zip(q_lab, q_par)])
        if elig.any():
            s = scores[elig].copy()
            s[par[None, :] != q_par[elig][:, None]] = -np.inf
            r, n = macro(q_lab[elig], lab[s.argmax(1)])
        else:
            r, n = float("nan"), 0
        out.append({"level": lv, "mode": "constrained", "macro_recall": r,
                    "n_classes": n, "n_queries": int(elig.sum())})
    return out


# ============================================================ v3 scoring
# Schedule WP25; project doc "WP25 config decisions", decisions 1, 5 and 6;
# experiments/v3_search/spec.yaml `score` and `ties`.
#
# Classes are indices 0 .. C-1 (ascending AphiaID), as in classify.py's v3
# rules; `ranked` is classify.ranked's output (classes in order, ties already
# broken).


class MetricsError(Exception):
    pass


def area_weights(ks):
    """Weights w with area = sum(w * recall at each k): the trapezoidal rule
    on ln k, divided by ln(k_max / k_min) (spec score.area; at k = 1, 5, 20,
    50: 0.2057, 0.3829, 0.2943, 0.1171)."""
    ks = np.asarray(ks, np.float64)
    if ks.ndim != 1 or len(ks) < 2 or (ks < 1).any() or \
            (np.diff(ks) <= 0).any():
        raise MetricsError(f"ks must be increasing, >= 1, at least two: {ks}")
    x = np.log(ks)
    gap = np.diff(x)
    w = np.zeros(len(ks))
    w[:-1] += gap / 2
    w[1:] += gap / 2
    return w / (x[-1] - x[0])


def area(values, ks):
    """Area for recall values by k (last axis in the order of ks)."""
    v = np.asarray(values, np.float64)
    if v.shape[-1] != len(ks):
        raise MetricsError(f"{v.shape[-1]} values for {len(ks)} ks")
    return v @ area_weights(ks)


def species_recall(ranked, true, deployment, C, top=1,
                   weighting="deployment"):
    """Recall of each class at top `top` -> float64 [C], NaN for a class
    with no queries.

    weighting "deployment" (the score; decision 1): within a class, recall in
    each of its query deployments (its correct queries there over its
    queries there), averaged with equal weight over those deployments.
    "crop": correct queries over queries (stored, never used to choose)."""
    ranked = np.asarray(ranked)
    true = np.asarray(true)
    dep = np.asarray(deployment)
    if ranked.ndim != 2 or ranked.shape[1] < top or top < 1:
        raise MetricsError(f"ranked {ranked.shape} cannot give top {top}")
    if not (len(ranked) == len(true) == len(dep)) or len(true) == 0:
        raise MetricsError("ranked, true and deployment differ in length")
    if not np.issubdtype(true.dtype, np.integer) or true.min() < 0 or \
            true.max() >= C:
        raise MetricsError(f"true classes must be integers in 0..{C - 1}")
    if ranked[:, :top].min() < 0 or ranked[:, :top].max() >= C:
        raise MetricsError(f"ranked classes outside 0..{C - 1}")
    if weighting not in ("deployment", "crop"):
        raise MetricsError(f"weighting {weighting!r}")
    hit = (ranked[:, :top] == true[:, None]).any(1).astype(np.float64)
    return _class_recall(hit, true, dep, C, weighting)


def _class_recall(hit, true, dep, C, weighting):
    """Per class: the mean of `hit` over its queries, balanced by deployment
    or per crop (species_recall's aggregation, shared with hit_recall)."""
    n = np.bincount(true, minlength=C).astype(np.float64)
    out = np.full(C, np.nan)
    if weighting == "crop":
        h = np.bincount(true, weights=hit, minlength=C)
        has = n > 0
        out[has] = h[has] / n[has]
        return out
    _, d = np.unique(dep, return_inverse=True)
    pair = true.astype(np.int64) * (d.max() + 1) + d
    upair, inv = np.unique(pair, return_inverse=True)
    rec = (np.bincount(inv, weights=hit) / np.bincount(inv))
    cls = upair // (d.max() + 1)
    sums = np.bincount(cls, weights=rec, minlength=C)
    cnt = np.bincount(cls, minlength=C)
    has = cnt > 0
    out[has] = sums[has] / cnt[has]
    return out


def macro_recall(per_class, allow_missing=False):
    """Mean over classes (every class counts equally). A class with no
    queries (NaN) is refused unless allow_missing (the additional scores,
    where the scored species vary by k)."""
    r = np.asarray(per_class, np.float64)
    miss = np.isnan(r)
    if miss.all() or (miss.any() and not allow_missing):
        raise MetricsError(f"{int(miss.sum())} classes without queries")
    return float(r[~miss].mean())


def score_configuration(results, ks, n_draws, C):
    """Everything decision 5 stores for one configuration.

    results[(draw, k)] = (ranked [nq, >= 3], true [nq], deployment [nq]),
    for draws 0 .. n_draws-1 and every k. ->
      species_balanced, species_crop   [draws, ks, C]
      macro_balanced, macro_crop       [draws, ks]
      top3_balanced                    [draws, ks]  (macro, top 3)
      areas_balanced, areas_crop       [draws]
      mean_/sd_balanced, mean_/sd_crop (SD over draws, n - 1)"""
    need = {(d, k) for d in range(n_draws) for k in ks}
    if set(results) != need:
        raise MetricsError("results must hold exactly every (draw, k)")
    shape = (n_draws, len(ks))
    sb = np.empty(shape + (C,))
    sc = np.empty(shape + (C,))
    t3 = np.empty(shape)
    for d in range(n_draws):
        for j, k in enumerate(ks):
            ranked, true, dep = results[(d, k)]
            sb[d, j] = species_recall(ranked, true, dep, C, 1, "deployment")
            sc[d, j] = species_recall(ranked, true, dep, C, 1, "crop")
            t3[d, j] = macro_recall(species_recall(ranked, true, dep, C, 3,
                                                   "deployment"))
    mb = np.array([[macro_recall(sb[d, j]) for j in range(len(ks))]
                   for d in range(n_draws)])
    mc = np.array([[macro_recall(sc[d, j]) for j in range(len(ks))]
                   for d in range(n_draws)])
    ab, ac = area(mb, ks), area(mc, ks)
    return {"species_balanced": sb, "species_crop": sc,
            "macro_balanced": mb, "macro_crop": mc, "top3_balanced": t3,
            "areas_balanced": ab, "areas_crop": ac,
            "mean_balanced": float(ab.mean()),
            "sd_balanced": float(ab.std(ddof=1)),
            "mean_crop": float(ac.mean()), "sd_crop": float(ac.std(ddof=1))}


def paired_tie(best, other, threshold_se=2.0):
    """Decision 6: d = best - other per draw; tied if mean(d) < threshold_se
    * SD(d) / sqrt(n), SD with n - 1; identical in every draw is tied."""
    b = np.asarray(best, np.float64)
    o = np.asarray(other, np.float64)
    if b.shape != o.shape or b.ndim != 1 or len(b) < 2:
        raise MetricsError("per-draw areas must be paired, at least two")
    d = b - o
    if (d == 0).all():
        return True
    se = d.std(ddof=1) / np.sqrt(len(d))
    return bool(d.mean() < threshold_se * se)


def best_n(trials, n=1, n_draws=10, threshold_se=2.0):
    """Decision 6 on a list of scored trials, each a dict with `id` (the
    configuration id), `order` (trial number: the earlier wins equal means)
    and `areas` (the n_draws balanced areas). A configuration scored more
    than once counts once (its earliest trial), and its areas must be
    identical each time (exact reruns, decision 4d).

    -> (kept, tied): the n best by mean area (equal means: lower order),
    and the others tied with the n-th by the paired rule (reported, never
    carried). n = 1: the winner and its ties; n = 3: step 2's readouts, or
    the three backbones."""
    first = {}
    for t in trials:
        a = np.asarray(t["areas"], np.float64)
        if a.shape != (n_draws,) or not np.isfinite(a).all():
            raise MetricsError(f"trial {t['order']}: areas {a.shape}, "
                               f"need {n_draws} finite")
        f = first.get(t["id"])
        if f is None or t["order"] < f["order"]:
            if f is not None and not np.array_equal(a, f["_a"]):
                raise MetricsError(f"configuration {t['id']} scored twice "
                                   "with different areas")
            first[t["id"]] = {**t, "_a": a}
        elif not np.array_equal(a, f["_a"]):
            raise MetricsError(f"configuration {t['id']} scored twice with "
                               "different areas")
    distinct = sorted(first.values(), key=lambda t: (-t["_a"].mean(),
                                                     t["order"]))
    if len(distinct) < n:
        raise MetricsError(f"{len(distinct)} distinct configurations, "
                           f"need {n}")
    kept = distinct[:n]
    last = kept[-1]["_a"]
    tied = [t for t in distinct[n:] if paired_tie(last, t["_a"],
                                                  threshold_se)]

    def clean(ts):
        return [{k: v for k, v in t.items() if k != "_a"} for t in ts]
    return clean(kept), clean(tied)


def select(trials, n_draws=10, threshold_se=2.0):
    """The winner (highest mean balanced area; equal means: earliest trial)
    and the configurations tied with it. -> (winner, tied)."""
    kept, tied = best_n(trials, 1, n_draws, threshold_se)
    return kept[0], tied


# ========================================================== v3 rank recall
# Schedule WP25b; project doc "WP25 config decisions", decision 9d and the
# averaging settled with Mario on 8 December 2026 (code part 2): genus,
# family and order recall for the winners, on both routes, read two ways:
#
#   summed     the taxon with the most probability in total (the sum of its
#              species' probabilities; Deng et al. 2012): the one reported
#   ancestors  the predicted species' taxon (mistake severity as Bertinetto
#              et al. 2020): the supplement
#
# and averaged over the species, as the score: each query right or wrong at
# the rank, balanced by deployment within its species (decision 1), then
# the mean over species (per crop stored too). Under this weighting the
# summed reading is the call that maximises expected recall at the rank
# (each taxon weighs as much as its species), which is why the two go
# together.


def hit_recall(hit, true, deployment, C, weighting="deployment"):
    """Per class: the mean of `hit` (one 0/1 value per query) over the
    class's queries, balanced by deployment or per crop, as species_recall
    -> float64 [C], NaN for a class with no queries."""
    hit = np.asarray(hit)
    true = np.asarray(true)
    dep = np.asarray(deployment)
    if hit.ndim != 1 or not (len(hit) == len(true) == len(dep)) or \
            len(true) == 0:
        raise MetricsError("hit, true and deployment differ in length")
    if not np.isin(hit, (0, 1)).all():
        raise MetricsError("hits must be 0 or 1")
    if not np.issubdtype(true.dtype, np.integer) or true.min() < 0 or \
            true.max() >= C:
        raise MetricsError(f"true classes must be integers in 0..{C - 1}")
    if weighting not in ("deployment", "crop"):
        raise MetricsError(f"weighting {weighting!r}")
    return _class_recall(hit.astype(np.float64), true, dep, C, weighting)


def rank_predictions(log_p, ranked, taxon):
    """The predicted taxon at one rank for every query, read both ways.

    log_p [q, C]: species log-probabilities (minus infinity allowed);
    ranked [q, C]: every class in order, ties broken (classify.ranked);
    taxon int [C]: each class's taxon at the rank.
    -> (summed, ancestors), int [q] each. summed: the taxon whose species
    hold the most probability in total; exact ties go to the taxon whose
    best species comes first in `ranked`, so the species tie rule (4d, 9d)
    decides. ancestors: the taxon of ranked[:, 0]."""
    lp = np.asarray(log_p, np.float64)
    r = np.asarray(ranked)
    tx = np.asarray(taxon)
    q, C = lp.shape if lp.ndim == 2 else (0, 0)
    if lp.ndim != 2 or r.shape != lp.shape or tx.shape != (C,) or q == 0:
        raise MetricsError("log_p, ranked and taxon differ in shape")
    if np.isnan(lp).any() or (lp == np.inf).any():
        raise MetricsError("log-probabilities NaN or +inf")
    if not (np.sort(r, 1) == np.arange(C)).all():
        raise MetricsError("ranked must hold every class once per query")
    n_taxa = int(tx.max()) + 1
    if tx.min() < 0 or set(tx.tolist()) != set(range(n_taxa)):
        raise MetricsError("taxa must be 0 .. n-1, each holding a class")
    member = np.eye(n_taxa)[tx]                       # [C, taxa]
    total = np.exp(lp) @ member                       # [q, taxa]
    pos = np.empty_like(r)
    np.put_along_axis(pos, r, np.arange(C)[None, :].repeat(q, 0), 1)
    first = np.full((q, n_taxa), C)
    for t in range(n_taxa):
        first[:, t] = pos[:, tx == t].min(1)
    best = total.max(1, keepdims=True)
    key = np.where(total == best, first, C + 1)
    return key.argmin(1), tx[r[:, 0]]


def score_hits(results, ks, n_draws, C):
    """Recall from hits, every draw and k, as score_configuration does for
    species (decision 5's form, without top-3).

    results[(draw, k)] = (hit [nq], true [nq], deployment [nq]) ->
      species_balanced, species_crop   [draws, ks, C]
      macro_balanced, macro_crop       [draws, ks]
      areas_balanced, areas_crop       [draws]
      mean_/sd_balanced, mean_/sd_crop (SD over draws, n - 1)"""
    need = {(d, k) for d in range(n_draws) for k in ks}
    if set(results) != need:
        raise MetricsError("results must hold exactly every (draw, k)")
    shape = (n_draws, len(ks))
    sb = np.empty(shape + (C,))
    sc = np.empty(shape + (C,))
    for d in range(n_draws):
        for j, k in enumerate(ks):
            hit, true, dep = results[(d, k)]
            sb[d, j] = hit_recall(hit, true, dep, C, "deployment")
            sc[d, j] = hit_recall(hit, true, dep, C, "crop")
    mb = np.array([[macro_recall(sb[d, j]) for j in range(len(ks))]
                   for d in range(n_draws)])
    mc = np.array([[macro_recall(sc[d, j]) for j in range(len(ks))]
                   for d in range(n_draws)])
    ab, ac = area(mb, ks), area(mc, ks)
    return {"species_balanced": sb, "species_crop": sc,
            "macro_balanced": mb, "macro_crop": mc,
            "areas_balanced": ab, "areas_crop": ac,
            "mean_balanced": float(ab.mean()),
            "sd_balanced": float(ab.std(ddof=1)),
            "mean_crop": float(ac.mean()), "sd_crop": float(ac.std(ddof=1))}
