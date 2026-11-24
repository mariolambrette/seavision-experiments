#!/usr/bin/env python3
"""WP10 light summary: tidy CSVs for the R figures plus a text report.

READ-ONLY with respect to the WP10 outputs. What it reports was fixed on
14 October 2026, before any WP10 result was read:

  main condition   whole taxon, size-matched, all surveys, k = 20, per_k
                   taxon set, each direction separately
  Figure 1         baseline and cross recall by level, per pair and
                   direction: median over every backbone x readout x
                   geometry (each the median of its 20 draws), band from the
                   lowest to the highest combination; chance shown
  Figure 2         cross - baseline per backbone and level (median over the
                   backbone's readouts and geometries); descriptive only
  Table 1 checks   the gap under each variation against the main gap:
                   unmatched, shared species only, survey E removed,
                   k = 5, k = 50
  Table 2 context  candidate and query counts per cell, leakage margin per
                   backbone, OzFish survey make-up per taxon
  wording          no threshold. A gap is called "clear" only where the
                   20-draw ranges of the two arms do not overlap for most
                   combinations; the share of combinations is reported.

Writes to --out (normally FIG_DATA, which the R figures read):
  wp10_combo.csv               one row per backbone x readout x geometry x
                               cell x k x taxon set: draw medians and ranges
  wp10_leakage.csv             every leakage row, as scored
  wp10_survey_composition.csv  OzFish units per survey for every taxon that
                               is a candidate at k = 20 in an OzFish cell
  wp10_report.txt              the text report (also printed)

    python -m evaluate.wp10_summarise --config configs\\evaluate\\wp10.yaml ^
        --draws D:\\marineai\\classification-experiments\\results\\wp10\\draws ^
        --out D:\\marineai\\classification-experiments\\results\\figure_data
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys

import numpy as np
import pandas as pd

from evaluate import wp10_data as D

MAIN = {"arm": "whole_taxon", "matching": "matched", "variant": "main",
        "taxon_set": "per_k", "k": 20}
CHECKS = [  # (label, changes from MAIN)
    ("unmatched", {"matching": "unmatched"}),
    ("shared species", {"arm": "shared_children"}),
    ("no survey E", {"variant": "exclude_ozfish_survey_E"}),
    ("k = 5", {"k": 5}),
    ("k = 50", {"k": 50}),
]
LEVELS = ["species", "genus", "family", "order"]
KEYS = ["backbone", "readout", "geometry", "cell", "pair", "query_source",
        "reference_source", "level", "arm", "matching", "variant", "k",
        "taxon_set"]
SHORT = {"ozfish": "OzF", "fishwio": "FW", "fathomnet": "FN",
         "yolo-bruv": "YB"}


def direction(q, r):
    return f"{SHORT.get(q, q)}<-{SHORT.get(r, r)}"


def load_scores(score_root, cfg_sha):
    """All results and leakage files, plus a completeness record."""
    res, leak, info = [], [], []
    for bb_dir in sorted(glob.glob(os.path.join(score_root, "*"))):
        if not os.path.isdir(bb_dir):
            continue
        bb = os.path.basename(bb_dir)
        for done_f in sorted(glob.glob(os.path.join(bb_dir, "*.done.json"))):
            done = json.load(open(done_f, encoding="utf-8"))
            g = done["geometry"]
            info.append({"backbone": bb, "geometry": g,
                         "readouts": len(done["readouts"]),
                         "rows": done["rows"],
                         "skipped_cells": len(done["skipped_cells"]),
                         "sha_ok": done["config_sha256"] == cfg_sha,
                         "dirty": done["dirty"],
                         "commit": done["git_commit"][:7]})
            res.append(pd.read_csv(os.path.join(bb_dir,
                                                f"{g}.results.csv.gz"),
                                   dtype={"ratio": float}))
            leak.append(pd.read_csv(os.path.join(bb_dir, f"{g}.leakage.csv")))
    if not res:
        sys.exit(f"no scored geometries under {score_root}")
    return (pd.concat(res, ignore_index=True),
            pd.concat(leak, ignore_index=True), pd.DataFrame(info))


def combos(res):
    """Draw medians and ranges per combination x cell x k x taxon set."""
    r = res.dropna(subset=["cross", "baseline"])
    g = r.groupby(KEYS, sort=False)
    out = g.agg(n_draws=("draw", "nunique"),
                cross=("cross", "median"), cross_min=("cross", "min"),
                cross_max=("cross", "max"),
                baseline=("baseline", "median"),
                baseline_min=("baseline", "min"),
                baseline_max=("baseline", "max"),
                difference=("difference", "median"),
                chance=("chance", "median"),
                n_candidates=("n_candidates", "median"),
                n_queries=("n_queries", "median")).reset_index()
    # the clear-gap rule: the two arms' draw ranges do not overlap
    out["no_overlap"] = ((out.cross_max < out.baseline_min) |
                         (out.cross_min > out.baseline_max))
    out["direction"] = [direction(q, r) for q, r in
                        zip(out.query_source, out.reference_source)]
    return out


def select(c, **kw):
    m = np.ones(len(c), bool)
    for k, v in kw.items():
        m &= (c[k] == v).to_numpy()
    return c[m]


def order_dirs(c):
    """Directions in the config's pair order, each pair's two together."""
    seen = []
    for p, q, r in zip(c.pair, c.query_source, c.reference_source):
        d = direction(q, r)
        if (p, d) not in seen:
            seen.append((p, d))
    pairs = list(dict.fromkeys(p for p, _ in seen))
    return [d for p in pairs for pp, d in seen if pp == p]


def pct(x):
    return "" if pd.isna(x) else f"{100 * x:5.1f}"


def survey_composition(draws, cfg):
    """OzFish units per survey for each taxon that is a candidate at k = 20
    in any OzFish whole-taxon matched main cell, in any draw."""
    man = json.load(open(os.path.join(draws, "manifest.json"),
                         encoding="utf-8"))
    units = pd.read_csv(os.path.join(draws, "units.csv.gz"), dtype=str)
    oz = units[units.source == "ozfish"]
    want = {lv: set() for lv in LEVELS}
    for cid, i in man["cells"].items():
        if "ozfish" not in (i["query_source"], i["reference_source"]):
            continue
        if (i["arm"], i["matching"], i["variant"]) != \
                ("whole_taxon", "matched", "main"):
            continue
        z = np.load(os.path.join(draws, i["file"]), allow_pickle=True)
        live = (z["kt"] >= 20).any(0)
        want[i["level"]].update(str(t) for t in z["taxa"][live])
    rows = []
    for lv in LEVELS:
        sub = oz[oz[lv].isin(want[lv])]
        tab = pd.crosstab(sub[lv], sub["survey"])
        for taxon, r in tab.iterrows():
            n = int(r.sum())
            rows.append({"level": lv, "taxon": taxon, "n_units": n,
                         **{f"share_{s}": round(r[s] / n, 4)
                            for s in tab.columns}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--draws", required=True)
    ap.add_argument("--scores", default=None,
                    help="default: <out_dir>/scores from the config")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = D.load_config(args.config)
    score_root = args.scores or os.path.join(cfg["out_dir"], "scores")
    os.makedirs(args.out, exist_ok=True)

    res, leak, info = load_scores(score_root, cfg["_sha256"])
    c = combos(res)
    c.to_csv(os.path.join(args.out, "wp10_combo.csv"), index=False)
    leak.to_csv(os.path.join(args.out, "wp10_leakage.csv"), index=False)
    comp = survey_composition(args.draws, cfg)
    comp.to_csv(os.path.join(args.out, "wp10_survey_composition.csv"),
                index=False)

    buf = io.StringIO()

    def p(*a):
        print(*a, file=buf)

    # ---- 0. completeness --------------------------------------------------
    p("WP10 SUMMARY  (pre-specified 14 October 2026)")
    p("=" * 78)
    p("0. What was scored")
    for bb, g in info.groupby("backbone"):
        p(f"  {bb:<20} geometries {len(g)}  readouts {g.readouts.iloc[0]}  "
          f"rows {g.rows.sum():>7,}  skipped-cell sets "
          f"{sorted(set(g.skipped_cells))}  commit {sorted(set(g.commit))}")
    bad = info[~info.sha_ok | info.dirty]
    p(f"  config hash matches everywhere: {bool(info.sha_ok.all())}; "
      f"any dirty run: {bool(info.dirty.any())}")
    if len(bad):
        p("  !! problem rows:\n" + bad.to_string(index=False))
    n_combo = c.groupby(["backbone", "readout", "geometry"]).ngroups
    short = c[c.n_draws < cfg["n_draws"]]
    p(f"  backbone x readout x geometry combinations: {n_combo}; "
      f"cell rows with fewer than {cfg['n_draws']} scored draws: "
      f"{len(short)}")

    dirs = order_dirs(c)
    main_c = select(c, **MAIN)

    # ---- 1. Figure 1 data ------------------------------------------------
    p("\n1. Main condition (whole taxon, matched, all surveys, k = 20, "
      "per_k)")
    p("   recall %: median over combinations [lowest-highest];  gap = cross "
      "- baseline;  clear = share of combinations whose draw ranges do not "
      "overlap")
    def rng(col, s):
        return (f"{pct(s[col].median())} "
                f"[{pct(s[col].min()).strip()}-{pct(s[col].max()).strip()}]")
    p(f"   {'direction':<9} {'level':<8} {'baseline':<20} {'cross':<20} "
      f"{'gap':>6} {'chance':>6} {'clear':>6} {'cand':>5} {'queries':>8}")
    for d in dirs:
        for lv in LEVELS:
            s = main_c[(main_c.direction == d) & (main_c.level == lv)]
            if s.empty:
                continue
            p(f"   {d:<9} {lv:<8} {rng('baseline', s):<20} "
              f"{rng('cross', s):<20} {pct(s.difference.median()):>6} "
              f"{pct(s.chance.median()):>6} {s.no_overlap.mean():>6.0%} "
              f"{s.n_candidates.median():>5.0f} {s.n_queries.median():>8.0f}")

    # ---- 2. Figure 2 data ------------------------------------------------
    p("\n2. Gap (cross - baseline, % points) per backbone; median over its "
      "readouts and geometries. Descriptive, not a ranking.")
    for d in dirs:
        s = main_c[main_c.direction == d]
        if s.empty:
            continue
        t = (s.groupby(["backbone", "level"]).difference.median()
             .unstack().reindex(columns=[l for l in LEVELS if l in
                                         set(s.level)]) * 100).round(1)
        p(f"  {d}")
        p("    " + t.to_string().replace("\n", "\n    "))

    # ---- 3. Table 1 checks -----------------------------------------------
    p("\n3. Checks: median gap (% points) under each variation; main first")
    hdr = "   " + f"{'direction':<9} {'level':<8} {'main':>6}" + "".join(
        f"{lab:>16}" for lab, _ in CHECKS)
    p(hdr)
    for d in dirs:
        for lv in LEVELS:
            m = main_c[(main_c.direction == d) & (main_c.level == lv)]
            if m.empty:
                continue
            row = f"   {d:<9} {lv:<8} {pct(m.difference.median()):>6}"
            for lab, ch in CHECKS:
                s = select(c, **{**MAIN, **ch})
                s = s[(s.direction == d) & (s.level == lv)]
                row += f"{pct(s.difference.median()) if len(s) else '-':>16}"
            p(row)

    # ---- 4. Table 2 context ----------------------------------------------
    p("\n4. Leakage margin (same taxon, other source  minus  same source, "
      "other taxon; cosine).")
    p("   Positive: taxon outweighs source. Median over readouts and "
      "geometries.")
    lk = (leak.groupby(["backbone", "pair", "level"]).margin.median()
          .unstack("level").reindex(columns=[l for l in LEVELS
                                             if l in set(leak.level)]))
    p("    " + lk.round(3).to_string().replace("\n", "\n    "))

    p("\n5. OzFish survey make-up of candidate taxa (k = 20, any draw)")
    if len(comp):
        e = comp.get("share_E", pd.Series(0, index=comp.index))
        for lv in LEVELS:
            s = comp[comp.level == lv]
            if s.empty:
                continue
            ne = int((e[s.index] > 0.5).sum())
            p(f"   {lv:<8} taxa {len(s):>3}; more than half their units "
              f"from survey E: {ne}")

    report = buf.getvalue()
    print(report)
    with open(os.path.join(args.out, "wp10_report.txt"), "w",
              encoding="utf-8") as fh:
        fh.write(report)
    print(f"wrote wp10_combo.csv ({len(c):,} rows), wp10_leakage.csv, "
          f"wp10_survey_composition.csv, wp10_report.txt to {args.out}")


if __name__ == "__main__":
    main()
