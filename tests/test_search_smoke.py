#!/usr/bin/env python3
"""Checks of the WP25c smoke run (experiments/v3_search/smoke.py; schedule
WP25; project doc "WP25 config decisions", "WP25c", points (a)-(d)), with
every answer worked out by hand or by a second, independent implementation.

  1  configs   the real spec's 33 configurations against a list written by
               hand (point d); SigLIP 2, a text backbone, among them
  2  draws     on the shared world with three training deployments per
               species (30, 25, 15 crops): the species chosen against an
               independent sha256 order, two species unusable at k = 50
               (one only by q_min) and a held-out genus left out; every
               reference order, reference deployment, attempt and query set
               rebuilt independently with the job's name in each hash, one
               species given a fourth deployment so q_min decides some
               attempts; every key a training crop; too few species
               refused; the real draws folder untouched
  3  job       the search's Job over the training draws: sizes by hand;
               the spec and run.yaml left as they were; a crop outside
               training found by the script's own check and by Job's
  4  out       --out refused inside the repository, the results folder or
               the draws folder, or when not empty; a sibling whose name
               only starts the same allowed
  5  scoring   run_smoke on the world (CPU): every configuration ran,
               finite, identical twice; a crash, results that differ, raw
               scores that differ while the results agree (the rule's, and
               the prototype's alone as k-NN's tie-breaker), non-finite
               vectors and non-finite scores each caught and the next
               configuration still run; search._scores restored; on a CUDA
               device, CUDA started once, before the first peak-memory
               reset (torch.cuda's calls stood in)
  6  main      smoke.py end to end on the world: exit 0, the report's
               fields by hand and nothing else in it or in --out, no score
               anywhere, the results and draws folders untouched; a dirty
               tree, a non-empty --out, a crop outside training, a draws
               spec the code does not implement and a configuration that
               fails each stop it or fail it
  5a text      smoke.py --text: the real spec's 28 configurations by hand;
               on the world, run, finite, identical twice, no score written;
               a weight 0 that is not the stand-in winner fails it
  7  GPU       (skipped without CUDA) smoke.py's main on the world on
               cuda:0 in a fresh process, where nothing has touched CUDA, as
               in a real run: exit 0, each configuration ok, its peak memory
               recorded; and, as a control, the same with CUDA's start stood
               in by a no-op fails as the first real run did ("Invalid
               device argument"), so the process reproduces a real run's
               order. (Run in group 5's process, as first written, the check
               passed while the real run failed: group 6 had started CUDA.)

Only cheap configurations are scored here (the whole eleven take about ten
minutes on the world on two CPU cores; they were run once by hand).

    python tests/test_search_smoke.py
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
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_search"))
from evaluate import classify  # noqa: E402
from evaluate import draws as D  # noqa: E402
from evaluate import search as S  # noqa: E402
from evaluate import text_step as TS  # noqa: E402
from search_world import build  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402
import smoke as M  # noqa: E402

FAILS = []
SPEC = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
TRAIN = (30, 25, 15)          # each species' training deployments
SCORE_KEYS = {"species_balanced", "species_crop", "macro_balanced",
              "macro_crop", "top3_balanced", "areas_balanced", "areas_crop",
              "mean_balanced", "sd_balanced", "mean_crop", "sd_crop",
              "scores"}       # metrics.score_configuration's, and records'
ENTRY_KEYS = {"config", "config_id", "ran", "error", "vectors_finite",
              "scores_finite", "identical_results", "identical_raw",
              "seconds", "peak_gpu_bytes", "ok"}
CLEAN = {"commit": "abc123", "dirty": False, "status": [], "diff": None}
CONFIGS = M.configs           # kept: group 6 stands a cheap set in for it
CHILD = "--gpu-child"


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    """True if fn raises exc (with text in its message); any other exception
    counts as False. SystemExit is caught too."""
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
        return None, f"{type(e).__name__}: {str(e)[:160]}"


def guarded(name, fn):
    """Run a group of checks; an exception inside it is a failed check."""
    _, err = attempt(fn)
    if err:
        check(f"{name}: ran to the end", False, err)


def quiet(fn):
    with redirect_stdout(io.StringIO()):
        return fn()


def tree_hash(folder):
    """sha256 over every file under folder (relative path and bytes)."""
    h = hashlib.sha256()
    if not os.path.exists(folder):
        return None
    for dp, dn, fn in sorted(os.walk(folder)):
        dn.sort()
        for f in sorted(fn):
            p = os.path.join(dp, f)
            h.update(os.path.relpath(p, folder).encode())
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def files_under(folder):
    return sorted(os.path.relpath(os.path.join(dp, f), folder).replace(
        os.sep, "/") for dp, _dn, fn in os.walk(folder) for f in fn)


def keys_in(obj):
    """Every dictionary key anywhere in a nested JSON value."""
    if isinstance(obj, dict):
        return set(obj) | {k for v in obj.values() for k in keys_in(v)}
    if isinstance(obj, list):
        return {k for v in obj for k in keys_in(v)}
    return set()


def read_csv(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.reader(fh))


# ------------------------------------------ second, independent versions
def h(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def indep_species(eligible, seed, n, job=M.JOB):
    """The first n species by sha256('{seed}|{job}|species|{id}'), then in
    numeric order."""
    first = sorted(eligible, key=lambda s: (h(f"{seed}|{job}|species|{s}"),
                                            s))[:n]
    return sorted(first, key=int)


def indep_draw(crops, seed, d, sp, attempt_, kmax, q_min, job=M.JOB):
    """One species' draw rebuilt: crops = {video: [(key, public id)]}.
    Attempt a orders the videos by sha256('{seed}|{job}|{d}|{sp}|{a}|
    {video}') and takes them until they hold kmax crops; the attempt is the
    first that leaves q_min queries. -> (attempt, ranked reference keys,
    query keys) or None if attempt_ is not that first attempt."""
    for a in range(attempt_ + 1):
        order = sorted(crops, key=lambda v: (h(f"{seed}|{job}|{d}|{sp}|{a}|"
                                               f"{v}"), v))
        refs, n = [], 0
        for v in order:
            if n >= kmax:
                break
            refs.append(v)
            n += len(crops[v])
        nq = sum(len(crops[v]) for v in order if v not in refs)
        if n >= kmax and nq >= q_min:
            if a != attempt_:
                return None
            pairs = [c for v in refs for c in crops[v]]
            ranked = sorted(pairs, key=lambda c: (
                h(f"{seed}|{job}|{d}|{sp}|refs|{c[1]}"), c[1]))
            q = sorted(k for v in order if v not in refs
                       for k, _p in crops[v])
            return a, [k for k, _p in ranked[:kmax]], q
    return None


def world_crops(run, partition):
    """{species: {video: [(key, public id)]}} for one partition, read
    straight from the world's record and split files."""
    part = {r[0]: r[5] for r in read_csv(os.path.join(
        run["split"], "split_crops.csv.gz"))[1:]}
    out = {}
    for key, _src, vid, _st, sp, _n, _g, pub in read_csv(os.path.join(
            run["records"], "records_crops.csv.gz"))[1:]:
        if sp and part[key] == partition:
            out.setdefault(sp, {}).setdefault(vid, []).append((key, pub))
    return out


# ================================================================ groups
def test_configs():
    print("1 configs: the real spec's, by hand (point d)")
    spec = S.Spec(SPEC, ROOT)
    got = M.configs(spec)
    rules = [({"name": "prototype"}, "direct"),
             ({"name": "prototype", "T": 0.07}, "tree"),
             ({"name": "lda"}, "direct"), ({"name": "lda"}, "tree"),
             ({"name": "probe", "C": 10.0}, "direct"),
             ({"name": "probe", "C": 10.0}, "tree"),
             ({"name": "mlp", "width_fraction": 1.0, "alpha": 1e-05},
              "direct"),
             ({"name": "mlp", "width_fraction": 1.0, "alpha": 1e-05},
              "tree"),
             ({"name": "knn", "T": 0.007}, "direct"),
             ({"name": "knn", "T": 0.007}, "tree"),
             ({"name": "labelprop", "K": 100}, "direct")]
    hand = [{"backbone": b, "readout": r, "geometry": g,
             "enhancement": "clahe", "tta": "mirror", "centring": "survey",
             "scaling": "whitening", "rule": rule, "route": route}
            for b, r, g in (("dinov3_vith16plus", "patch_mean@20", "average"),
                            ("siglip2_naflex", "patch_mean@17", "native"),
                            ("bio_dino_252", "patch_mean@11", "average"))
            for rule, route in rules]
    check("33 configurations, equal to the list by hand, in its order",
          got == hand and len(got) == 33,
          f"{len(got)}; first difference "
          f"{next((i for i, (a, b) in enumerate(zip(got, hand)) if a != b), None)}")
    check("each a different configuration (33 ids)",
          len({S.config_id(c) for c in got}) == 33)
    broken = copy.deepcopy(got)
    broken[4]["rule"]["C"] = 1.0
    check("control: the comparison sees one setting changed", broken != hand)
    check("SigLIP 2, a text backbone, is among them",
          any(c["backbone"] == "siglip2_naflex" for c in got)
          and "siglip2_naflex" in spec.rules["text_backbones"])
    check("a backbone without the arrays asked for refused",
          raises(lambda: M.configs(spec, ("no_such",)), KeyError))


def test_draws(W):
    print("2 draws: the training job (point b)")
    run, inp, dspec, tmp = W["run"], W["inp"], W["dspec"], W["tmp"]
    seed, kmax, q_min = dspec["seed"], dspec["largest_k"], dspec["q_min"]
    crops = world_crops(run, "train")
    every = sorted(crops, key=int)
    check("the world: 69 species, each with training deployments of 30, 25 "
          "and 15 crops",
          len(every) == 69 and all(sorted(len(v) for v in crops[s].values())
                                   == [15, 25, 30] for s in every))
    # Species first in the sha256 order changed, so that leaving them out
    # changes the answer: a loses its 30-crop deployment (25 + 15: no
    # division at k = 50); b's genus is held out; c's 15-crop deployment
    # keeps 5 crops (30 + 25 + 5: 55 references leave 5 queries, fewer than
    # q_min = 10, but usable were q_min 1). d, chosen, gains a fourth
    # deployment of 5 crops, so some orders take 30 + 15 + 25 and leave 5
    # queries: the attempts then depend on q_min.
    order = sorted(every, key=lambda s: (h(f"{seed}|{M.JOB}|species|{s}"),
                                         s))
    a = order[0]
    b = next(s for s in order[1:] if inp.genus_of[s] != inp.genus_of[a])
    held = [s for s in every if inp.genus_of[s] == inp.genus_of[b]]
    c = next(s for s in order[1:] if s not in held)
    inp2 = copy.copy(inp)
    big = max(crops[a], key=lambda v: len(crops[a][v]))   # its 30 crops
    small = min(crops[c], key=lambda v: len(crops[c][v]))  # its 15
    gone = {k for k, _p in crops[a][big]} | {k for k, _p in
                                             crops[c][small][5:]}
    crops[c][small] = crops[c][small][:5]
    inp2.recs = {k: v for k, v in inp.recs.items() if k not in gone}
    inp2.heldout = {inp.genus_of[b]}
    eligible = [s for s in every if s not in (a, c) and s not in held]
    want = indep_species(eligible, seed, 5)
    d_ = want[0]
    crops[d_]["V999999"] = [(f"extra-{j}", f"uid-extra-{j}")
                            for j in range(5)]
    for key, pub in crops[d_]["V999999"]:
        inp2.recs[key] = (d_, "V999999", pub, "train")
    folder = os.path.join(tmp, "d1")
    before = tree_hash(run["draws"])
    got = M.smoke_draws(inp2, dspec, folder, n_species=5)
    check("species: the first 5 eligible by an independent sha256 order, "
          "in numeric order", got == want, f"{got} vs {want}")
    check("control: without the exclusions the answer differs (the test is "
          "not vacuous)", indep_species(every, seed, 5) != want
          and a in indep_species(every, seed, 5))
    check(f"left out: {a} (25 + 15 crops), {c} (30 + 25 + 5 crops: usable "
          f"only were q_min 1) and the held-out genus ({len(held)} species)",
          a not in got and c not in got and not set(held) & set(got)
          and not D.usable([25, 15], kmax, q_min=q_min)
          and not D.usable([30, 25, 5], kmax, q_min=q_min)
          and D.usable([30, 25, 5], kmax, q_min=1))
    sp_rows = read_csv(os.path.join(folder, M.JOB, "species.csv"))
    check("species.csv: the draws layout's columns, one row per species, "
          "k_max 50, 3 deployments, 70 crops, none held out",
          sp_rows[0] == D.SPECIES_COLUMNS + [f"attempt_{d}" for d in
                                             range(dspec["n_draws"])]
          and [r[0] for r in sp_rows[1:]] == want
          and all(r[3:8] == (["0", "50", "0", "4", "75"] if r[0] == d_ else
                             ["0", "50", "0", "3", "70"])
                  for r in sp_rows[1:]))
    rows = read_csv(os.path.join(folder, M.JOB, "draws.csv.gz"))
    check("draws.csv.gz: the draws layout's columns", rows[0] ==
          D.DRAW_COLUMNS)
    att = {r[0]: [int(x) for x in r[8:]] for r in sp_rows[1:]}
    by = {}
    for d, sp, role, rank, key, pub, dep in rows[1:]:
        by.setdefault((int(d), sp), {"ref": [], "query": []})[role].append(
            (rank, key, pub, dep))
    bad, n_checked = [], 0
    for d in range(dspec["n_draws"]):
        for sp in want:
            r = indep_draw(crops[sp], seed, d, sp, att[sp][d], kmax, q_min)
            e = by.get((d, sp))
            if r is None or e is None:
                bad.append((d, sp, "attempt"))
                continue
            refs = [k for _r, k, _p, _v in e["ref"]]
            if [x[0] for x in e["ref"]] != [str(i) for i in
                                            range(1, kmax + 1)]:
                bad.append((d, sp, "ranks"))
            if refs != r[1] or sorted(k for _r, k, _p, _v in e["query"]) \
                    != r[2]:
                bad.append((d, sp, "keys"))
            n_checked += 1
    check(f"every draw rebuilt independently ({n_checked} draw-species): the "
          "attempt, the 50 references in rank order and the queries, with "
          "the job's name in each hash", not bad and n_checked == 50,
          str(bad[:3]))
    check(f"control: {d_}'s attempts are not all 0 (q_min decided some: "
          f"{att[d_]})", any(x > 0 for x in att[d_]))
    sp0 = want[0]
    other = indep_draw(crops[sp0], seed, 0, sp0, att[sp0][0], kmax, q_min,
                       job="main-validation")
    mine = [k for _r, k, _p, _v in by[(0, sp0)]["ref"]]
    check("control: under another job's name the rebuilt draw differs",
          other is None or other[1] != mine)
    part = {r[0]: r[5] for r in read_csv(os.path.join(
        run["split"], "split_crops.csv.gz"))[1:]}
    check("every key in the draws a training crop (the split file read "
          "here; d's five added crops are not in it)",
          all(part.get(r[4]) == "train" or r[4].startswith("extra-")
              for r in rows[1:]) and len(rows) > 1)
    check("too few eligible species refused", raises(
        lambda: M.smoke_draws(inp2, dspec, os.path.join(tmp, "d2"),
                              n_species=len(eligible) + 1), M.SmokeError,
        "only"))
    check("the real draws folder untouched; nothing written beside the job",
          tree_hash(run["draws"]) == before and before is not None
          and files_under(folder) == [f"{M.JOB}/draws.csv.gz",
                                      f"{M.JOB}/species.csv"])


def test_job(W):
    print("3 job: the search's Job over the training draws (point c)")
    run, spec, tmp = W["run"], W["spec"], W["tmp"]
    folder = os.path.join(tmp, "d3")
    sp = M.smoke_draws(W["inp"], W["dspec"], folder)
    jobs_before, run_before = copy.deepcopy(spec.jobs), dict(run)
    job, spec_s, run_s = M.smoke_job(spec, run, folder)
    # by hand: 69 species x 70 training crops; the references are always
    # the 30- and 25-crop deployments (30 + 15 and 25 + 15 fall short of 50,
    # all three leave no queries), so 15 queries per species
    check("69 species, a pool of 69 x 70 = 4,830 training crops, 10 draws "
          "of 69 x 15 = 1,035 queries, 69 k references at each k",
          sp == job.species and job.C == 69 and len(job.pool_keys) == 4830
          and len(job.draws) == 10
          and all(len(d["q_rows"]) == 1035 for d in job.draws)
          and all(len(job.draws[0]["refs"][k][0]) == 69 * k
                  for k in (1, 5, 20, 50)) and job.ks == [1, 5, 20, 50])
    check("the spec and run.yaml as they were (the job added to copies)",
          spec.jobs == jobs_before and M.JOB not in spec.jobs
          and run == run_before and run_s["draws"] == folder
          and spec_s.jobs[M.JOB] == {"partition": "train",
                                     "ks": [1, 5, 20, 50]})
    check("the training-only check: nothing found", M.check_training_only(
        job, run) == [])
    val = next(r[0] for r in read_csv(os.path.join(
        run["split"], "split_crops.csv.gz"))[1:] if r[5] == "validation")
    bad = copy.copy(job)
    bad.pool_keys = list(job.pool_keys)
    bad.pool_keys[int(job.draws[0]["q_rows"][0])] = val
    got = M.check_training_only(bad, run)
    check("a validation crop in a draw found", len(got) == 1 and
          "1 crops not in train" in got[0], str(got))
    bad.pool_keys = list(job.pool_keys)
    unused = sorted(set(range(len(job.pool_keys))) - {
        int(r) for d in job.draws for r in d["q_rows"]} - {
        int(r) for d in job.draws for rows, _y in d["refs"].values()
        for r in rows})
    if unused:
        bad.pool_keys[unused[0]] = val
        check("a validation crop in the pool but no draw found",
              len(M.check_training_only(bad, run)) == 1)
    else:                      # every training crop is drawn somewhere
        bad.pool_keys.append(val)
        check("a validation crop in the pool but no draw found",
              len(M.check_training_only(bad, run)) == 1)
    # Job's own check: a draws file naming a validation crop
    f2 = os.path.join(tmp, "d3b")
    shutil.copytree(folder, f2)
    p = os.path.join(f2, M.JOB, "draws.csv.gz")
    rows = read_csv(p)
    rows[1][4] = val
    with gzip.open(p, "wt", newline="", encoding="utf-8") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)
    check("and Job itself refuses a draws file naming a validation crop",
          raises(lambda: M.smoke_job(spec, run, f2), S.SearchError,
                 "is not a train crop"))


def test_out(W):
    print("4 out: where the smoke run may write (point c)")
    run, tmp = W["run"], W["tmp"]
    ok_new = os.path.join(tmp, "smoke_out_new")
    ok_empty = os.path.join(tmp, "smoke_out_empty")
    os.makedirs(ok_empty)
    full = os.path.join(tmp, "smoke_out_full")
    os.makedirs(full)
    open(os.path.join(full, "x"), "w").close()
    sib = run["out"].rstrip(os.sep) + "2"
    check("a new folder, an empty one, and a sibling of the results folder "
          "whose name only starts the same: allowed",
          attempt(lambda: M.refuse_out(ok_new, run))[1] is None
          and attempt(lambda: M.refuse_out(ok_empty, run))[1] is None
          and attempt(lambda: M.refuse_out(sib, run))[1] is None)
    for name, p, text in (
            ("a folder that is not empty", full, "not empty"),
            ("the results folder itself", run["out"], "run.yaml's out"),
            ("inside the results folder", os.path.join(run["out"], "s"),
             "run.yaml's out"),
            ("inside the draws folder", os.path.join(run["draws"], "s"),
             "run.yaml's draws"),
            ("inside the repository", os.path.join(ROOT, "smoke"),
             "the repository"),
            ("inside the results folder, written with '..'",
             os.path.join(run["out"], "a", "..", "b"), "run.yaml's out")):
        check(f"refused: {name}", raises(lambda: M.refuse_out(p, run),
                                         M.SmokeError, text))


def cheap(spec, backbone="fake"):
    """Configurations quick on the world: prototype on both routes, LDA
    direct, k-NN on the tree route."""
    c = CONFIGS(spec, (backbone,))
    return [c[0], c[1], c[2], c[9]]


def test_scoring(W):
    device = "cpu"
    print("5 scoring: run_smoke on the world (cpu)")
    spec = W["spec"]
    job, spec_s, run_s = W["job"]
    route = S.job_route(spec_s, run_s, job)
    vec = S.Vectors(spec_s, run_s)
    cfgs = cheap(spec)
    check("the cheap set: prototype direct and tree, LDA direct, k-NN tree",
          [(c["rule"]["name"], c["route"]) for c in cfgs] ==
          [("prototype", "direct"), ("prototype", "tree"), ("lda", "direct"),
           ("knn", "tree")])
    ents = quiet(lambda: M.run_smoke(cfgs, spec_s, job, vec, device, route))
    check("each ran, finite, identical twice (results and raw scores)",
          len(ents) == 4 and all(e["ok"] and e["ran"] and e["vectors_finite"]
                                 and e["scores_finite"]
                                 and e["identical_results"]
                                 and e["identical_raw"] for e in ents),
          str([e["error"] for e in ents]))
    check("each entry holds exactly the agreed fields, no score",
          all(set(e) == ENTRY_KEYS and set(e["seconds"]) ==
              {"vectors", "first", "second"} for e in ents)
          and not keys_in(ents) & SCORE_KEYS)
    check("no GPU memory recorded on the CPU",
          [e["peak_gpu_bytes"] for e in ents] == [None] * 4)
    # CUDA started before the first peak-memory reset (WP25c's first run
    # failed there): torch.cuda's calls stood in, so the order shows here
    import torch
    calls, real_cuda = [], {n: getattr(torch.cuda, n) for n in (
        "init", "empty_cache", "reset_peak_memory_stats",
        "max_memory_allocated")}

    def reset(d=None):
        if "init" not in calls:
            raise RuntimeError("Invalid device argument (stand-in)")
        calls.append("reset")
    torch.cuda.init = lambda: calls.append("init")
    torch.cuda.empty_cache = lambda: calls.append("empty")
    torch.cuda.reset_peak_memory_stats = reset
    torch.cuda.max_memory_allocated = lambda d=None: calls.append("max") or 123
    fixed = {"mean_balanced": 0.5}
    try:
        e = quiet(lambda: M.run_smoke(cfgs[:2], spec_s, job, vec, "cuda:0",
                                      route, scorer=lambda *a: (fixed, {})))
    finally:
        for n, f in real_cuda.items():
            setattr(torch.cuda, n, f)
    check("on a CUDA device, CUDA started once, before the first peak-memory "
          "reset (torch.cuda's calls stood in)",
          calls.count("init") == 1 and calls[0] == "init"
          and calls.count("reset") == 2
          and all(x["ok"] and x["peak_gpu_bytes"] == 123 for x in e),
          f"{calls} {[x['error'] for x in e]}")
    def failing(cfg, *a):
        if cfg["route"] == "tree":
            raise RuntimeError("CUDA out of memory (made up)")
        return S.score_trial(cfg, *a)
    e = quiet(lambda: M.run_smoke(cfgs[:3], spec_s, job, vec, "cpu", route,
                                  scorer=failing))
    check("a crash recorded with its message, not ok; the next "
          "configuration still run",
          not e[1]["ran"] and not e[1]["ok"] and "out of memory" in
          (e[1]["error"] or "") and e[0]["ok"] and e[2]["ok"])
    check("search._scores restored after a crash", S._scores is
          W["orig_scores"])
    calls = []

    def drifting(cfg, *a):
        res, secs = S.score_trial(cfg, *a)
        calls.append(1)
        if len(calls) == 2:
            res = dict(res, mean_balanced=res["mean_balanced"] + 1e-12)
        return res, secs
    e = quiet(lambda: M.run_smoke(cfgs[:1], spec_s, job, vec, "cpu", route,
                                  scorer=drifting))
    check("results that differ in the last digits: not identical, not ok",
          e[0]["ran"] and e[0]["identical_results"] is False
          and e[0]["identical_raw"] and not e[0]["ok"])
    real_np = classify.nearest_prototype
    rng = np.random.default_rng(1)

    def noisy(*a, **k):
        s = real_np(*a, **k)
        return s + 1e-7 * rng.standard_normal(s.shape).astype(s.dtype)
    classify.nearest_prototype = noisy
    try:
        e = quiet(lambda: M.run_smoke(cfgs[:1], spec_s, job, vec, "cpu",
                                      route))
    finally:
        classify.nearest_prototype = real_np
    check("raw scores that differ by 1e-7: not identical, not ok",
          e[0]["ran"] and e[0]["identical_raw"] is False and not e[0]["ok"])
    check("... a difference the recalls alone would have missed "
          "(why the raw scores are compared)", e[0]["identical_results"])
    classify.nearest_prototype = noisy
    try:
        e = quiet(lambda: M.run_smoke(cfgs[3:4], spec_s, job, vec, "cpu",
                                      route))
    finally:
        classify.nearest_prototype = real_np
    check("noise in the prototype scores alone (k-NN on the tree route "
          "never calls them; they break its ties) caught too",
          e[0]["ran"] and e[0]["identical_raw"] is False and not e[0]["ok"])

    def nan_vectors(cfg, j):
        X = vec(cfg, j).copy()
        X[0, 0] = np.nan
        return X
    e = quiet(lambda: M.run_smoke(cfgs[:1], spec_s, job, nan_vectors, "cpu",
                                  route))
    check("a NaN in the vectors: not finite, not ok",
          e[0]["vectors_finite"] is False and not e[0]["ok"])
    fixed = {"mean_balanced": 0.5, "areas_balanced": np.full(10, 0.5)}
    e = quiet(lambda: M.run_smoke(cfgs[:1], spec_s, job, nan_vectors, "cpu",
                                  route, scorer=lambda *a: (fixed, {})))
    check("... not ok even when the scoring never touches the NaN (a "
          "stand-in scorer: ran, finite, identical)",
          e[0]["ran"] and e[0]["scores_finite"] and e[0]["identical_results"]
          and e[0]["identical_raw"] and not e[0]["ok"])

    def inf_scores(cfg, *a):
        res, secs = S.score_trial(cfg, *a)
        return dict(res, sd_crop=float("inf")), secs
    e = quiet(lambda: M.run_smoke(cfgs[:1], spec_s, job, vec, "cpu", route,
                                  scorer=inf_scores))
    check("an infinity in the scores, the same both times: not finite, not "
          "ok (though identical)",
          e[0]["ran"] and e[0]["scores_finite"] is False
          and e[0]["identical_results"] and not e[0]["ok"])
    good = {"ok": True}
    check("summary: all ok passes; one not ok, or none at all, fails; "
          "counts by hand",
          M.summary([good] * 3) == (True, "3 of 3 configurations ran, "
                                    "finite and identical")
          and M.summary([good, {"ok": False}, good])[0] is False
          and M.summary([good, {"ok": False}, good])[1].startswith("2 of 3")
          and M.summary([])[0] is False)


def test_text(W):
    """smoke.py --text (16 December 2026; evaluate/text_step.py)."""
    print("5a the text step's smoke run")
    real = S.Spec(SPEC, ROOT)
    got = M.text_configs(real)
    hand = []
    for b, geo, ro in (("clip_laion2b", "average", "patch_mean@15"),
                       ("bioclip2", "average", "patch_mean@15"),
                       ("bioclip25_huge", "average", "patch_mean@20"),
                       ("siglip2_naflex", "native", "patch_mean@17")):
        hand += [{"backbone": b, "kind": "zeroshot", "form": f,
                  "geometry": geo, "enhancement": "clahe", "tta": "mirror"}
                 for f in ("scientific", "common", "taxonomic_common")]
        hand += [{"backbone": b, "readout": ro, "geometry": geo,
                  "enhancement": "clahe", "tta": "mirror",
                  "centring": "survey", "scaling": "whitening", "rule": r,
                  "route": rt} for r, rt in (
                      ({"name": "prototype"}, "direct"),
                      ({"name": "lda"}, "direct"),
                      ({"name": "labelprop", "K": 100}, "direct"),
                      ({"name": "knn", "T": 0.007}, "tree"))]
    check("the real spec's 28 by hand: per text backbone three zero-shot "
          "forms and four stand-in winners", got == hand, str(len(got)))
    run, tmp, spec = W["run"], W["tmp"], W["spec"]
    rp, out = os.path.join(tmp, "run.yaml"), os.path.join(tmp, "smoke_text")
    keep = (M.git_state, M.text_configs, TS.image_probabilities)
    cfgs = [c for i, c in enumerate(M.text_configs(spec)) if i in (0, 3, 6)]
    check("on the world: one zero-shot, nearest prototype, k-NN on the tree "
          "route (the rest were run once by hand)",
          [c.get("kind") or (c["rule"]["name"], c["route"]) for c in cfgs]
          == ["zeroshot", ("prototype", "direct"), ("knn", "tree")])

    def go(o, *more):
        try:
            quiet(lambda: M.main(["--text", "--out", o, "--run", rp,
                                  "--device", "cpu", *more]))
        except SystemExit as e:
            return e.code
    try:
        M.git_state = lambda root: dict(CLEAN)
        M.text_configs = lambda spec: cfgs
        before = tree_hash(run["text"])
        code = go(out)
        rep = json.load(open(os.path.join(out, "smoke_report.json"),
                             encoding="utf-8"))
        check("exit 0; each ran, finite, identical twice",
              code == 0 and rep["passed"] and [
                  e["ok"] for e in rep["configurations"]] == [True] * 3,
              str([e["error"] for e in rep["configurations"]]))
        check("the same report and entries as the search's, no score in it; "
              "the text manifest among the pins",
              rep["what"].startswith("text step smoke run")
              and all(set(e) == ENTRY_KEYS for e in rep["configurations"])
              and not keys_in(rep) & SCORE_KEYS
              and set(rep["provenance"]["inputs_sha256"]) == {
                  *S.PINS, "text_manifest_sha256"})
        check("nothing written but --out; the text vectors untouched",
              tree_hash(run["out"]) is None
              and tree_hash(run["out_text"]) is None
              and tree_hash(run["text"]) == before)
        TS.image_probabilities = lambda cfg, s, k, scale: np.full(
            np.shape(s), 1 / 69) * (1 + np.arange(69))
        code = go(out + "_w")
        rep = json.load(open(os.path.join(out + "_w", "smoke_report.json"),
                             encoding="utf-8"))
        errs = [e["error"] or "" for e in rep["configurations"]]
        check("weight 0 not the stand-in winner: that configuration fails, "
              "naming what differs and no number; exit 1", code == 1
              and [e["ok"] for e in rep["configurations"]] == [
                  True, False, False]
              and all("weight 0 is not the winner: ['areas_balanced'" in x
                      for x in errs[1:])
              and not any(c.isdigit() for x in errs[1:]
                          for c in x.replace("weight 0", "").replace(
                              "top3_balanced", "")), str(errs))
        TS.image_probabilities = keep[2]
        bad = os.path.join(tmp, "run_badtext.yaml")
        other = os.path.join(tmp, "other_text")
        shutil.copytree(run["text"], other)
        with open(os.path.join(other, "text_manifest.json"), "a") as fh:
            fh.write(" ")
        with open(bad, "w", encoding="utf-8") as fh:
            yaml.safe_dump(dict(run, text=other), fh)
        check("text vectors other than the spec's pin: refused", "not the "
              "pinned" in str(go(out + "_p", "--run", bad)))
        check("run.yaml's out_text refused as --out", raises(
            lambda: M.refuse_out(os.path.join(run["out_text"], "s"), run),
            M.SmokeError, "run.yaml's out_text"))
    finally:
        M.git_state, M.text_configs, TS.image_probabilities = keep


def test_main(W):
    print("6 main: smoke.py end to end on the world")
    run, tmp = W["run"], W["tmp"]
    rp = os.path.join(tmp, "run.yaml")
    real = (M.git_state, M.configs, S.score_trial, M.check_training_only)
    out = os.path.join(tmp, "smoke_main")
    res_before, draws_before = tree_hash(run["out"]), tree_hash(run["draws"])
    try:
        M.git_state = lambda root: dict(CLEAN)
        M.configs = lambda spec, backbones=None: cheap(spec)
        code = None
        try:
            quiet(lambda: M.main(["--out", out, "--run", rp, "--device",
                                  "cpu"]))
        except SystemExit as e:
            code = e.code
        check("exit 0", code == 0, str(code))
        rep = json.load(open(os.path.join(out, "smoke_report.json"),
                             encoding="utf-8"))
        check("the report's fields exactly: what, provenance, job, "
              "configurations, minutes, passed",
              set(rep) == {"what", "provenance", "job", "configurations",
                           "minutes", "passed"} and rep["passed"] is True)
        check("the job by hand: 69 species, 10 draws, 4,830 crops, 1,035 "
              "queries a draw, 69 k references",
              rep["job"] == {"name": "smoke-train", "partition": "train",
                             "species": 69, "draws": 10, "pool": 4830,
                             "queries_per_draw": [1035] * 10,
                             "references_at_k": {"1": 69, "5": 345,
                                                 "20": 1380, "50": 3450}},
              json.dumps(rep["job"]))
        check("four configurations, each ok, exactly the agreed fields",
              len(rep["configurations"]) == 4
              and all(e["ok"] and set(e) == ENTRY_KEYS
                      for e in rep["configurations"]))
        check("provenance: the commit, the spec's and run.yaml's sha256, the "
              "pins",
              rep["provenance"]["commit"] == "abc123"
              and rep["provenance"]["spec_sha256"] == D.sha256_file(
                  run["spec"])
              and rep["provenance"]["run_yaml_sha256"] == D.sha256_file(rp)
              and set(rep["provenance"]["inputs_sha256"]) == set(S.PINS))
        leak = keys_in(rep) & SCORE_KEYS
        check("no score anywhere in the report (point c)", not leak,
              str(leak))
        bad = copy.deepcopy(rep)
        bad["configurations"][0]["seconds"]["mean_balanced"] = 0.18
        check("control: a score slipped into it would be found",
              keys_in(bad) & SCORE_KEYS == {"mean_balanced"})
        check("--out holds the report and the job's two draws files only",
              files_under(out) == ["draws/smoke-train/draws.csv.gz",
                                   "draws/smoke-train/species.csv",
                                   "smoke_report.json"])
        check("the results folder and the draws folder untouched",
              tree_hash(run["out"]) == res_before and res_before is None
              and tree_hash(run["draws"]) == draws_before)
        # refusals and failures
        M.git_state = lambda root: dict(CLEAN, dirty=True, status=["M x"])
        check("a dirty tree refused before anything is written", raises(
            lambda: quiet(lambda: M.main(["--out", out + "_d", "--run",
                                          rp])), SystemExit, "uncommitted")
            and not os.path.exists(out + "_d"))
        M.git_state = lambda root: dict(CLEAN)
        check("a non-empty --out refused", raises(
            lambda: quiet(lambda: M.main(["--out", out, "--run", rp])),
            SystemExit, "not empty"))
        M.check_training_only = lambda job, run: ["1 crops not in train"]
        check("a crop outside training stops it, no report", raises(
            lambda: quiet(lambda: M.main(["--out", out + "_c", "--run", rp,
                                          "--device", "cpu"])),
            SystemExit, "point c") and not os.path.exists(
                os.path.join(out + "_c", "smoke_report.json")))
        M.check_training_only = real[3]
        dp = os.path.join(W["root"], W["spec"].raw["inputs"]["draws_spec"])
        keep = open(dp, encoding="utf-8").read()
        try:
            raw = yaml.safe_load(keep)
            raw["order"]["references"] = "sha256('{seed}|{draw}')"
            with open(dp, "w", encoding="utf-8") as fh:
                yaml.safe_dump(raw, fh, sort_keys=False)
            check("a draws spec its code does not implement refused", raises(
                lambda: quiet(lambda: M.main(["--out", out + "_s", "--run",
                                              rp, "--device", "cpu"])),
                SystemExit, "order must be"))
        finally:
            with open(dp, "w", encoding="utf-8") as fh:
                fh.write(keep)

        def boom(cfg, *a):
            if cfg["rule"]["name"] == "lda":
                raise RuntimeError("made up")
            return real[2](cfg, *a)
        S.score_trial = boom
        code = None
        try:
            quiet(lambda: M.main(["--out", out + "_f", "--run", rp,
                                  "--device", "cpu"]))
        except SystemExit as e:
            code = e.code
        S.score_trial = real[2]
        rep = json.load(open(os.path.join(out + "_f", "smoke_report.json"),
                             encoding="utf-8"))
        check("one configuration failing: exit 1, the report says not "
              "passed and which", code == 1 and rep["passed"] is False
              and [e["ok"] for e in rep["configurations"]] ==
              [True, True, False, True])
    finally:
        M.git_state, M.configs, S.score_trial, M.check_training_only = real


def gpu_child(rp, out, mode, device="cuda:0"):
    """Group 7's child process: smoke.py's main on the world, in a process
    where nothing else has touched CUDA, as in a real run. mode 'noinit'
    stands torch.cuda.init in by a no-op (the control). Writes
    <out>.child.json (beside --out, after the run)."""
    import torch
    before = torch.cuda.is_initialized()
    M.git_state = lambda root: dict(CLEAN)
    M.configs = lambda spec, backbones=None: cheap(spec)
    if mode == "noinit":
        torch.cuda.init = lambda: None
    code = None
    try:
        quiet(lambda: M.main(["--out", out, "--run", rp, "--device",
                              device]))
    except SystemExit as e:
        code = e.code
    with open(out + ".child.json", "w", encoding="utf-8") as fh:
        json.dump({"initialised_before": before, "code": code}, fh)


def test_gpu(W):
    print("7 GPU: smoke.py on cuda:0 in a fresh process, as a real run")
    res = {}
    for mode in ("fixed", "noinit"):
        out = os.path.join(W["tmp"], f"gpu_{mode}")
        r = subprocess.run([sys.executable, os.path.abspath(__file__), CHILD,
                            os.path.join(W["tmp"], "run.yaml"), out, mode],
                           capture_output=True, text=True, timeout=3600)
        cj, rj = out + ".child.json", os.path.join(out, "smoke_report.json")
        res[mode] = (json.load(open(cj, encoding="utf-8"))
                     if os.path.exists(cj) else {},
                     json.load(open(rj, encoding="utf-8"))
                     if os.path.exists(rj) else {},
                     (r.stderr or "")[-300:])
    child, rep, err = res["fixed"]
    ents = rep.get("configurations", [])
    check("fresh processes: CUDA not started before smoke.py runs",
          child.get("initialised_before") is False
          and res["noinit"][0].get("initialised_before") is False, err)
    check("exit 0; each of the 4 configurations ran, finite, identical "
          "twice", child.get("code") == 0 and rep.get("passed") is True
          and len(ents) == 4 and all(e["ok"] for e in ents),
          err or str([e["error"] for e in ents]))
    check("peak GPU memory recorded for each", len(ents) == 4 and all(
        isinstance(e["peak_gpu_bytes"], int) and e["peak_gpu_bytes"] > 0
        for e in ents), str([e.get("peak_gpu_bytes") for e in ents]))
    child, rep, err = res["noinit"]
    ents = rep.get("configurations", [])
    check("control: CUDA's start stood in by a no-op, every configuration "
          "fails as the first real run did ('Invalid device argument'), so "
          "this process reproduces a real run's order",
          child.get("code") == 1 and rep.get("passed") is False
          and len(ents) == 4 and all(
              not e["ran"] and "Invalid device argument" in (e["error"] or "")
              for e in ents), err or str([e["error"] for e in ents]))


def main():
    if len(sys.argv) > 4 and sys.argv[1] == CHILD:
        gpu_child(*sys.argv[2:])
        return
    classify.deterministic()                    # before any CUDA work
    tmp = tempfile.mkdtemp(prefix="search_smoke_")
    try:
        guarded("1 configs", test_configs)
        got, err = attempt(lambda: build(os.path.join(tmp, "world"),
                                         train_sizes=TRAIN))
        check("the shared world builds, with three training deployments",
              err is None, err or "")
        if err:
            return
        run, root, _ = got
        # the draws spec names the split spec; the world's repository
        # holds a copy of the real one, as the real repository does
        os.makedirs(os.path.join(root, "experiments", "v3_split"),
                    exist_ok=True)
        shutil.copy(os.path.join(ROOT, "experiments", "v3_split",
                                 "spec.yaml"),
                    os.path.join(root, "experiments", "v3_split",
                                 "spec.yaml"))
        rp = os.path.join(tmp, "run.yaml")
        with open(rp, "w", encoding="utf-8") as fh:
            yaml.safe_dump(run, fh)
        spec = S.Spec(run["spec"], root)
        dspec = load_yaml_strict(os.path.join(
            root, spec.raw["inputs"]["draws_spec"]))
        W = {"run": run, "root": root, "spec": spec, "dspec": dspec,
             "tmp": tmp, "inp": D.v3_inputs(run, dspec, root),
             "orig_scores": S._scores}
        guarded("2 draws", lambda: test_draws(W))
        guarded("3 job", lambda: test_job(W))
        guarded("4 out", lambda: test_out(W))
        W["folder"] = os.path.join(tmp, "d5")
        _, err = attempt(lambda: M.smoke_draws(W["inp"], dspec, W["folder"]))
        check("the training draws for groups 5 and 7", err is None, err or "")
        if err:
            return
        W["job"] = M.smoke_job(spec, run, W["folder"])
        guarded("5 scoring", lambda: test_scoring(W))
        guarded("5a text", lambda: test_text(W))
        guarded("6 main", lambda: test_main(W))
        import torch
        if torch.cuda.is_available():
            guarded("7 GPU", lambda: test_gpu(W))
        else:
            print("7 GPU: skipped (no CUDA)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
        sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
