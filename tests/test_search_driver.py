#!/usr/bin/env python3
"""Checks of the v3 search's Optuna driver (evaluate/search.py "the Optuna
driver", experiments/v3_search/run.py --search; schedule WP25b, code part
3; project doc "WP25 config decisions", decisions 11a-11c, 13 and 14, and
decision 11b as amended on 14 December 2026: a suggestion already in the
search's history replaced by seeded random draws), with every answer worked
out by hand or by a second, independent implementation.

  1  spec        the real spec loads; every procedure.search field changed,
                 or one added, refused; step 2's keep read
  2  space       each backbone's choices by hand (the world's and the real
                 SigLIP 2's); readouts refused unless step 2's three; the
                 parameters of a configuration by hand; every configuration
                 of the space enumerated independently: 7,920 and 9,504 (as
                 decision 11b counted), each valid, encoded and decoded
                 back, each its own id
  3  seeds       the per-ask seed rebuilt by two independent
                 implementations; the random phase depends on the ask's
                 seed only; the replacement seeds rebuilt independently;
                 a replacement draw equal to an independent RandomSampler
                 walk; the draws counted; the 100-draw stop firing when
                 every configuration of the space is taken
  4  random      over many seeds each rule gets about a sixth of the random
                 phase and the tree route about half of the asks that have
                 one, and so do the replacement draws; a flat encoding (set
                 aside in 11a) fails the same check
  5  search      a whole search of 500 asks on the shared world with a
                 stand-in scorer: every configuration valid with each
                 setting only where it applies; every ask equal to an
                 independent search (its own history, walk, seeds, values
                 and replacement draws); 500 distinct configurations;
                 suggestions already in the history replaced, each naming
                 the trial it duplicated; step-1 and step-2 results reused
                 with no numbers, never rescored, and counting; the study
                 rebuilt from the JSON records equal to the history; a
                 random-phase suggestion already in the history replaced
  6  resume      a search killed in the random phase, in the TPE phase and
                 mid-trial (a .part left), resumed (the last time in another
                 process, under another hash seed): records identical to the
                 uninterrupted search's; a finished search asks nothing more
  7  refusals    another Optuna version (running or recorded), another
                 commit, other readouts, a search trial not made by the
                 driver, asks, seeds or parameters tampered, a malformed
                 `replaced`, more than 500 asks, another job, a complete
                 backbone; repeats that name no earlier scored trial of
                 their configuration
  8  index       trials_index.csv, the winner and its ties with repeats, by
                 hand: each configuration counted once
  9  wiring      the real scorer (run_trial) on the direct and the tree
                 route; a step-2 record scored for real reused at ask 0;
                 run.py --search refused until step 2 is complete, and,
                 with step 2 stood in, resuming a search to its 500th ask
                 through run_trial with run.py's provenance, then handing
                 over to the manifest (code part 4)

The stand-in scorer (groups 5-8) writes records with made-up areas through
the record path: real trials on the world take seconds to minutes each, so
500 of them would take hours. Part 5 runs the whole search for real.

    python tests/test_search_driver.py
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import itertools
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout

import numpy as np
import optuna
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import search as S  # noqa: E402
from search_world import build, cfg_of  # noqa: E402

FAILS = []
SPEC = os.path.join(ROOT, "experiments", "v3_search", "spec.yaml")
READOUTS = ["final", "cls@2", "patch_mean@2"]      # given out of order
PROV = {"commit": "abc123", "dirty": False,
        "versions": {"optuna": optuna.__version__}}
NO_TREE = ("labelprop", "zeroshot")


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    """True if fn raises exc (with text in its message); any other exception
    counts as False. SystemExit is caught too (run.py's refusals)."""
    try:
        fn()
    except KeyboardInterrupt:
        raise
    except BaseException as e:  # noqa: BLE001
        return isinstance(e, exc) and (text is None or text in str(e))
    return False


def attempt(fn):
    """fn() -> (value, None), or (None, the error) for any exception,
    SystemExit included, so a refusal or a crash is a failed check, never a
    crash of this file."""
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


# ------------------------------------------- second, independent versions
def indep_seed(backbone, ask, seed=12345):
    """Decision 11c's seed, written independently of search.tpe_seed."""
    d = hashlib.sha256(("%d|tpe|%s|%d" % (seed, backbone, ask)).encode())
    return struct.unpack(">I", d.digest()[:4])[0]


SETTING_NAMES = {"prototype": [], "lda": [], "probe": ["C"],
                 "mlp": ["width_fraction", "alpha"], "knn": ["T"],
                 "labelprop": ["K"]}


def indep_names(cfg):
    """The parameters decision 11a asks for a configuration, in ask order,
    written from the decision, not from the code."""
    r, route = cfg["rule"]["name"], cfg["route"]
    names = ["readout", "geometry", "enhancement", "tta", "rule"]
    names += [f"{r}_{k}" for k in SETTING_NAMES[r]]
    if r not in NO_TREE:
        names.append("route")
    if r == "prototype" and route == "tree":
        names.append("prototype_T")
    return names + ["centring", "scaling"]


def indep_cfg(backbone, p):
    """Parameters -> configuration, independently of search.decode."""
    r = p["rule"]
    rule = dict({"name": r}, **{k: p[f"{r}_{k}"] for k in SETTING_NAMES[r]})
    if r == "prototype" and p.get("route") == "tree":
        rule["T"] = p["prototype_T"]
    out = {k: p[k] for k in ("readout", "geometry", "enhancement", "tta",
                             "centring", "scaling")}
    out.update(backbone=backbone, rule=rule,
               route="direct" if r in NO_TREE else p["route"])
    return out


def indep_walk(trial, space):
    """Decision 11a's ask order, as a define-by-run function of its own."""
    p = {}
    sg = trial.suggest_categorical
    for n in ("readout", "geometry", "enhancement", "tta", "rule"):
        p[n] = sg(n, space[n])
    for k in SETTING_NAMES[p["rule"]]:
        p[f"{p['rule']}_{k}"] = sg(f"{p['rule']}_{k}",
                                    space[f"{p['rule']}_{k}"])
    if p["rule"] not in NO_TREE:
        p["route"] = sg("route", space["route"])
    if p["rule"] == "prototype" and p.get("route") == "tree":
        p["prototype_T"] = sg("prototype_T", space["prototype_T"])
    for n in ("centring", "scaling"):
        p[n] = sg(n, space[n])
    return p


def indep_replace_seed(backbone, ask, draw, seed=12345):
    """Decision 11b amended: the replacement seed, written independently of
    search.replacement_seed."""
    d = hashlib.sha256(("%d|replace|%s|%d|%d" % (seed, backbone, ask, draw))
                       .encode())
    return struct.unpack(">I", d.digest()[:4])[0]


def indep_draw(backbone, ask, draw, space):
    """One replacement draw, independently of search.replacement_draw: a new
    RandomSampler seeded for the draw, the independent walk, a fresh
    study."""
    st = optuna.create_study(direction="maximize",
                             sampler=optuna.samplers.RandomSampler(
                                 seed=indep_replace_seed(backbone, ask, draw)))
    return indep_walk(st.ask(), space)


def indep_history_study(history, space):
    """A study holding (parameters, value) pairs, in order, written
    independently of search.rebuild_study."""
    st = optuna.create_study(direction="maximize")
    for p, v in history:
        st.add_trial(optuna.trial.create_trial(
            params=dict(p), value=v, distributions={
                k: optuna.distributions.CategoricalDistribution(space[k])
                for k in p}))
    return st


def indep_sampler(backbone, ask):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return optuna.samplers.TPESampler(
            n_startup_trials=100, multivariate=True, group=True,
            constant_liar=False, seed=indep_seed(backbone, ask))


def enumerate_space(backbone, arrays, geometries, readouts, spec_raw):
    """Every configuration of one backbone's search space, enumerated from
    the spec's lists with itertools (not the driver's walk)."""
    R = spec_raw["rules"]
    rule_routes = [({"name": "prototype"}, "direct")]
    rule_routes += [({"name": "prototype", "T": t}, "tree")
                    for t in spec_raw["search_space"]["prototype_T"]]
    for route in ("direct", "tree"):
        rule_routes.append(({"name": "lda"}, route))
        rule_routes += [({"name": "probe", "C": c}, route)
                        for c in R["probe"]["C"]]
        rule_routes += [({"name": "mlp", "width_fraction": w, "alpha": a},
                         route) for w in R["mlp"]["width_fraction"]
                        for a in R["mlp"]["alpha"]]
        rule_routes += [({"name": "knn", "T": t}, route)
                        for t in R["knn"]["T"]]
    rule_routes += [({"name": "labelprop", "K": k}, "direct")
                    for k in R["labelprop"]["K"]]
    geos = list(geometries) + ["average"]
    out = []
    for ro, g, e, t, (rule, route), c, s in itertools.product(
            [a for a in arrays if a in readouts], geos, ["none", "clahe"],
            ["none", "mirror"], rule_routes, ["none", "survey"],
            ["none", "whitening"]):
        out.append({"backbone": backbone, "readout": ro, "geometry": g,
                    "enhancement": e, "tta": t, "centring": c, "scaling": s,
                    "rule": dict(rule), "route": route})
    return out, len(rule_routes)


# -------------------------------------------------------- the stand-in
def standin_value(cfg):
    """Made-up per-draw areas: a planted best (cls@2, square_m10, survey
    centring, whitening, mirror, the probe at C = 1) plus small fixed noise
    from the configuration's id."""
    h = hashlib.sha256(S.canonical(cfg).encode()).digest()
    r = cfg["rule"]
    base = (0.30 + 0.20 * (cfg["readout"] == "cls@2")
            + 0.10 * (cfg["geometry"] == "square_m10")
            + 0.05 * (cfg["centring"] == "survey")
            + 0.05 * (cfg["scaling"] == "whitening")
            + 0.04 * (cfg["tta"] == "mirror")
            + 0.03 * (r["name"] == "probe") + 0.02 * (r.get("C") == 1.0))
    return [base + 0.02 * h[0] / 255 + 0.004 * (h[1 + i] / 255 - 0.5)
            for i in range(10)]


def standin_record(folder, cfg, step, job, prov, fields=None, trial=None):
    """A record with made-up areas, written by the record path."""
    a = standin_value(cfg)
    c = [x - 0.05 for x in a]                     # per crop: never read
    recs = S.read_records(folder)
    n = trial if trial is not None else (
        max((r["trial"] for r in recs), default=-1) + 1)
    rec = {"trial": n, "step": step, "job": job, "config": cfg,
           "config_id": S.config_id(cfg),
           "scores": {"areas_balanced": a, "areas_crop": c,
                      "mean_balanced": float(np.mean(a)),
                      "sd_balanced": float(np.std(a, ddof=1)),
                      "mean_crop": float(np.mean(c)),
                      "sd_crop": float(np.std(c, ddof=1))},
           "provenance": prov}
    if fields is not None:
        rec["search"] = fields
    S.write_record(folder, rec)
    return rec


class Kill(Exception):
    pass


def standin_scorer(folder, job, prov, calls=None, kill_at=None,
                   leave_part=False):
    """score(cfg, fields) for run_search. calls: a list each call is added
    to (a spy). kill_at: raise Kill on the first call at or after this ask,
    before anything is written (or after writing a .part, leave_part)."""
    def score(cfg, fields):
        if kill_at is not None and fields["ask"] >= kill_at:
            if leave_part:
                n = max(r["trial"] for r in S.read_records(folder)) + 1
                p = S.trial_path(folder, n, S.config_id(cfg)) + ".part"
                with open(p, "w") as fh:
                    fh.write('{"trial": ')            # killed mid-write
            raise Kill(fields["ask"])
        if calls is not None:
            calls.append((fields["ask"], S.config_id(cfg)))
        return standin_record(folder, cfg, "search", job, prov, fields)
    return score


def pre_records(folder, spec, first_cfg):
    """Steps 1 and 2 stood in: the step-1 configuration, and as step 2 the
    driver's first suggestion (so ask 0 must be a repeat of it) and two
    others."""
    standin_record(folder, spec.default("fake"), "step1", spec.job, PROV)
    for cfg in (first_cfg, cfg_of(readout="final", centring="none"),
                cfg_of(readout="patch_mean@2", tta="none",
                       centring="none", scaling="none")):
        standin_record(folder, cfg, "step2", spec.job, PROV)


def first_suggestion(spec, space):
    """Ask 0 by the independent walk and seed, on an empty study."""
    st = optuna.create_study(direction="maximize")
    st.sampler = indep_sampler("fake", 0)
    return indep_cfg("fake", indep_walk(st.ask(), space))


def records_equal(a, b):
    """Two backbones' records, as JSON, equal file by file."""
    fa = sorted(os.listdir(os.path.join(a, "trials")))
    fb = sorted(os.listdir(os.path.join(b, "trials")))
    if fa != fb:
        return False
    for f in fa:
        with open(os.path.join(a, "trials", f), encoding="utf-8") as x, \
                open(os.path.join(b, "trials", f), encoding="utf-8") as y:
            if json.load(x) != json.load(y):
                return False
    return True


# ------------------------------------------------------------------ 1 spec
def test_spec(tmp):
    print("1 spec")
    sp = S.Spec(SPEC, ROOT)
    check("the real spec loads; procedure.search as decided (11a-11c, 13)",
          sp.search == S.IMPLEMENTED_SEARCH and sp.search["trials"] == 500
          and sp.search["random_trials"] == 100
          and sp.search["optuna"] == "5.1.0" and sp.keep == 3)
    base = yaml.safe_load(open(SPEC, encoding="utf-8"))

    def refused(fn, text="procedure.search"):
        s = copy.deepcopy(base)
        fn(s)
        p = os.path.join(tmp, "broken.yaml")
        with open(p, "w", encoding="utf-8") as fh:
            yaml.safe_dump(s, fh, sort_keys=False)
        return raises(lambda: S.Spec(p, ROOT), S.SearchError, text)
    missed = [k for k in S.IMPLEMENTED_SEARCH if not refused(
        lambda s, k=k: s["procedure"]["search"].__setitem__(k, "other"))]
    check("every procedure.search field changed: refused (17)",
          not missed and len(S.IMPLEMENTED_SEARCH) == 17, str(missed))
    check("the replacement as decided (11b amended): random draws, the seed "
          "string, at most 100 draws",
          sp.search["duplicates"] == "replace_with_random_draw"
          and sp.search["replacement_seed"] == "first 4 bytes, big-endian, "
          "of sha256('{seed}|replace|{backbone}|{ask}|{draw}')"
          and sp.search["replacement_max_draws"] == 100)
    cases = {
        "a field added": lambda s: s["procedure"]["search"].__setitem__(
            "n_jobs", 1),
        "ask order changed": lambda s: s["procedure"]["search"].__setitem__(
            "ask_order", ["rule"] + [a for a in base["procedure"]["search"]
                                     ["ask_order"] if a != "rule"]),
        "constant liar on": lambda s: s["procedure"]["search"][
            "tpe_settings"].__setitem__("constant_liar", True),
        "400 asks": lambda s: s["procedure"]["search"].__setitem__(
            "trials", 400),
        "Optuna 5.0.0": lambda s: s["procedure"]["search"].__setitem__(
            "optuna", "5.0.0"),
        "duplicates counted and reused (11b before its amendment)":
            lambda s: s["procedure"]["search"].__setitem__(
                "duplicates", "count_and_reuse"),
        "1,000 replacement draws": lambda s: s["procedure"]["search"]
            .__setitem__("replacement_max_draws", 1000),
        "the replacement seed missing": lambda s: s["procedure"]["search"]
            .pop("replacement_seed"),
        "procedure.search missing": lambda s: s["procedure"].pop("search"),
    }
    for name, fn in cases.items():
        check(f"refused: {name}", refused(fn))
    check("refused: step 2's keep not a whole number", refused(
        lambda s: s["procedure"]["step2_readouts"].__setitem__("keep", 3.0),
        "keep"))


# ----------------------------------------------------------------- 2 space
def test_space(spec):
    print("2 space and encoding")
    sp = S.search_space(spec, "fake", READOUTS)
    hand = {"readout": ["cls@2", "patch_mean@2", "final"],
            "geometry": ["letterbox", "distort", "square_m00", "square_m10",
                         "average"],
            "enhancement": ["none", "clahe"], "tta": ["none", "mirror"],
            "rule": ["prototype", "lda", "probe", "mlp", "knn", "labelprop"],
            "probe_C": [0.1, 1.0, 10.0], "mlp_width_fraction": [0.25, 1.0],
            "mlp_alpha": [1e-5, 1e-4, 1e-3], "knn_T": [0.007, 0.07, 0.7],
            "labelprop_K": [10, 30, 100], "route": ["direct", "tree"],
            "prototype_T": [0.007, 0.07, 0.7], "centring": ["none", "survey"],
            "scaling": ["none", "whitening"]}
    check("the world's space by hand (readouts in the extraction spec's "
          "order, whatever order they are given in)",
          sp == hand and all(type(a) is type(b) for k in hand
                             for a, b in zip(sp[k], hand[k])))
    check("the same space for the readouts in another order",
          S.search_space(spec, "fake", list(reversed(READOUTS))) == sp)
    real = S.Spec(SPEC, ROOT)
    sig = S.search_space(real, "siglip2_naflex",
                         ["final", "patch_mean@24", "patch_mean@17"])
    check("SigLIP 2 (real spec): native in the extraction spec's place, then "
          "average; patch-mean readouts; no zero-shot until the text part",
          sig["geometry"] == ["letterbox", "distort", "native", "square_m00",
                              "square_m10", "average"]
          and sig["readout"] == ["patch_mean@17", "patch_mean@24", "final"]
          and "zeroshot" not in sig["rule"])
    for name, ro in {"two readouts": ["final", "cls@2"],
                     "four readouts": READOUTS + ["cls@1"],
                     "a readout twice": ["final", "final", "cls@2"],
                     "a readout not stored": ["final", "cls@2", "cls@9"],
                     "a string": "cls@2", "a number": ["final", "cls@2", 2]
                     }.items():
        check(f"readouts refused: {name}", raises(
            lambda: S.search_space(spec, "fake", ro), S.SearchError,
            "readout"))
    check("an unknown backbone refused", raises(
        lambda: S.search_space(spec, "nobody", READOUTS), S.SearchError,
        "backbone"))
    # parameters by hand
    cases = [
        (cfg_of(rule={"name": "prototype", "T": 0.7}, route="tree"),
         {"readout": "cls@2", "geometry": "square_m10", "enhancement": "none",
          "tta": "mirror", "rule": "prototype", "route": "tree",
          "prototype_T": 0.7, "centring": "survey", "scaling": "whitening"}),
        (cfg_of(rule={"name": "labelprop", "K": 30}, geometry="average"),
         {"readout": "cls@2", "geometry": "average", "enhancement": "none",
          "tta": "mirror", "rule": "labelprop", "labelprop_K": 30,
          "centring": "survey", "scaling": "whitening"}),
        (cfg_of(rule={"name": "mlp", "width_fraction": 1.0, "alpha": 1e-5},
                route="tree", centring="none"),
         {"readout": "cls@2", "geometry": "square_m10", "enhancement": "none",
          "tta": "mirror", "rule": "mlp", "mlp_width_fraction": 1.0,
          "mlp_alpha": 1e-5, "route": "tree", "centring": "none",
          "scaling": "whitening"}),
        (cfg_of(rule={"name": "knn", "T": 0.007}),
         {"readout": "cls@2", "geometry": "square_m10", "enhancement": "none",
          "tta": "mirror", "rule": "knn", "knn_T": 0.007, "route": "direct",
          "centring": "survey", "scaling": "whitening"}),
        (cfg_of(readout="final", tta="none"),
         {"readout": "final", "geometry": "square_m10", "enhancement": "none",
          "tta": "none", "rule": "prototype", "route": "direct",
          "centring": "survey", "scaling": "whitening"}),
    ]
    nt = spec.space["tree_route"]["not_for_rules"]
    for cfg, want in cases:
        got = S.encode(cfg, sp, nt)
        check(f"parameters by hand, in ask order: {cfg['rule']['name']} "
              f"{cfg['route']}", got == want and list(got) == list(want)
              and S.decode(got, "fake") == cfg)
    bad = {
        "a readout outside the three": (cfg_of(readout="cls@1"),
                                        "not in the search space"),
        "label propagation with route tree": (
            cfg_of(rule={"name": "labelprop", "K": 30}, route="tree"),
            "does not ask"),
        "prototype on the direct route with T": (
            cfg_of(rule={"name": "prototype", "T": 0.07}), "does not ask"),
        "a setting missing": (cfg_of(rule={"name": "probe"}), "lacks"),
    }
    for name, (cfg, text) in bad.items():
        check(f"encoding refused: {name}", raises(
            lambda: S.encode(cfg, sp, nt), S.SearchError, text))
    # every configuration, enumerated independently
    raw = yaml.safe_load(open(SPEC, encoding="utf-8"))
    for bb, arrays, geos, ro, n_want in (
            ("fake", spec.backbones["fake"]["arrays"],
             spec.backbones["fake"]["geometries"], READOUTS, 7920),
            ("siglip2_naflex", real.backbones["siglip2_naflex"]["arrays"],
             real.backbones["siglip2_naflex"]["geometries"],
             ["final", "patch_mean@24", "patch_mean@17"], 9504)):
        s_ = spec if bb == "fake" else real
        space = S.search_space(s_, bb, ro)
        cfgs, n_rr = enumerate_space(bb, arrays, geos, ro, raw)
        ok, ids = True, set()
        for c in cfgs:
            try:
                S.check_config(c, s_)
                p = S.encode(c, space, nt)
                ok &= (S.decode(p, bb) == c and list(p) == indep_names(c)
                       and indep_cfg(bb, p) == c)
            except S.SearchError:
                ok = False
            ids.add(S.config_id(c))
        check(f"{bb}: {n_want} configurations (3 readouts x {len(geos) + 1} "
              f"geometries x 2 x 2 x {n_rr} rule-route settings x 4, as "
              "decision 11b counted), each valid, its parameters those "
              "decision 11a asks, decoded back, each its own id",
              len(cfgs) == n_want and n_rr == 33 and ok
              and len(ids) == n_want)


# ----------------------------------------------------------------- 3 seeds
def test_seeds(spec, space):
    print("3 seeds")
    ok = all(S.tpe_seed(12345, bb, n) == indep_seed(bb, n) ==
             int(hashlib.sha256(f"12345|tpe|{bb}|{n}".encode()).hexdigest()
                 [:8], 16)
             for bb in ("fake", "clip_laion2b", "siglip2_naflex")
             for n in range(500))
    check("seeds rebuilt by two independent implementations (1,500 asks)",
          ok)
    check("seeds differ by backbone and ask, and fit Optuna's seed range",
          len({S.tpe_seed(12345, bb, n) for bb in ("a", "b")
               for n in range(500)}) == 1000
          and all(0 <= S.tpe_seed(12345, "a", n) < 2 ** 32
                  for n in range(500)))
    smp = S.tpe_sampler(spec, "fake", 7)
    check("the sampler: the spec's settings, seeded for its ask",
          smp._n_startup_trials == 100 and smp._multivariate is True
          and smp._group is True and smp._constant_liar is False
          and smp._random_sampler._rng.rng.randint(1 << 30) ==
          np.random.RandomState(indep_seed("fake", 7)).randint(1 << 30))
    # the random phase depends only on the ask's seed: the same suggestion
    # on an empty study and on one holding 60 trials
    hist = []
    st = optuna.create_study(direction="maximize")
    for n in range(60):
        st.sampler = indep_sampler("fake", n)
        t = st.ask()
        p = indep_walk(t, space)
        st.tell(t, standin_value(indep_cfg("fake", p))[0])
        hist.append(p)
    same = True
    for n in (0, 30, 59):
        e = S.rebuild_study([], space)
        e.sampler = S.tpe_sampler(spec, "fake", n)
        same &= S.ask_params(e, space, NO_TREE) == hist[n]
    check("random phase: ask n's suggestion depends only on n's seed", same)
    # replacement draws (11b amended, point 2)
    ok = all(S.replacement_seed(12345, bb, n, d) == indep_replace_seed(
        bb, n, d) == int(hashlib.sha256(f"12345|replace|{bb}|{n}|{d}"
                                        .encode()).hexdigest()[:8], 16)
             for bb in ("fake", "clip_laion2b", "siglip2_naflex")
             for n in range(500) for d in (1, 2, 3, 100))
    check("replacement seeds rebuilt by two independent implementations "
          "(6,000 draws)", ok)
    check("replacement seeds differ by ask and draw, from the TPE seeds, and "
          "fit Optuna's seed range", len(
              {S.replacement_seed(12345, "a", n, d) for n in range(200)
               for d in range(1, 6)}) == 1000
          and not ({S.replacement_seed(12345, "a", n, 1) for n in range(500)}
                   & {S.tpe_seed(12345, "a", n) for n in range(500)})
          and all(0 <= S.replacement_seed(12345, "a", n, 1) < 2 ** 32
                  for n in range(500)))
    check("a replacement draw equals an independent RandomSampler walk on a "
          "fresh study (asks 0, 99, 100, 499; draws 1-3)", all(
              S.replacement_draw(spec, "fake", n, d, space, NO_TREE) ==
              indep_draw("fake", n, d, space)
              for n in (0, 99, 100, 499) for d in (1, 2, 3)))
    ids = [S.config_id(indep_cfg("fake", indep_draw("fake", 7, d, space)))
           for d in (1, 2, 3, 4)]
    p, d = S.replace_suggestion(spec, "fake", 7, space, NO_TREE, {
        i: 0 for i in ids[:3]})
    p1, d1 = S.replace_suggestion(spec, "fake", 7, space, NO_TREE, {})
    check("the first draw not in the history is taken, its draw counted "
          "(draws 1-3 taken: draw 4; nothing taken: draw 1)",
          len(set(ids)) == 4 and d == 4 and p == indep_draw("fake", 7, 4, space)
          and d1 == 1 and p1 == indep_draw("fake", 7, 1, space))
    every = {S.config_id(c): 0 for c in enumerate_space(
        "fake", spec.backbones["fake"]["arrays"],
        spec.backbones["fake"]["geometries"], READOUTS, spec.raw)[0]}
    made = []
    real_draw = S.replacement_draw

    def spy(*a):
        made.append(a[3])
        return real_draw(*a)
    S.replacement_draw = spy
    try:
        stopped = raises(lambda: S.replace_suggestion(
            spec, "fake", 7, space, NO_TREE, every), S.SearchError,
            "100 replacement draws")
    finally:
        S.replacement_draw = real_draw
    check("every configuration of the space taken (7,920): the search stops "
          "with an error after exactly 100 draws", stopped and len(every)
          == 7920 and made == list(range(1, 101)))


# ---------------------------------------------------------------- 4 random
def shares_ok(rules, routes):
    """Each of the six rules within 1/6 +- 0.035 of the asks (about 3.4 SD
    at 1,200 asks), and the tree route within 1/2 +- 0.05 of the asks that
    have a route."""
    n = len(rules)
    c = Counter(rules)
    r = [x for x in routes if x is not None]
    return (len(c) == 6 and all(abs(v / n - 1 / 6) <= 0.035
                                for v in c.values())
            and abs(r.count("tree") / len(r) - 0.5) <= 0.05), c


def test_random(spec, space):
    print("4 random phase")
    rules, routes = [], []
    for i in range(1200):
        st = S.rebuild_study([], space)
        st.sampler = S.tpe_sampler(spec, f"bb{i // 100}", i % 100)
        p = S.ask_params(st, space, NO_TREE)
        rules.append(p["rule"])
        routes.append(p.get("route"))
    ok, c = shares_ok(rules, routes)
    check("random phase over 1,200 seeded asks: each rule about a sixth, the "
          "tree route about half (prototype's T does not raise it)", ok,
          str(dict(c)))
    rules, routes = [], []
    for i in range(1200):
        p = S.replacement_draw(spec, "fake", i // 3, 1 + i % 3, space,
                               NO_TREE)
        rules.append(p["rule"])
        routes.append(p.get("route"))
    ok, c = shares_ok(rules, routes)
    check("replacement draws over 1,200 seeds: the same shares (the random "
          "phase's distribution)", ok, str(dict(c)))
    # negative control: one flat list of rule x route x setting (11a, set
    # aside) weights the random phase by each rule's number of settings
    flat = [("prototype", "direct")] + [("prototype", "tree")] * 3
    for r, n in (("lda", 1), ("probe", 3), ("mlp", 6), ("knn", 3)):
        flat += [(r, "direct")] * n + [(r, "tree")] * n
    flat += [("labelprop", None)] * 3
    rng = np.random.default_rng(0)
    pick = [flat[i] for i in rng.integers(0, len(flat), 1200)]
    bad, c2 = shares_ok([r for r, _ in pick], [ro for _, ro in pick])
    check("negative control: a flat encoding fails the same check",
          not bad and len(flat) == 33, str(dict(c2)))


# ---------------------------------------------------------------- 5 search
def test_search(spec, space, tmp):
    print("5 a whole search (stand-in scorer)")
    folder = os.path.join(tmp, "A", "fake")
    first = first_suggestion(spec, space)
    pre_records(folder, spec, first)
    calls = []
    done = S.run_search(spec, "fake", READOUTS, folder, PROV,
                        standin_scorer(folder, spec.job, PROV, calls))
    recs = S.read_records(folder)
    srch = [r for r in recs if r["step"] == "search"]
    check("500 asks, numbered 0..499 in trial order, after steps 1-2",
          len(srch) == 500 and [r["search"]["ask"] for r in srch]
          == list(range(500)) and [r["trial"] for r in srch]
          == list(range(4, 504)) and done["asks"] == 500
          and done["scored"] + done["step_reuses"] == 500)
    valid, names = True, True
    for r in srch:
        valid &= not raises(lambda: S.check_config(r["config"], spec))
        names &= sorted(r["search"]["params"]) == sorted(
            indep_names(r["config"]))
    check("every sampled configuration valid", valid)
    check("each setting only where it applies (route never for label "
          "propagation; prototype's T only on the tree route; a rule's "
          "settings only for it)", names)
    check("each record: its readouts and its ask's seed (independent "
          "implementation)", all(
              r["search"]["readouts"] == ["cls@2", "patch_mean@2", "final"]
              and r["search"]["seed"] == indep_seed("fake", r["search"]
                                                    ["ask"]) for r in srch))
    # the independent search: its own history, walk, seeds, values and
    # replacement draws; steps 1-2 only spare a recomputation
    steps = {S.config_id(r["config"]): float(np.mean(standin_value(
        r["config"]))) for r in recs if r["step"] != "search"}
    hist, taken, same, first_diff = [], {}, True, None
    for n, r in enumerate(srch):
        st = indep_history_study(hist, space)
        st.sampler = indep_sampler("fake", n)
        sugg = indep_walk(st.ask(), space)
        want = {}
        cid = S.config_id(indep_cfg("fake", sugg))
        p = sugg
        if cid in taken:
            d = 1
            while True:
                p = indep_draw("fake", n, d, space)
                if S.config_id(indep_cfg("fake", p)) not in taken:
                    break
                d += 1
            want = {"params": sugg, "repeat_of": taken[cid], "draws": d}
        cfg = indep_cfg("fake", p)
        ok = (cfg == r["config"] and p == r["search"]["params"]
              and r["search"].get("replaced", {}) == want)
        if not ok and first_diff is None:
            first_diff = n
        same &= ok
        taken[S.config_id(cfg)] = 4 + n
        hist.append((p, steps.get(S.config_id(cfg),
                                  float(np.mean(standin_value(cfg))))))
    check("every ask equals an independent search's: its suggestion, and, "
          "where the suggestion was already in the history, its replacement "
          "draws (11b amended)", same, f"first difference at ask "
          f"{first_diff}")
    rpl = [r for r in srch if "replaced" in r["search"]]
    rand = sum(r["search"]["ask"] < 100 for r in rpl)
    by = {r["trial"]: r for r in recs}
    check("suggestions already in the history replaced: each names an "
          "earlier search trial of the suggested configuration", rpl
          and done["replaced"] == len(rpl) and all(
              r["search"]["replaced"]["repeat_of"] < r["trial"]
              and by[r["search"]["replaced"]["repeat_of"]]["step"] == "search"
              and by[r["search"]["replaced"]["repeat_of"]]["config"] ==
              S.decode(r["search"]["replaced"]["params"], "fake")
              and r["search"]["replaced"]["draws"] >= 1 for r in rpl))
    check("500 distinct configurations in the search",
          len({r["config_id"] for r in srch}) == 500)
    rep = [r for r in srch if "repeat_of" in r]
    first_of = {}
    for r in recs:
        first_of.setdefault(r["config_id"], r["trial"])
    check("ask 0 reuses step 2's trial of the same configuration",
          srch[0].get("repeat_of") == 1 and srch[0]["config"] == first)
    check("reuses: no numbers, each naming the earliest trial of its "
          "configuration, a step-1 or step-2 trial", rep and all(
              "scores" not in r and r["repeat_of"] == first_of[r["config_id"]]
              and by[r["repeat_of"]]["step"] in ("step1", "step2")
              for r in rep) and len(rep) == done["step_reuses"])
    new = [(r["search"]["ask"], r["config_id"]) for r in srch
           if "repeat_of" not in r]
    check("the scorer called once for each new configuration, never for a "
          "reuse", calls == new and len({c for _, c in calls}) == len(calls)
          and len(calls) == done["scored"])
    print(f"    ({len(new)} configurations scored, {len(rep)} reusing step 1 "
          f"or 2, {len(rpl)} suggestions replaced: {rand} in the random "
          f"phase, {len(rpl) - rand} after it; draws "
          f"{dict(sorted(Counter(r['search']['replaced']['draws'] for r in rpl).items()))})")
    hist2 = S.search_history(recs, spec, "fake", space)
    study = S.rebuild_study([(p, v) for _, p, v in hist2], space)
    ft = study.trials
    ok = len(ft) == 500 and all(
        t.number == n and t.state == optuna.trial.TrialState.COMPLETE
        and t.params == r["search"]["params"]
        and t.distributions == {k: optuna.distributions.
                                CategoricalDistribution(space[k])
                                for k in r["search"]["params"]}
        and t.value == by[r.get("repeat_of", r["trial"])]["scores"]
        ["mean_balanced"] for n, (t, r) in enumerate(zip(ft, srch)))
    check("the study rebuilt from the JSON records equals the history "
          "(search trials only; a reuse told its step trial's value)", ok)
    check("... and equals the independent search's history",
          [t.params for t in ft] == [p for p, _ in hist]
          and [t.value for t in ft] == [v for _, v in hist])
    # a random-phase suggestion already in the history is replaced (point 1):
    # ask 10's suggestion depends only on its seed (group 3), so plant it as
    # ask 9's configuration
    R10 = indep_walk(optuna.create_study(
        direction="maximize", sampler=indep_sampler("fake", 10)).ask(),
        space)
    c10 = indep_cfg("fake", R10)
    G = os.path.join(tmp, "G", "fake")
    os.makedirs(os.path.join(G, "trials"))
    for f in sorted(os.listdir(os.path.join(folder, "trials")))[:13]:
        shutil.copy(os.path.join(folder, "trials", f), os.path.join(G, "trials"))
    planted_ok = c10 not in [r["config"] for r in recs[:13]]
    standin_record(G, c10, "search", spec.job, PROV, {
        "ask": 9, "params": R10, "readouts": ["cls@2", "patch_mean@2",
                                             "final"],
        "seed": indep_seed("fake", 9)}, trial=13)
    attempt(lambda: S.run_search(spec, "fake", READOUTS, G, PROV,
                                 standin_scorer(G, spec.job, PROV,
                                                kill_at=11)))
    a10 = [r for r in S.read_records(G) if r["step"] == "search"
           and r["search"]["ask"] == 10]
    d10 = 1
    while S.config_id(indep_cfg("fake", indep_draw("fake", 10, d10, space))) \
            in {S.config_id(r["config"]) for r in S.read_records(G)
                if r["trial"] <= 13 and r["step"] == "search"}:
        d10 += 1
    check("a random-phase suggestion already in the history (planted as ask "
          "9): replaced at ask 10, naming trial 13", planted_ok and a10
          and a10[0]["search"].get("replaced") == {
              "params": R10, "repeat_of": 13, "draws": d10}
          and a10[0]["config"] == indep_cfg("fake", indep_draw(
              "fake", 10, d10, space)))
    # a configuration scored on another job (WP27's test scoring) is not a
    # repeat: the driver scores it on the search's job
    N = [r["search"]["ask"] for r in srch if r["search"]["ask"] >= 100
         and "repeat_of" not in r][0]
    D = os.path.join(tmp, "D", "fake")
    os.makedirs(os.path.join(D, "trials"))
    for f in sorted(os.listdir(os.path.join(folder, "trials")))[:4 + N]:
        shutil.copy(os.path.join(folder, "trials", f),
                    os.path.join(D, "trials"))
    standin_record(D, srch[N]["config"], "step1", "main-test", PROV)
    _, err = attempt(lambda: S.run_search(
        spec, "fake", READOUTS, D, PROV,
        standin_scorer(D, spec.job, PROV, kill_at=N)))
    check("a configuration scored on another job: scored anew on the "
          "search's job, not recorded as a repeat", err is not None
          and f"Kill: {N}" in err and sum(
              r["step"] == "search" for r in S.read_records(D)) == N)
    # one configuration with two scored records (a rerun, part 4): a repeat
    # names the earliest
    E = os.path.join(tmp, "E", "fake")
    standin_record(E, spec.default("fake"), "step1", spec.job, PROV)
    standin_record(E, first, "step2", spec.job, PROV)
    standin_record(E, first, "rerun", spec.job, PROV)
    attempt(lambda: S.run_search(spec, "fake", READOUTS, E, PROV,
                                 standin_scorer(E, spec.job, PROV,
                                                kill_at=1)))
    srchE = [r for r in S.read_records(E) if r["step"] == "search"]
    check("a configuration scored twice (step 2, then a rerun): the repeat "
          "names the earliest", len(srchE) == 1
          and srchE[0].get("repeat_of") == 1)
    return folder


# ---------------------------------------------------------------- 6 resume
CHILD = "--child"


def child(path):
    """Run in a separate process (group 6): resume the search. Its
    arguments come in a JSON file (no quoting of paths on a command line)."""
    with open(path, encoding="utf-8") as fh:
        a = json.load(fh)
    spec = S.Spec(a["spec"], a["root"])
    S.run_search(spec, "fake", a["readouts"], a["folder"], a["prov"],
                 standin_scorer(a["folder"], spec.job, a["prov"]))


def test_resume(spec, space, run, root, tmp, A):
    print("6 resume")
    B = os.path.join(tmp, "B", "fake")
    pre_records(B, spec, first_suggestion(spec, space))
    kills = []
    for at, part in ((50, False), (250, False), (400, True)):
        _, err = attempt(lambda: S.run_search(
            spec, "fake", READOUTS, B, PROV,
            standin_scorer(B, spec.job, PROV, kill_at=at, leave_part=part)))
        n = sum(r["step"] == "search" for r in S.read_records(B))
        kills.append((err is not None and "Kill" in err, n))
    parts = [f for f in os.listdir(os.path.join(B, "trials"))
             if f.endswith(".part")]
    check("killed in the random phase, in the TPE phase and mid-trial (a "
          ".part left)", [k for k, _ in kills] == [True] * 3
          and 50 <= kills[0][1] < 100 and 100 <= kills[1][1] < 400
          and kills[2][1] >= 400 and len(parts) == 1, str(kills))
    env = dict(os.environ, PYTHONHASHSEED="1")
    arg = os.path.join(tmp, "child.json")
    with open(arg, "w", encoding="utf-8") as fh:
        json.dump({"spec": run["spec"], "root": root, "folder": B,
                   "readouts": READOUTS, "prov": PROV}, fh)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), CHILD,
                        arg], env=env, capture_output=True, text=True)
    check("resumed in another process, under another hash seed",
          p.returncode == 0, p.stderr[-300:])
    check("the .part discarded", not any(
        f.endswith(".part") for f in os.listdir(os.path.join(B, "trials"))))
    check("records identical to the uninterrupted search's", records_equal(
        A, B))
    # negative control: the comparison sees one changed record
    C = os.path.join(tmp, "C", "fake")
    shutil.copytree(B, C)
    last = sorted(os.listdir(os.path.join(C, "trials")))[-1]
    with open(os.path.join(C, "trials", last), encoding="utf-8") as fh:
        rec = json.load(fh)
    rec["search"]["seed"] += 1
    with open(os.path.join(C, "trials", last), "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    check("negative control: the comparison sees one changed record",
          not records_equal(A, C))
    calls = []
    done = S.run_search(spec, "fake", READOUTS, B, PROV,
                        standin_scorer(B, spec.job, PROV, calls))
    check("a finished search asks nothing more", done["asks"] == 0
          and not calls and records_equal(A, B))
    # a .part the replay would not overwrite (a killed trial's own .part is
    # rewritten under the same name when its ask is replayed)
    stray = [os.path.join(B, "trials", "00999_" + "0" * 64 + ".json.part"),
             os.path.join(B, "trials_index.csv.part")]
    for f in stray:
        with open(f, "w") as fh:
            fh.write("{")
    done = S.run_search(spec, "fake", READOUTS, B, PROV,
                        standin_scorer(B, spec.job, PROV))
    check(".part files discarded on resume, listed, in the backbone's "
          "folder and trials", sorted(done["discarded"]) == sorted(
              os.path.basename(f) for f in stray)
          and not any(os.path.exists(f) for f in stray)
          and records_equal(A, B))


# -------------------------------------------------------------- 7 refusals
def _copy(A, tmp, name, edit=None, trial=None):
    """A copy of search A's folder, one record edited."""
    d = os.path.join(tmp, "refuse", name, "fake")
    shutil.copytree(A, d)
    if edit is not None:
        f = [x for x in sorted(os.listdir(os.path.join(d, "trials")))
             if x.startswith(f"{trial:05d}_")][0]
        p = os.path.join(d, "trials", f)
        with open(p, encoding="utf-8") as fh:
            rec = json.load(fh)
        edit(rec)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(rec, fh)
    return d


def _resume(spec, d, readouts=READOUTS, prov=PROV):
    return S.run_search(spec, "fake", readouts, d, prov,
                        standin_scorer(d, spec.job, prov))


def test_refusals(spec, A, tmp):
    print("7 refusals")
    real = optuna.__version__
    optuna.__version__ = "5.0.0"
    try:
        check("Optuna other than the spec's 5.1.0: refused", raises(
            lambda: _resume(spec, _copy(A, tmp, "optuna")), S.SearchError,
            "not the spec's"))
    finally:
        optuna.__version__ = real
    cases = {
        "a record from another commit": (
            lambda r: r["provenance"].__setitem__("commit", "def456"), 100,
            "commit"),
        "a step-1 record from another commit": (
            lambda r: r["provenance"].__setitem__("commit", "def456"), 0,
            "commit"),
        "a record made with another Optuna version": (
            lambda r: r["provenance"]["versions"].__setitem__("optuna",
                                                              "5.0.0"),
            100, "Optuna 5.0.0"),
        "a search trial not made by the driver": (
            lambda r: r.pop("search"), 120, "not made by the driver"),
        "a search trial's driver fields incomplete": (
            lambda r: r["search"].pop("seed"), 120, "not made by the driver"),
        "asks out of order": (
            lambda r: r["search"].__setitem__("ask", 7), 120, "ask 7"),
        "a seed tampered": (
            lambda r: r["search"].__setitem__("seed", 1), 120, "seed"),
        "parameters tampered": (
            lambda r: r["search"]["params"].__setitem__(
                "enhancement",
                "none" if r["config"]["enhancement"] == "clahe" else "clahe"),
            120, "parameters differ"),
        "other readouts recorded": (
            lambda r: r["search"].__setitem__("readouts",
                                              ["cls@1", "cls@2", "final"]),
            120, "asked over readouts"),
    }
    recs = S.read_records(A)
    named = {r["repeat_of"] for r in recs if "repeat_of" in r}
    lone = [r["trial"] for r in recs if r["step"] == "search" and r["trial"]
            >= 100 and "repeat_of" not in r and r["trial"] not in named][0]
    cases["a search trial on another job"] = (
        lambda r: r.__setitem__("job", "main-test"), lone, "not this")
    for name, (edit, trial, text) in cases.items():
        check(f"refused: {name}", raises(
            lambda: _resume(spec, _copy(A, tmp, name, edit, trial)),
            S.SearchError, text))
    probe = [r for r in recs if r["trial"] >= 100 and "repeat_of" not in r
             and r["trial"] not in named and r["config"]["rule"]["name"]
             == "probe" and r["config"]["rule"]["C"] in (1.0, 10.0)][0]
    d = _copy(A, tmp, "type")
    os.remove(S.trial_path(d, probe["trial"], probe["config_id"]))
    bad = copy.deepcopy(probe)
    bad["config"]["rule"]["C"] = int(bad["config"]["rule"]["C"])
    bad["config_id"] = S.config_id(bad["config"])
    S.write_record(d, bad)
    check("refused: a recorded configuration of the wrong type (C as a whole "
          "number, its id recomputed)", raises(lambda: _resume(spec, d),
                                               S.SearchError, "must be float"))
    d = _copy(A, tmp, "readouts")
    check("refused: resumed with other readouts", raises(
        lambda: _resume(spec, d, ["cls@1", "cls@2", "final"]), S.SearchError,
        "asked over readouts"))
    check("refused: provenance without this Optuna version", raises(
        lambda: _resume(spec, d, prov={"commit": "abc123"}), S.SearchError,
        "Optuna"))
    d = _copy(A, tmp, "more")
    recs = S.read_records(d)
    last = recs[-1]
    extra = dict(last, trial=last["trial"] + 1,
                 search=dict(last["search"], ask=500,
                             seed=indep_seed("fake", 500)))
    S.write_record(d, extra)
    n_before = len(os.listdir(os.path.join(d, "trials")))
    check("refused: more than 500 asks recorded, before any further ask "
          "(nothing written)", raises(
              lambda: _resume(spec, d), S.SearchError, "more than 500")
          and len(os.listdir(os.path.join(d, "trials"))) == n_before)
    d = _copy(A, tmp, "complete")
    open(os.path.join(d, "search_manifest.json"), "w").close()
    check("refused: a complete backbone", raises(
        lambda: _resume(spec, d), S.SearchError, "complete"))
    # a malformed `replaced` (11b amended)
    rpl = [r for r in S.read_records(A) if "replaced" in r.get("search", {})]
    t = rpl[len(rpl) // 2]["trial"]
    xcases = {
        "replaced without its draws": lambda r: r["search"]["replaced"].pop(
            "draws"),
        "replaced with a field added": lambda r: r["search"]["replaced"]
            .__setitem__("why", "x"),
        "replaced with 0 draws": lambda r: r["search"]["replaced"]
            .__setitem__("draws", 0),
        "replaced with 101 draws": lambda r: r["search"]["replaced"]
            .__setitem__("draws", 101),
        "replaced with draws True": lambda r: r["search"]["replaced"]
            .__setitem__("draws", True),
        "replaced with draws 2.0": lambda r: r["search"]["replaced"]
            .__setitem__("draws", 2.0),
        "replaced with parameters not a mapping": lambda r: r["search"][
            "replaced"].__setitem__("params", ["readout"]),
        "replaced naming a trial as text": lambda r: r["search"]["replaced"]
            .__setitem__("repeat_of", "12"),
        "replaced not a mapping": lambda r: r["search"].__setitem__(
            "replaced", 3),
    }
    for name, edit in xcases.items():
        check(f"refused: {name}", raises(
            lambda: _resume(spec, _copy(A, tmp, name, edit, t)),
            S.SearchError, "`replaced` is not as the driver writes it"))
    check("refused: a search trial with a field other than `replaced` added",
          raises(lambda: _resume(spec, _copy(
              A, tmp, "extra", lambda r: r["search"].__setitem__("why", 1),
              t)), S.SearchError, "not made by the driver"))
    # repeats that are not repeats (read_records), on ask 0's reuse of step
    # 2's trial 1
    rp = [r for r in S.read_records(A) if "repeat_of" in r][0]
    orig = rp["repeat_of"]
    rcases = {
        "names a later trial": (lambda r: r.__setitem__(
            "repeat_of", r["trial"] + 1), "earlier scored"),
        "names a missing trial": (lambda r: r.__setitem__(
            "repeat_of", 99999), "earlier scored"),
        "names another configuration": (lambda r: r.__setitem__(
            "repeat_of", 0), "earlier scored"),
        "names a repeat": (None, "earlier scored"),
        "names a trial on another job": (None, "earlier scored"),
        "holds numbers": (lambda r: r.__setitem__("scores", {}), "no numbers"),
    }
    check("the reuse used for these cases: ask 0, step 2's trial 1, another "
          "configuration at trial 0", rp["search"]["ask"] == 0 and orig == 1
          and S.read_records(A)[0]["config_id"] != rp["config_id"])
    for name, (edit, text) in rcases.items():
        if name == "names a repeat":
            # a later scored search record rewritten as a repeat of the
            # reuse (under its own name, so only repeat_of is wrong)
            d = _copy(A, tmp, name)
            later = [r for r in S.read_records(d) if r["trial"] > rp["trial"]
                     and "repeat_of" not in r][5]
            os.remove(S.trial_path(d, later["trial"], later["config_id"]))
            S.write_record(d, {"trial": later["trial"], "step": "search",
                               "job": spec.job, "config": rp["config"],
                               "config_id": rp["config_id"],
                               "repeat_of": rp["trial"],
                               "search": later["search"],
                               "provenance": later["provenance"]})
        elif name == "names a trial on another job":
            d = _copy(A, tmp, name, lambda r: r.__setitem__(
                "job", "main-test"), orig)
        else:
            d = _copy(A, tmp, name, edit, rp["trial"])
        check(f"repeat refused: {name}", raises(
            lambda: S.read_records(d), S.SearchError, text))
    d = _copy(A, tmp, "no scores", lambda r: r.pop("scores"), orig)
    check("refused: a scored record without its numbers", raises(
        lambda: S.read_records(d), S.SearchError, "no scores"))


# ----------------------------------------------------------------- 8 index
def test_index(spec, tmp):
    print("8 index, winner and ties with repeats (by hand)")
    folder = os.path.join(tmp, "hand", "fake")
    A_ = [0.50, 0.52, 0.51, 0.50, 0.53, 0.49, 0.50, 0.52, 0.51, 0.50]
    B_ = [0.60, 0.61, 0.62, 0.60, 0.61, 0.59, 0.60, 0.62, 0.61, 0.60]
    C_ = [0.60, 0.60, 0.62, 0.61, 0.60, 0.59, 0.61, 0.61, 0.61, 0.60]
    cfgs = {"A": cfg_of(tta="none"), "B": cfg_of(), "C": cfg_of(
        centring="none")}

    def scored(n, key, areas, step):
        S.write_record(folder, {
            "trial": n, "step": step, "job": spec.job, "config": cfgs[key],
            "config_id": S.config_id(cfgs[key]),
            "scores": {"areas_balanced": areas, "mean_balanced":
                       float(np.mean(areas)), "sd_balanced": 0.0,
                       "mean_crop": 0.0, "sd_crop": 0.0},
            "provenance": PROV})

    def repeat(n, key, of):
        S.write_record(folder, {
            "trial": n, "step": "search", "job": spec.job,
            "config": cfgs[key], "config_id": S.config_id(cfgs[key]),
            "repeat_of": of, "provenance": PROV})
    scored(0, "A", A_, "step1")
    scored(1, "B", B_, "step2")
    repeat(2, "B", 1)
    scored(3, "C", C_, "search")
    repeat(4, "A", 0)
    # by hand: means A 0.508, B 0.606, C 0.605; B - C = 0, 0.01, 0, -0.01,
    # 0.01, 0, -0.01, 0.01, 0, 0: mean 0.001, SD 0.007379 (n - 1), SE
    # 0.002333; 0.001 < 2 SE, so C is tied with B. B - A: mean 0.098, far
    # above 2 SE, so A is not.
    win, tied = S.winner_and_ties(folder, spec.job)
    check("the winner and its ties by hand, repeats left out (each "
          "configuration once)", win["trial"] == 1
          and [t["trial"] for t in tied] == [3])
    with open(S.write_index(folder), encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    hand = [S.INDEX_COLUMNS,
            ["0", "step1", S.config_id(cfgs["A"]), "", repr(0.508)],
            ["1", "step2", S.config_id(cfgs["B"]), "", repr(0.606)],
            ["2", "search", S.config_id(cfgs["B"]), "1", ""],
            ["3", "search", S.config_id(cfgs["C"]), "", repr(0.605)],
            ["4", "search", S.config_id(cfgs["A"]), "0", ""]]
    got = [r[:5] for r in rows]
    check("trials_index.csv by hand: a repeat names its trial, numbers empty",
          rows[0] == ["trial", "step", "config_id", "repeat_of",
                      "mean_balanced", "sd_balanced", "mean_crop", "sd_crop"]
          and [g[:4] for g in got] == [h[:4] for h in hand]
          and all(abs(float(g[4]) - float(h[4])) < 1e-12 if h[4] else
                  g[4] == "" and r[5:] == ["", "", ""]
                  for g, h, r in zip(got[1:], hand[1:], rows[1:])))


# ---------------------------------------------------------------- 9 wiring
def test_wiring(spec, space, run, root, tmp, A):
    print("9 wiring: the real scorer, run.py")
    job = S.Job(spec, run, spec.job)
    rt = S.job_route(spec, run, job)
    vec = S.Vectors(spec, run)
    folder = os.path.join(tmp, "real", "fake")
    score = S.trial_scorer(spec, job, vec, folder, PROV, "cpu", rt)
    f1 = {"ask": 0, "params": {}, "readouts": [], "seed": 0}
    rec = score(cfg_of(rule={"name": "prototype"}), f1)
    tree = score(cfg_of(rule={"name": "prototype", "T": 0.07},
                        route="tree"), dict(f1, ask=1))
    raw = S.read_records(folder)
    check("the real scorer: run_trial on the search step, the driver's "
          "fields kept, real numbers, on both routes",
          [r["search"] for r in raw] == [f1, dict(f1, ask=1)]
          and [r["step"] for r in raw] == ["search", "search"]
          and len(rec["scores"]["areas_balanced"]) == 10
          and tree["config"]["route"] == "tree"
          and rec["scores"]["mean_balanced"] != tree["scores"]
          ["mean_balanced"])
    check("the real scorer refuses a configuration already scored", raises(
        lambda: score(cfg_of(rule={"name": "prototype"}), f1),
        S.SearchError, "already scored"))
    # a step-2 record scored for real is reused at ask 0, never rescored
    first = first_suggestion(spec, space)
    f2 = os.path.join(tmp, "real2", "fake")
    s2, _ = S.run_trial(first, "step2", spec, job, vec, f2, PROV, "cpu", rt)
    calls = []

    def stop(cfg, fields):
        calls.append(fields["ask"])
        raise Kill(fields["ask"])
    _, err = attempt(lambda: S.run_search(spec, "fake", READOUTS, f2, PROV,
                                          stop))
    recs = S.read_records(f2)
    asks = [r for r in recs if r["step"] == "search"]
    hist = S.search_history(recs, spec, "fake", space)
    check("a real step-2 record: ask 0 records it as a repeat, its numbers "
          "told to Optuna, nothing recomputed",
          err is not None and asks and asks[0].get("repeat_of") ==
          s2["trial"] and "scores" not in asks[0] and calls and calls[0] >= 1
          and hist[0][2] == s2["scores"]["mean_balanced"])
    # run.py
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_search"))
    import importlib
    R = importlib.import_module("run")
    out = os.path.join(tmp, "entry")
    os.makedirs(os.path.join(out, "fake"))
    rp = os.path.join(tmp, "run_entry.yaml")
    with open(rp, "w", encoding="utf-8") as fh:
        yaml.safe_dump(dict(run, out=out), fh)
    real_gs = R.git_state
    R.git_state = lambda r: {"commit": "abc123", "dirty": False,
                             "status": [], "diff": None}
    real = (S.step2_choice, S.score_trial, S.Vectors, S.close_search)
    try:
        check("run.py --search refused until step 2 is complete, nothing "
              "written", raises(
                  lambda: R.main(["--run", rp, "--search", "--backbone",
                                  "fake"]), SystemExit,
                  "step 2 is not complete")
              and not os.listdir(os.path.join(out, "fake")))
        check("run.py --search refused without --backbone", raises(
            lambda: R.main(["--run", rp, "--search"]), SystemExit,
            "--backbone"))
        # step 2 stood in; the search resumed from A's first 80 asks
        dst = os.path.join(out, "fake", "trials")
        os.makedirs(dst)
        for f in sorted(os.listdir(os.path.join(A, "trials")))[:84]:
            shutil.copy(os.path.join(A, "trials", f), dst)
        got = []

        def fake_score(cfg, spec_, job_, X, device="cpu", route=None):
            got.append((cfg["route"], route, X))
            a = np.array(standin_value(cfg))
            return ({"areas_balanced": a, "areas_crop": a,
                     "mean_balanced": float(a.mean()),
                     "sd_balanced": float(a.std(ddof=1)),
                     "mean_crop": float(a.mean()),
                     "sd_crop": float(a.std(ddof=1))}, {k: 0.0 for k in
                                                        job_.ks})

        class NoVectors:
            def __init__(self, *a):
                pass

            def __call__(self, cfg, job_):
                return "no vectors"
        closed = []

        def spy_close(spec_, backbone, folder, prov, rescore, predict,
                      log=None):
            closed.append((backbone, folder, len(S.read_records(folder)),
                           callable(rescore), callable(predict)))
            return {"passed": True, "path": "spy"}
        S.step2_choice = lambda folder, spec_, backbone: list(READOUTS)
        S.score_trial = fake_score
        S.Vectors = NoVectors
        S.close_search = spy_close
        buf = io.StringIO()
        with redirect_stdout(buf):
            R.main(["--run", rp, "--search", "--backbone", "fake"])
        recs = S.read_records(os.path.join(out, "fake"))
        a = [r for r in S.read_records(A) if r["step"] == "search"]
        b = [r for r in recs if r["step"] == "search"]
        check("run.py --search, step 2 stood in: resumed from 80 asks, the "
              "last 420 suggestions equal to the uninterrupted search's",
              len(recs) == 504 and [(r["search"], r["config"],
                                     r.get("repeat_of")) for r in b]
              == [(r["search"], r["config"], r.get("repeat_of")) for r in a]
              and "420 asks this run" in buf.getvalue()
              and "suggestions replaced" in buf.getvalue()
              and "all 500 asks recorded" in buf.getvalue())
        check("... then the manifest, once, after the 500th ask (code part "
              "4)", closed == [("fake", os.path.join(out, "fake"), 504, True,
                                True)] and "search complete" in buf.getvalue())
        S.close_search = lambda *a, **k: {"passed": False, "path": "spy.json"}
        check("... a failed manifest stops run.py, naming its report", raises(
            lambda: R.main(["--run", rp, "--search", "--backbone", "fake"]),
            SystemExit, "MANIFEST CHECKS FAILED: see spy.json"))
        new = [r for r in b[80:] if "repeat_of" not in r]
        tree = [g for g in got if g[0] == "tree"]
        check("... scored through run_trial with run.py's provenance "
              "(commit, Optuna's version), the vectors, and the job's tree "
              "route for tree configurations",
              new and len(got) == len(new) and tree
              and all(r["provenance"]["commit"] == "abc123"
                      and r["provenance"]["versions"]["optuna"] ==
                      optuna.__version__ and "scores" in r for r in new)
              and all(isinstance(rt_, S.classify.RouteTree)
                      for _, rt_, _ in tree)
              and all(x == "no vectors" for _, _, x in got)
              and os.path.exists(os.path.join(out, "fake",
                                              "trials_index.csv")),
              f"{len(new)} scored, {len(tree)} on the tree route")
    finally:
        R.git_state = real_gs
        S.step2_choice, S.score_trial, S.Vectors, S.close_search = real


def main():
    if len(sys.argv) > 2 and sys.argv[1] == CHILD:
        child(sys.argv[2])
        return
    import warnings
    warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    tmp = tempfile.mkdtemp(prefix="search_driver_")
    try:
        guarded("1 spec", lambda: test_spec(tmp))
        got, err = attempt(lambda: build(os.path.join(tmp, "world")))
        check("the shared world builds", err is None, err or "")
        if err:
            return
        run, root, _ = got
        spec = S.Spec(run["spec"], root)
        space = S.search_space(spec, "fake", READOUTS)
        guarded("2 space", lambda: test_space(spec))
        guarded("3 seeds", lambda: test_seeds(spec, space))
        guarded("4 random", lambda: test_random(spec, space))
        A, err = attempt(lambda: test_search(spec, space, tmp))
        if err:
            check("5 search: ran to the end", False, err)
            return
        guarded("6 resume", lambda: test_resume(spec, space, run, root, tmp,
                                                A))
        guarded("7 refusals", lambda: test_refusals(spec, A, tmp))
        guarded("8 index", lambda: test_index(spec, tmp))
        guarded("9 wiring", lambda: test_wiring(spec, space, run, root, tmp,
                                                A))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
        sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
