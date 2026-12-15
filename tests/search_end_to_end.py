#!/usr/bin/env python3
"""The end-to-end planted search (schedule WP25; project doc "WP25 config
decisions": decision 14 as amended 9 December 2026, and "WP25b code", part
5's four points; rerun under decision 11b as amended 14 December 2026, "11b
amended: the code", point 4). Not a gate test (it takes hours): run once on
the workstation from a clean commit, its summary recorded in the WP25 doc,
and again whenever the driver or the closing code changes.

    python tests/search_end_to_end.py --out <empty folder outside the repo>
    python tests/search_end_to_end.py --check-only <that folder>

Everything for real (no stand-in scorer), through experiments/v3_search/
run.py itself, on the shared made-up world (tests/search_world.py) built
with its two copied geometries drawn on their own (copies=False), so no
configuration ties exactly with the planted one:

  A  run.py --step1, --step2, --search: the whole procedure, uninterrupted
     (step 1; step 2's 20 configurations; the 500 asks with 100 random; the
     reruns, the winner's record and the search manifest).
  B  the same, the search killed three times, each a hard exit (os._exit)
     of its own process with no clean-up, and resumed by the same command:
       between  just after the 50th ask's record and index (random phase)
       scoring  inside the scoring of the first new configuration at or
                after ask 250 (TPE phase)
       write    inside the write of the first record at or after ask 400,
                after its .part is written and before its rename, so a
                genuine .part holding the real record is left
     then run.py --search once more, to the manifest.

A and B run side by side, each in its own folder (cwd), from one run.yaml
whose `out` is relative, so both runs record the same run.yaml sha256.

Required (each check is shown to fail on a tampered copy of the real
outputs: the negative controls, which run after the checks):
  R1  A and B each wrote search_manifest.json with every check M1-M6
      passed, and no search_manifest.failed.json
  R2  A's winner holds the planted values of the six data settings
      (search_world.PLANTED: readout cls@2, geometry square_m10, no
      enhancement, mirror, survey centring, whitening); its rule is not
      required (decision 14 as amended)
  R3  the three kills happened where planned (between asks in the random
      phase; inside scoring in the TPE phase; inside a record's write,
      leaving one .part that holds the record of that ask), every killed
      process ended with the kill's exit code and every other process
      cleanly
  R4  B's files equal A's apart from timings: the same files in each
      folder and no .part left; every trial and rerun record equal as JSON
      once `timings` is removed; search_manifest.json equal once its
      provenance start and end and its `timing` section are removed;
      trials_index.csv and winner/ equal byte for byte. Real records hold
      timings, so byte-identical records are not possible; everything else
      (trial numbers, configurations, ids, the search fields, every score
      at full precision, the provenance) must match, which checks that
      scoring reproduces exactly across separate processes.

Also reported, deciding nothing (11b amended, point 4): A's path: the
first ask whose configuration holds all six planted values, the ask that
scored the winner, the configurations scored, the step-1 and step-2 reuses
and the replaced suggestions by phase (with the winner and its ties, as
before).

Writes <out>/e2e_log.json (the processes, the kill notes, what was seen
after each kill) and <out>/e2e_report.json; prints a summary; exits 0 only
if every requirement and every negative control passes.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from evaluate import search as S  # noqa: E402

RUN_PY = os.path.join(ROOT, "experiments", "v3_search", "run.py")
BACKBONE = "fake"
KILLED = 77                     # a killed process's exit code (os._exit)
KILLS = (("between", 50), ("scoring", 250), ("write", 400))
SIX = ("readout", "geometry", "enhancement", "tta", "centring", "scaling")
ASKS = S.IMPLEMENTED_SEARCH["trials"]              # 500
RANDOM = S.IMPLEMENTED_SEARCH["random_trials"]     # 100
CHECKS = ("M1", "M2", "M3", "M4", "M5", "M6")


def planted():
    import search_world as W
    return W.PLANTED


def folder_of(out, x):
    """A run's backbone folder: <out>/<A or B>/<run.yaml out>/fake."""
    return os.path.join(out, x, "results", "v3_search", BACKBONE)


# ============================================================ the children
def child(kind, at, note, argv):
    """run.py's main, in this process, with one hard exit planted (module
    docstring). The exit writes a note (what was happening) first."""
    from splits.spec import load_yaml_strict
    spec_ = importlib.util.spec_from_file_location("v3_search_run", RUN_PY)
    run_mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(run_mod)
    run = load_yaml_strict(argv[argv.index("--run") + 1])
    folder = os.path.join(run["out"], BACKBONE)
    tdir = os.path.abspath(os.path.join(folder, "trials"))
    pre = {}

    def asks():
        """Search asks recorded: the trial records less steps 1 and 2."""
        if "n" not in pre:
            pre["n"] = sum(r["step"] in ("step1", "step2")
                           for r in S.read_records(folder))
        return sum(not n.endswith(".part") for n in os.listdir(tdir)) - \
            pre["n"]

    def die(**info):
        with open(note, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(kind=kind, at=at, **info),
                                sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os._exit(KILLED)

    if kind == "between":
        orig_index = S.write_index

        def write_index(f):
            out = orig_index(f)
            n = asks()
            if n >= at:
                die(asks_recorded=n)
            return out
        S.write_index = write_index
    elif kind == "scoring":
        orig_trial, orig_scores = S.score_trial, S._scores
        armed = {"ask": None, "calls": 0}

        def score_trial(cfg, spec, job, X, device="cpu", route=None):
            n = asks()
            if n >= at:
                armed["ask"] = n
            return orig_trial(cfg, spec, job, X, device, route)

        def _scores(*a, **k):
            if armed["ask"] is not None:
                if armed["calls"] == 2:          # two draw-and-k scored
                    die(ask_in_progress=armed["ask"],
                        scored_draw_k=armed["calls"], config=a[0])
                armed["calls"] += 1
            return orig_scores(*a, **k)
        S.score_trial, S._scores = score_trial, _scores
    elif kind == "write":
        orig_replace = os.replace

        def replace(src, dst):
            if os.path.dirname(os.path.abspath(dst)) == tdir and \
                    str(dst).endswith(".json"):
                n = asks()
                if n >= at:
                    die(ask_in_progress=n, part=os.path.basename(src))
            return orig_replace(src, dst)
        os.replace = replace
    else:
        sys.exit(f"unknown kill {kind!r}")
    run_mod.main(argv)


# ============================================================= the parents
def run_process(args, cwd, log, env, kill=None, note=None):
    """One run.py process (through child() when killed). -> its record."""
    cmd = [sys.executable, RUN_PY] + args if kill is None else \
        [sys.executable, os.path.abspath(__file__), "--child", kill[0],
         "--at", str(kill[1]), "--note", note, "--"] + args
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT,
                           env=env)
    return {"args": args, "kill": list(kill) if kill else None,
            "returncode": p.returncode, "seconds": time.time() - t0,
            "log": os.path.relpath(log, os.path.dirname(cwd))}


def parts_seen(folder):
    """The .part files left in a backbone's folder, and the record a trial
    .part holds (read as JSON; its name checked against its trial and id)."""
    out = []
    for d in ("", "trials", "reruns", "winner"):
        p = os.path.join(folder, d)
        if os.path.isdir(p):
            out += [os.path.join(d, n).replace(os.sep, "/")
                    for n in sorted(os.listdir(p)) if n.endswith(".part")]
    seen = {"files": out, "records": []}
    for rel in out:
        if not rel.startswith("trials/"):
            continue
        try:
            with open(os.path.join(folder, rel), encoding="utf-8") as fh:
                rec = json.load(fh)
            name = os.path.basename(S.trial_path(folder, rec["trial"],
                                                 rec["config_id"])) + ".part"
            seen["records"].append(
                {"file": rel, "trial": rec["trial"],
                 "ask": (rec.get("search") or {}).get("ask"),
                 "name_matches": name == os.path.basename(rel),
                 "repeat": "repeat_of" in rec, "scored": "scores" in rec})
        except (OSError, ValueError, KeyError, TypeError) as e:
            seen["records"].append({"file": rel, "error": str(e)})
    return seen


def chain(x, out, run_yaml, env, log):
    """Run A (uninterrupted) or B (killed three times, then resumed)."""
    cwd = os.path.join(out, x)
    os.makedirs(cwd)
    base = ["--run", run_yaml, "--backbone", BACKBONE]
    procs, seen = [], []
    log[x], log[f"{x}_seen"] = procs, seen

    def go(step, kill=None):
        n = len(procs)
        rec = run_process(base + [step], cwd,
                          os.path.join(cwd, f"log_{n}_{step[2:]}"
                                       f"{'_' + kill[0] if kill else ''}.txt"),
                          env, kill, os.path.join(cwd, "kills.jsonl"))
        procs.append(rec)
        return rec["returncode"] == (KILLED if kill else 0)

    if not (go("--step1") and go("--step2")):
        return
    if x == "B":
        for kill in KILLS:
            ok = go("--search", kill)
            seen.append(dict(after=kill[0], **parts_seen(
                folder_of(out, x))))
            if not ok:
                return
    go("--search")


def run_all(out, threads):
    """Build the world, run A and B side by side. -> the log."""
    import search_world as W
    from extract.provenance import git_state
    if os.path.exists(out) and os.listdir(out):
        sys.exit(f"refusing: {out} exists and is not empty (start in an "
                 "empty folder)")
    os.makedirs(out, exist_ok=True)
    world = os.path.join(out, "world")
    t0 = time.time()
    run, root, n_fixed = W.build(world, copies=False)
    built = time.time() - t0
    run = dict(run, out=os.path.join("results", "v3_search"))   # relative
    run_yaml = os.path.join(world, "run_e2e.yaml")
    with open(run_yaml, "w", encoding="utf-8") as fh:
        import yaml
        yaml.safe_dump(run, fh, sort_keys=False)
    env = dict(os.environ)
    if threads:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                  "OPENBLAS_NUM_THREADS"):
            env[v] = str(threads)
    log = {"git": {k: v for k, v in git_state(ROOT).items()
                   if k in ("commit", "dirty", "status")},
           "python": platform.python_version(), "platform": platform.platform(),
           "threads": threads, "world": {"copies": False, "fixed": n_fixed,
                                         "build_s": built},
           "kills_planned": [list(k) for k in KILLS],
           "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    workers = [threading.Thread(target=chain,
                                args=(x, out, run_yaml, env, log))
               for x in ("A", "B")]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    log["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log["kills"] = []
    note = os.path.join(out, "B", "kills.jsonl")
    if os.path.exists(note):
        with open(note, encoding="utf-8") as fh:
            log["kills"] = [json.loads(ln) for ln in fh if ln.strip()]
    with open(os.path.join(out, "e2e_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, indent=1, sort_keys=True)
    return log


# ================================================================== checks
def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def check_manifests(out):
    """R1: A and B each closed by a manifest with M1-M6 passed."""
    problems = []
    for x in ("A", "B"):
        f = folder_of(out, x)
        if os.path.exists(os.path.join(f, S.FAILED)):
            problems.append(f"{x}: {S.FAILED} written")
        path = os.path.join(f, S.MANIFEST)
        if not os.path.exists(path):
            problems.append(f"{x}: no {S.MANIFEST}")
            continue
        checks = _load(path).get("checks") or {}
        for m in CHECKS:
            if (checks.get(m) or {}).get("passed") is not True:
                problems.append(f"{x}: {m} not passed")
    return problems


def check_winner(out):
    """R2: A's winner holds the planted values of the six data settings
    (as the manifest names it, and as winner/winner.json does)."""
    problems = []
    try:
        m = _load(os.path.join(folder_of(out, "A"), S.MANIFEST))
        w = m["winner"]["config"]
        doc = _load(os.path.join(folder_of(out, "A"), "winner",
                                 "winner.json"))
    except (OSError, ValueError, KeyError, TypeError) as e:
        return [f"A's winner unreadable: {e}"]
    p = planted()
    for s in SIX:
        if w.get(s) != p[s]:
            problems.append(f"winner's {s} is {w.get(s)!r}, planted "
                            f"{p[s]!r}")
    if doc.get("config") != w:
        problems.append("winner/winner.json names another configuration")
    return problems


def check_kills(log):
    """R3: the processes and the three kills, from the log."""
    problems = []
    a = [p["returncode"] for p in log.get("A", [])]
    if a != [0, 0, 0]:
        problems.append(f"A's processes ended {a}, not [0, 0, 0]")
    b = [p["returncode"] for p in log.get("B", [])]
    want = [0, 0] + [KILLED] * len(KILLS) + [0]
    if b != want:
        problems.append(f"B's processes ended {b}, not {want}")
    if [p.get("kill") for p in log.get("B", [])][2:5] != \
            [list(k) for k in KILLS]:
        problems.append("B's killed processes are not the planned kills")
    notes = log.get("kills", [])
    if [n.get("kind") for n in notes] != [k for k, _ in KILLS]:
        return problems + [f"kills recorded {[n.get('kind') for n in notes]}"
                           f", not {[k for k, _ in KILLS]}"]
    between, scoring, write = notes
    n = between.get("asks_recorded")
    if not (isinstance(n, int) and KILLS[0][1] <= n < RANDOM):
        problems.append(f"the first kill after {n} asks: not between asks "
                        f"in the random phase, at or after {KILLS[0][1]}")
    n = scoring.get("ask_in_progress")
    if not (isinstance(n, int) and max(KILLS[1][1], RANDOM) <= n
            < KILLS[2][1]):
        problems.append(f"the second kill during ask {n}: not in the TPE "
                        f"phase between {KILLS[1][1]} and {KILLS[2][1]}")
    if not (isinstance(scoring.get("scored_draw_k"), int)
            and scoring["scored_draw_k"] >= 1):
        problems.append("the second kill was not inside scoring")
    n = write.get("ask_in_progress")
    if not (isinstance(n, int) and KILLS[2][1] <= n < ASKS):
        problems.append(f"the third kill during ask {n}: not between "
                        f"{KILLS[2][1]} and {ASKS}")
    seen = {s.get("after"): s for s in log.get("B_seen", [])}
    for kind in ("between", "scoring"):
        if (seen.get(kind) or {}).get("files") != []:
            problems.append(f"after the {kind} kill: .part files "
                            f"{(seen.get(kind) or {}).get('files')}")
    w = seen.get("write") or {}
    recs = w.get("records") or []
    if w.get("files") != ["trials/" + str(write.get("part"))] or \
            len(recs) != 1:
        problems.append(f"after the write kill: .part files {w.get('files')}"
                        f", expected trials/{write.get('part')}")
    elif not (recs[0].get("name_matches") is True and
              recs[0].get("ask") == write.get("ask_in_progress") and
              (recs[0].get("scored") or recs[0].get("repeat"))):
        problems.append(f"the .part left does not hold ask "
                        f"{write.get('ask_in_progress')}'s record: {recs[0]}")
    return problems


def _files(root):
    out = set()
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            out.add(os.path.relpath(os.path.join(dp, f), root).replace(
                os.sep, "/"))
    return out


def _strip_record(rec):
    rec = copy.deepcopy(rec)
    rec.pop("timings", None)
    return rec


def _strip_manifest(m):
    m = copy.deepcopy(m)
    for k in ("start", "end"):
        (m.get("provenance") or {}).pop(k, None)
    m.pop("timing", None)
    return m


def compare(out):
    """R4: B's files against A's (module docstring)."""
    a, b = folder_of(out, "A"), folder_of(out, "B")
    fa, fb = _files(a), _files(b)
    problems = []
    if fa != fb:
        problems.append(f"different files: only in A {sorted(fa - fb)[:3]}, "
                        f"only in B {sorted(fb - fa)[:3]}")
    parts = sorted(f for f in fa | fb if f.endswith(".part"))
    if parts:
        problems.append(f".part files left: {parts[:3]}")
    for rel in sorted(fa & fb):
        pa, pb = os.path.join(a, rel), os.path.join(b, rel)
        if rel.endswith(".part"):
            continue
        try:
            if rel.startswith(("trials/", "reruns/")):
                same = _strip_record(_load(pa)) == _strip_record(_load(pb))
            elif rel == S.MANIFEST:
                same = _strip_manifest(_load(pa)) == _strip_manifest(
                    _load(pb))
            else:
                with open(pa, "rb") as x, open(pb, "rb") as y:
                    same = x.read() == y.read()
        except (OSError, ValueError) as e:
            same = False
            rel = f"{rel} ({e})"
        if not same:
            problems.append(f"{rel} differs")
    if not (fa & fb):
        problems.append("no files to compare")
    return problems


def requirements(out, log):
    return {"R1 manifests": check_manifests(out),
            "R2 winner holds the six planted values": check_winner(out),
            "R3 kills and processes": check_kills(log),
            "R4 B equals A apart from timings": compare(out)}


# ======================================================= negative controls
def _edit_json(path, fn):
    rec = _load(path)
    fn(rec)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)


def _bump(x):
    import numpy as np
    return float(np.nextafter(x, 2.0))


def controls(out, log):
    """Each check run on a tampered copy of the real outputs: it must find
    a problem (or, where marked, must not: timings and the winner's rule
    are deliberately ignored). -> [(name, ok, detail)]"""
    t = tempfile.mkdtemp(prefix="e2e_controls_")
    try:
        for x in ("A", "B"):
            shutil.copytree(os.path.join(out, x, "results"),
                            os.path.join(t, x, "results"))
        return _controls(t, log)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def _controls(t, log):
    res = []
    A, B = folder_of(t, "A"), folder_of(t, "B")
    trials = sorted(os.listdir(os.path.join(B, "trials")))
    scored = [n for n in trials if "scores" in _load(
        os.path.join(B, "trials", n)) and _load(
        os.path.join(B, "trials", n))["step"] == "search"]
    replaced = [n for n in trials if "replaced" in (_load(
        os.path.join(B, "trials", n)).get("search") or {})]
    rerun = sorted(os.listdir(os.path.join(B, "reruns")))[-1]

    def case(name, check, edit, path, expect=True, also=()):
        """edit(path) on the copy, then the check; the files (path and
        `also`) restored afterwards. An edit that fails is a failed
        control; a check that raises has found the problem."""
        saved = {}
        for q in (path,) + tuple(also):
            if os.path.exists(q):
                with open(q, "rb") as fh:
                    saved[q] = fh.read()
        try:
            try:
                edit(path)
            except Exception as e:                   # noqa: BLE001
                res.append((name, False, f"the edit failed: {e!r}"))
                return
            try:
                found = bool(check())
            except Exception as e:                   # noqa: BLE001
                found, name = True, f"{name} (raised {type(e).__name__})"
        finally:
            for q in (path,) + tuple(also):
                if q in saved:
                    with open(q, "wb") as fh:
                        fh.write(saved[q])
                elif os.path.exists(q):
                    os.remove(q)
        res.append((name, found == expect,
                    "found a problem" if found else "found none"))

    def cmp():
        return compare(t)
    tr = os.path.join(B, "trials")
    # R4
    case("R4: one balanced area of one scored trial, one unit in the last "
         "place", cmp, lambda p: _edit_json(p, lambda r: r["scores"][
             "areas_balanced"].__setitem__(3, _bump(r["scores"][
                 "areas_balanced"][3]))), os.path.join(tr, scored[-1]))
    case("R4: one per-species recall of a step-2 trial changed", cmp,
         lambda p: _edit_json(p, lambda r: r["scores"]["species_balanced"][
             9][3].__setitem__(5, _bump(r["scores"]["species_balanced"][9][
                 3][5]))), os.path.join(tr, trials[5]))
    case("R4: only a trial's timings changed (ignored by design)", cmp,
         lambda p: _edit_json(p, lambda r: r["timings"].__setitem__(
             "vectors_s", 12345.0)), os.path.join(tr, scored[0]),
         expect=False)
    case("R4: a trial record removed", cmp, os.remove,
         os.path.join(tr, scored[len(scored) // 2]))
    case("R4: a replaced ask names another trial", cmp,
         lambda p: _edit_json(p, lambda r: r["search"]["replaced"].
                              __setitem__("repeat_of", r["search"][
                                  "replaced"]["repeat_of"] + 1)),
         os.path.join(tr, replaced[-1]))
    case("R4: a replaced ask's draws changed", cmp,
         lambda p: _edit_json(p, lambda r: r["search"]["replaced"].
                              __setitem__("draws", r["search"]["replaced"]
                                          ["draws"] + 1)),
         os.path.join(tr, replaced[0]))
    case("R4: a search record's seed changed", cmp,
         lambda p: _edit_json(p, lambda r: r["search"].__setitem__(
             "seed", r["search"]["seed"] + 1)), os.path.join(tr, scored[1]))
    case("R4: a trial's provenance commit changed", cmp,
         lambda p: _edit_json(p, lambda r: r["provenance"].__setitem__(
             "commit", "0" * 40)), os.path.join(tr, trials[0]))
    case("R4: a rerun's per-crop area changed", cmp,
         lambda p: _edit_json(p, lambda r: r["scores"]["areas_crop"].
                              __setitem__(0, _bump(r["scores"]["areas_crop"]
                                                   [0]))),
         os.path.join(B, "reruns", rerun))
    case("R4: an extra rerun file in A", cmp,
         lambda p: shutil.copy2(os.path.join(A, "reruns", rerun), p),
         os.path.join(A, "reruns", "99999_" + "0" * 64 + ".json"))
    case("R4: a stray .part left in B's trials", cmp,
         lambda p: open(p, "w").close(),
         os.path.join(tr, "99999_" + "0" * 64 + ".json.part"))
    stray = os.path.join("trials", "99998_" + "0" * 64 + ".json.part")
    case("R4: the same stray .part in A and B", cmp,
         lambda p: (open(p, "w").close(),
                    open(os.path.join(A, stray), "w").close()),
         os.path.join(B, stray), also=(os.path.join(A, stray),))
    moved = os.path.join(A, "reruns", "99997_" + "0" * 64 + ".json")
    case("R4: a rerun file of A renamed (the same number of files)", cmp,
         lambda p: os.replace(p, moved), os.path.join(A, "reruns", rerun),
         also=(moved,))

    def flip(p):
        with open(p, "rb") as fh:
            data = bytearray(fh.read())
        data[len(data) // 2] ^= 1
        with open(p, "wb") as fh:
            fh.write(bytes(data))
    case("R4: one byte of B's predictions file", cmp, flip,
         os.path.join(B, "winner", "predictions.csv.gz"))
    case("R4: one byte of B's trials_index.csv", cmp, flip,
         os.path.join(B, "trials_index.csv"))
    case("R4: B's winner.json changed", cmp,
         lambda p: _edit_json(p, lambda d: d.__setitem__("trial",
                                                          d["trial"] + 1)),
         os.path.join(B, "winner", "winner.json"))
    case("R4: the manifest's provenance commit changed", cmp,
         lambda p: _edit_json(p, lambda m: m["provenance"].__setitem__(
             "commit", "0" * 40)), os.path.join(B, S.MANIFEST))
    empty = tempfile.mkdtemp(prefix="e2e_empty_")
    try:
        res.append(("R4: two empty folders compared", bool(compare(empty)),
                    "found a problem" if compare(empty) else "found none"))
    finally:
        shutil.rmtree(empty, ignore_errors=True)
    case("R4: the manifest's counts changed (replaced in the TPE phase)",
         cmp, lambda p: _edit_json(p, lambda m: m["counts"][
             "search_replaced"].__setitem__("tpe_phase", m["counts"][
                 "search_replaced"]["tpe_phase"] + 1)),
         os.path.join(B, S.MANIFEST))
    case("R4: the manifest's winner area changed", cmp,
         lambda p: _edit_json(p, lambda m: m["winner"].__setitem__(
             "mean_balanced", _bump(m["winner"]["mean_balanced"]))),
         os.path.join(B, S.MANIFEST))
    case("R4: only the manifest's timing and end time changed (ignored by "
         "design)", cmp,
         lambda p: _edit_json(p, lambda m: (m.__setitem__("timing", {}),
                                            m["provenance"].__setitem__(
                                                "end", "x"))),
         os.path.join(B, S.MANIFEST), expect=False)
    # R2
    p = planted()
    other = {"readout": "final", "geometry": "square_m00",
             "enhancement": "clahe", "tta": "none", "centring": "none",
             "scaling": "none"}
    wj = os.path.join(A, "winner", "winner.json")
    for s in SIX:                 # the manifest and winner.json alike, so
        case(f"R2: the winner's {s} not the planted {p[s]}",   # only the
             lambda: check_winner(t),                  # six-value check
             lambda q, s=s: (_edit_json(q, lambda m: m["winner"]["config"].
                                        __setitem__(s, other[s])),
                             _edit_json(wj, lambda d: d["config"].
                                        __setitem__(s, other[s]))),
             os.path.join(A, S.MANIFEST), also=(wj,))
    case("R2: only the winner's rule changed (not required)",
         lambda: check_winner(t),
         lambda q: (_edit_json(q, lambda m: m["winner"]["config"].
                               __setitem__("rule", {"name": "x"})),
                    _edit_json(os.path.join(A, "winner", "winner.json"),
                               lambda d: d["config"].__setitem__(
                                   "rule", {"name": "x"}))),
         os.path.join(A, S.MANIFEST), expect=False,
         also=(os.path.join(A, "winner", "winner.json"),))
    case("R2: winner.json names another configuration",
         lambda: check_winner(t),
         lambda q: _edit_json(q, lambda d: d["config"].__setitem__(
             "tta", "none")), os.path.join(A, "winner", "winner.json"))
    # R1
    case("R1: A's M3 not passed", lambda: check_manifests(t),
         lambda q: _edit_json(q, lambda m: m["checks"]["M3"].__setitem__(
             "passed", False)), os.path.join(A, S.MANIFEST))
    case("R1: B's M5 left unreached (null)", lambda: check_manifests(t),
         lambda q: _edit_json(q, lambda m: m["checks"]["M5"].__setitem__(
             "passed", None)), os.path.join(B, S.MANIFEST))
    case("R1: M6 missing from B's checks", lambda: check_manifests(t),
         lambda q: _edit_json(q, lambda m: m["checks"].pop("M6")),
         os.path.join(B, S.MANIFEST))
    case("R1: a failed manifest beside B's", lambda: check_manifests(t),
         lambda q: open(q, "w").close(), os.path.join(B, S.FAILED))
    case("R1: A's manifest missing", lambda: check_manifests(t), os.remove,
         os.path.join(A, S.MANIFEST))
    # R3, on edited copies of the log
    def kcase(name, edit, expect=True):
        lg = copy.deepcopy(log)
        try:
            edit(lg)
        except Exception as e:                       # noqa: BLE001
            res.append((name, False, f"the edit failed: {e!r}"))
            return
        try:
            found = bool(check_kills(lg))
        except Exception as e:                       # noqa: BLE001
            found, name = True, f"{name} (raised {type(e).__name__})"
        res.append((name, found == expect, "found a problem" if found else
                    "found none"))
    kcase("R3: the log as it is (no problem)", lambda g: None, expect=False)
    kcase("R3: no kills recorded", lambda g: g.__setitem__("kills", []))
    kcase("R3: the first kill at ask 100 (TPE phase)",
          lambda g: g["kills"][0].__setitem__("asks_recorded", RANDOM))
    kcase("R3: the first kill before ask 50",
          lambda g: g["kills"][0].__setitem__("asks_recorded", 49))
    kcase("R3: the second kill at ask 99 (random phase)",
          lambda g: g["kills"][1].__setitem__("ask_in_progress", RANDOM - 1))
    kcase("R3: the second kill at ask 400 (past the third's)",
          lambda g: g["kills"][1].__setitem__("ask_in_progress",
                                              KILLS[2][1]))
    kcase("R3: the second kill before any scoring",
          lambda g: g["kills"][1].__setitem__("scored_draw_k", 0))
    def third_at(g, n):           # the note and the .part's record alike
        g["kills"][2]["ask_in_progress"] = n
        [s for s in g["B_seen"] if s["after"] == "write"][0]["records"][0][
            "ask"] = n
    kcase("R3: the third kill at ask 500", lambda g: third_at(g, ASKS))
    kcase("R3: the third kill at ask 399", lambda g: third_at(
        g, KILLS[2][1] - 1))
    kcase("R3: the first kill recorded as another kind",
          lambda g: g["kills"][0].__setitem__("kind", "write"))
    kcase("R3: the .part found is not the one the kill named",
          lambda g: [s for s in g["B_seen"] if s["after"] == "write"][0].
          __setitem__("files", ["trials/00000_x.json.part"]))
    kcase("R3: kills out of order",
          lambda g: g.__setitem__("kills", [g["kills"][1], g["kills"][0],
                                            g["kills"][2]]))
    kcase("R3: the third kill left no .part",
          lambda g: [s for s in g["B_seen"] if s["after"] == "write"][0].
          update(files=[], records=[]))
    kcase("R3: the .part held another ask's record",
          lambda g: [s for s in g["B_seen"] if s["after"] == "write"][0][
              "records"][0].__setitem__("ask", g["kills"][2][
                  "ask_in_progress"] + 1))
    kcase("R3: the .part's name not its record's",
          lambda g: [s for s in g["B_seen"] if s["after"] == "write"][0][
              "records"][0].__setitem__("name_matches", False))
    kcase("R3: a .part left after the first kill",
          lambda g: [s for s in g["B_seen"] if s["after"] == "between"][0].
          __setitem__("files", ["trials/x.json.part"]))
    kcase("R3: a killed process ended cleanly",
          lambda g: g["B"][3].__setitem__("returncode", 0))
    kcase("R3: B's last run failed",
          lambda g: g["B"][-1].__setitem__("returncode", 1))
    kcase("R3: A's search failed",
          lambda g: g["A"][-1].__setitem__("returncode", 1))
    kcase("R3: B's first killed process was not the planned kill",
          lambda g: g["B"][2].__setitem__("kill", ["scoring", 250]))
    # the helpers themselves: an edit that changes nothing must be reported
    # as missed, by case() and by kcase(), or a control could never fail
    n = len(res)
    case("self-test", cmp, lambda p: None, os.path.join(tr, trials[0]))
    kcase("self-test", lambda g: None)
    inner = res[n:]
    del res[n:]
    res.append(("controls self-test: a do-nothing edit is reported as "
                "missed", [ok for _, ok, _ in inner] == [False, False],
                str([r for _, _, r in inner])))
    return res


# ================================================================= report
def path_figures(folder):
    """A's search path (11b amended, point 4; reported only): the first ask
    whose configuration holds all six planted values, its trial; the ask
    that scored the winner; the asks replaced and their draws."""
    p = planted()
    allr = S.read_records(folder)
    recs = [r for r in allr if r["step"] == "search"]
    hit = next((r for r in recs if all(r["config"][k] == p[k]
                                       for k in SIX)), None)
    win = _load(os.path.join(folder, S.MANIFEST))["winner"]["trial"]
    wrec = next(r for r in allr if r["trial"] == win)
    rpl = [r for r in recs if "replaced" in r["search"]]
    return {"first_ask_with_the_six_planted_values":
                None if hit is None else hit["search"]["ask"],
            "its_trial": None if hit is None else hit["trial"],
            "winner_trial": win,
            "winner_ask": (wrec.get("search") or {}).get("ask"),
            "replaced_asks": [r["search"]["ask"] for r in rpl],
            "replacement_draws": [r["search"]["replaced"]["draws"]
                                  for r in rpl]}


def summarise(out, log, req, ctl):
    lines = ["", "END-TO-END PLANTED SEARCH (WP25b code part 5; 11b "
             "amended)"]
    g = log.get("git", {})
    lines.append(f"repository: {g.get('commit')} "
                 f"({'clean' if g.get('dirty') is False else 'NOT CLEAN'}); "
                 f"python {log.get('python')}; threads {log.get('threads')}")
    for x in ("A", "B"):
        ps = log.get(x, [])
        lines.append(f"{x}: {len(ps)} processes, ended "
                     f"{[p['returncode'] for p in ps]}, "
                     f"{sum(p['seconds'] for p in ps) / 60:.0f} min")
    for n in log.get("kills", []):
        lines.append(f"  kill {n.get('kind')}: " + ", ".join(
            f"{k} {v}" for k, v in sorted(n.items())
            if k not in ("kind", "config")))
    report = {"requirements": req,
              "controls": [{"name": n, "ok": ok, "result": r}
                           for n, ok, r in ctl]}
    try:
        m = _load(os.path.join(folder_of(out, "A"), S.MANIFEST))
        c, w = m["counts"], m["winner"]
        lines.append(f"search: {c['search_asks']} asks, {c['search_scored']}"
                     f" scored, {c['search_step_reuses']} reusing step 1 or "
                     f"2; suggestions replaced: "
                     f"{c['search_replaced']['random_phase']} in the random "
                     f"phase, {c['search_replaced']['tpe_phase']} after it; "
                     f"step 2 kept {m['step2']['kept']} (tied with the third "
                     f"{m['step2']['tied_with_third']})")
        path = path_figures(folder_of(out, "A"))
        lines.append(f"path: the six planted values first at ask "
                     f"{path['first_ask_with_the_six_planted_values']} "
                     f"(trial {path['its_trial']}); the winner scored at ask "
                     f"{path['winner_ask']} (trial {path['winner_trial']})")
        report["path"] = path
        lines.append(f"winner: trial {w['trial']}, "
                     f"{S.canonical(w['config'])}")
        lines.append(f"  balanced area {w['mean_balanced']:.4f} (SD "
                     f"{w['sd_balanced']:.4f}); ties: "
                     f"{[t['trial'] for t in m['ties']]}")
        lines.append(f"reruns: {len(m['reruns']['trials'])} trials; values "
                     f"never scored: {m['reruns']['values_never_scored']}")
        lines.append(f"time: {m['timing']['total_gpu_hours']:.2f} h scoring"
                     f" (A), {m['timing']['mean_s_per_trial']:.1f} s per "
                     "scored trial")
        report.update({"counts": c, "winner": w, "ties": m["ties"],
                       "step2": m["step2"], "reruns": m["reruns"],
                       "timing": m["timing"]})
    except (OSError, ValueError, KeyError, TypeError) as e:
        lines.append(f"(A's manifest unreadable: {e})")
    for name, problems in req.items():
        lines.append(f"{name}: {'pass' if not problems else 'FAIL'}"
                     + ("" if not problems else
                        "\n    " + "\n    ".join(problems[:5])))
    bad = [(n, r) for n, ok, r in ctl if not ok]
    lines.append(f"negative controls: {len(ctl) - len(bad)} of {len(ctl)} "
                 "as expected" + "".join(f"\n    MISSED {n}: {r}"
                                         for n, r in bad))
    ok = not any(req.values()) and not bad and bool(ctl)
    lines.append("ALL PASS" if ok else "FAILED")
    report["passed"] = ok
    return ok, "\n".join(lines), report


def evaluate_outputs(out):
    log = _load(os.path.join(out, "e2e_log.json"))
    req = requirements(out, log)
    try:
        ctl = controls(out, log)
    except Exception as e:                           # noqa: BLE001
        ctl = [(f"controls could not run: {type(e).__name__}: {e}", False,
                "")]
    ok, text, report = summarise(out, log, req, ctl)
    report["log"] = log
    with open(os.path.join(out, "e2e_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print(text)
    return ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--child"]:
        i = argv.index("--")
        a = argparse.ArgumentParser()
        a.add_argument("--child")
        a.add_argument("--at", type=int)
        a.add_argument("--note")
        k = a.parse_args(argv[:i])
        return child(k.child, k.at, k.note, argv[i + 1:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--out", help="an empty folder outside the repo")
    what.add_argument("--check-only", metavar="OUT",
                      help="the checks and controls on an earlier run")
    ap.add_argument("--threads", type=int,
                    help="OMP/MKL/OpenBLAS threads per process (default: "
                    "the libraries' own)")
    args = ap.parse_args(argv)
    if args.out:
        run_all(os.path.abspath(args.out), args.threads)
    out = os.path.abspath(args.out or args.check_only)
    sys.exit(0 if evaluate_outputs(out) else 1)


if __name__ == "__main__":
    main()
