#!/usr/bin/env python3
"""Checks of the real draw and the working split files (splits/cut.py,
experiments/v3_split/real_draw.py; WP22 part 2d-i), on a made-up record list.

  1  a clean cut    every file written; checks 1-12 pass; each record's label
                    recomputed by hand from groups.csv and heldout_genera.csv;
                    lock_v1's columns kept for existing readers; the kept
                    seed is the first meeting every limit
  2  attempts       limits that the first draws miss: those attempts logged
                    with what they missed, the next meeting all kept
  3  determinism    the same cut from a copy of the record list gives
                    byte-identical files
  4  refusals       an existing split, unset limits, a record list built
                    under other rules, limits no draw meets (nothing written,
                    the attempts logged in split.failed.json)
  5  planted faults each of checks 1-11 fails on a split broken for it; an
                    unbroken copy passes them all
  6  check 12       a second draw that differs: the cut fails on 12 alone
                    and nothing is kept

    python tests/test_split_draw.py
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_split"))
from splits import cut as C  # noqa: E402
from splits import draw as D  # noqa: E402
from splits import records as R  # noqa: E402
from splits.spec import load_spec, rules_hash  # noqa: E402
import real_draw as entry  # noqa: E402

SPEC = load_spec(os.path.join(ROOT, "experiments", "v3_split", "spec.yaml"))
FAILS = []
LOOSE = {"largest_k": 50, "fixed_set_min": 0, "unseen_min": 0,
         "share_band_points": 100.0, "heldout_cap_percent": 100.0,
         "fixed_set_includes_heldout": True}


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def quiet(*a, **k):
    pass


def h10(s):
    return hashlib.sha256(s.encode()).hexdigest()[:10]


# ------------------------------------------------------------ the world
def make_world(out_dir, seed=3):
    """A made-up record list in <out_dir>/records. -> (run, rules)."""
    r = random.Random(seed)
    rows = {s: [] for s in R.SETS}
    genera = [f"Genus{i:02d}" for i in range(12)]
    species = [(str(1000 + i), f"Genus{i % 12:02d} sp{i}", f"Genus{i % 12:02d}")
               for i in range(40)]
    # OzFish: deployments in surveys A, B, E, G
    deps = [(f"{sv}{j:05d}", sv) for sv, n in (("A", 24), ("B", 12), ("E", 6),
                                               ("G", 18)) for j in range(n)]
    n = 0
    for sp, name, gen in species:
        abundant = int(sp) % 4 == 0
        for dep, sv in r.sample(deps, r.randint(8, 30)):
            for _ in range(r.randint(1, 40 if abundant else 8)):
                n += 1
                row = [f"ozfish-{h10(f'oz{n}')}", "ozfish", dep, sv, sp, name,
                       gen, str(70000 + n)]
                for s in ("crops", "square-m00", "square-m10"):
                    rows[s].append(row)
    for dep, sv in deps[:20]:                       # genus- and family-rank
        n += 1
        row = [f"ozfish-{h10(f'oz{n}')}", "ozfish", dep, sv, "", "",
               r.choice(genera), str(70000 + n)]
        n += 1
        row2 = [f"ozfish-{h10(f'oz{n}')}", "ozfish", dep, sv, "", "", "",
                str(70000 + n)]
        for s in ("crops", "square-m00", "square-m10"):
            rows[s] += [row, row2]
    for i, (dep, sv) in enumerate(deps):            # background frames
        for f in range(2):
            fk = f"ozfish-{dep}_L_{f:04d}"
            rows["background"].append([f"bg-oz-{i}-{f}", "ozfish", dep, sv,
                                       "", "", "", fk])
    # FishWIO: sites with 1-4 shootings, crops only; some ungrouped
    m = 0
    for si in range(6):
        for sh in range(r.randint(1, 4)):
            for _ in range(r.randint(3, 12)):
                m += 1
                sp, name, gen = r.choice(species)
                rows["crops"].append([f"fishwio-{h10(f'fw{m}')}", "fishwio",
                                      f"shoot{si}_{sh}", f"Site {si}", sp, name,
                                      gen, f"lab{si}/v{sh}_{m}.jpeg"])
    for _ in range(5):
        m += 1
        rows["crops"].append([f"fishwio-{h10(f'fw{m}')}", "fishwio", "", "",
                              "1001", "Genus01 sp1", "Genus01",
                              f"lab9/v9_{m}.jpeg"])
    # FathomNet: inferred groups by institution; some ungrouped
    q = 0
    for inst, ng in (("MBARI", 20), ("SEFSC", 5), ("ONC", 2)):
        for g in range(ng):
            grp = f"{inst.lower()}-{g:03d}"
            for _ in range(r.randint(2, 10)):
                q += 1
                sp, name, gen = r.choice(species[:8])
                row = [f"fn-{h10(f'fn{q}')}", "fathomnet", grp, inst, sp, name,
                       gen, f"box-{q:06d}"]
                for s in ("crops", "square-m00", "square-m10"):
                    rows[s].append(row)
            rows["background"].append([f"bg-fn-{grp}", "fathomnet", grp, inst,
                                       "", "", "", f"fathomnet-img-{grp}"])
    for _ in range(8):
        q += 1
        row = [f"fn-{h10(f'fn{q}')}", "fathomnet", "", "", "1002",
               "Genus02 sp2", "Genus02", f"box-{q:06d}"]
        for s in ("crops", "square-m00", "square-m10"):
            rows[s].append(row)
    for b in range(3):
        rows["background"].append([f"bg-fn-u{b}", "fathomnet", "", "", "", "",
                                   "", f"fathomnet-img-u{b}"])
    # YOLO-BRUV: one stratum, frame keys
    for dep in range(4):
        for a in range(4):
            sp, name, gen = r.choice(species)
            uid = f"yolo-bruv-{h10(f'yb{dep}')}"
            row = [f"{uid}-a{dep * 10 + a}", "yolo-bruv", f"OP{dep}", "", sp,
                   name, gen, f"frames/OP{dep}/f{a}.jpg"]
            for s in ("crops", "square-m00", "square-m10"):
                rows[s].append(row)
        rows["background"].append([f"bg-yb-{dep}", "yolo-bruv", f"OP{dep}", "",
                                   "", "", "", f"yolo-bruv-{h10(f'yb{dep}')}"])

    rules = copy.deepcopy(SPEC["rules"])
    exp, unexp = {}, {}
    for s in R.SETS:
        rows[s].sort(key=lambda x: (x[1], x[0]))
        exp[s], unexp[s] = {}, {}
        for x in rows[s]:
            exp[s][x[1]] = exp[s].get(x[1], 0) + 1
            if not x[2]:
                unexp[s][x[1]] = unexp[s].get(x[1], 0) + 1
    rules["expected_records"] = exp
    rules["expected_ungrouped"] = {s: v for s, v in unexp.items() if v}
    rec_dir = os.path.join(out_dir, "records")
    os.makedirs(rec_dir)
    files = {}
    for s in R.SETS:
        p = os.path.join(rec_dir, f"records_{s}.csv.gz")
        R.write_rows(p, rows[s])
        files[os.path.basename(p)] = R.sha256_file(p)
    inputs = {name: {"path": "made-up", "sha256": R.pinned(rules, name)}
              for name in C._input_names(rules)}
    with open(os.path.join(rec_dir, "records_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"spec_rules_sha256": rules_hash({"rules": rules}),
                   "files_sha256": files, "inputs": inputs}, fh)
    return {"out": out_dir}, rules


def spec_of(rules, limits):
    return {"rules": rules, "limits": dict(limits)}


def read_split(folder, s):
    return list(C.read_split(os.path.join(folder, f"split_{s}.csv.gz")))


def rewrite(folder, s, fn):
    rows = fn(read_split(folder, s))
    C._gz_csv(os.path.join(folder, f"split_{s}.csv.gz"), C.SPLIT_COLUMNS, rows)


def load_csv(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------ 1 clean cut
def test_clean(base):
    print("1. a clean cut")
    run, rules = make_world(os.path.join(base, "w1"))
    out = C.cut(run, spec_of(rules, LOOSE), {"commit": "test"}, log=quiet)
    names = sorted(os.listdir(out))
    want = sorted([f"split_{s}.csv.gz" for s in R.SETS] + [
        "groups.csv", "heldout_genera.csv", "fixed_species.csv",
        "draw_attempts.json", "split_manifest.json"])
    check("every file written", names == want, str(names))
    man = json.load(open(os.path.join(out, "split_manifest.json")))
    check("checks 1-12 all pass", man["checks"] == {c: True for c in C.CHECKS})
    ok = all(R.sha256_file(os.path.join(out, n)) == h
             for n, h in man["files_sha256"].items())
    check("manifest hashes equal the files", ok and len(man["files_sha256"]) == 8)
    part = {(x["source"], x["group"]): x["partition"]
            for x in load_csv(os.path.join(out, "groups.csv"))}
    held = {x["genus"] for x in load_csv(os.path.join(out, "heldout_genera.csv"))}
    check("five held-out genera", len(held) == 5 and sorted(held) == man["heldout_genera"])
    bad = n = 0
    for s in R.SETS:
        recs = list(R.read_rows(os.path.join(run["out"], "records",
                                             f"records_{s}.csv.gz")))
        for rec, row in zip(recs, read_split(out, s)):
            n += 1
            grp, gen = rec[2], rec[6]
            flag = "1" if gen in held else "0"
            if not grp:
                want_row = [rec[0], rec[1], "ungrouped", "", flag, "", rec[7]]
            else:
                p = part[(rec[1], grp)]
                lab = "heldout" if (p == "train" and flag == "1") else p
                want_row = [rec[0], rec[1], lab, grp, flag, p, rec[7]]
            bad += row != want_row
        bad += len(recs) != len(read_split(out, s))
    check(f"every label recomputed by hand from groups.csv and heldout_genera.csv"
          f" ({n:,} records)", bad == 0, f"{bad} differ")
    with gzip.open(os.path.join(out, "split_crops.csv.gz"), "rt",
                   encoding="utf-8") as fh:
        r0 = next(csv.DictReader(fh))
    check("gzip headers carry no time (mtime 0), so rewrites are identical",
          all(open(os.path.join(out, f"split_{s}.csv.gz"), "rb").read()[4:8]
              == b"\x00\x00\x00\x00" for s in R.SETS))
    check("lock_v1's columns kept for existing readers (key, source, split, "
          "group, heldout_genus)",
          all(k in r0 for k in ("key", "source", "split", "group", "heldout_genus")))
    labs = {lab for s in R.SETS for lab in man["summary"]["labels"][s]}
    check("every label occurs (train, validation, test, heldout, ungrouped)",
          {x.split("/")[1] for x in labs} == {"train", "validation", "test",
                                              "heldout", "ungrouped"})
    inp = R.load_draw_input(os.path.join(run["out"], "records"), rules, quiet)
    d, log = D.real_draw(inp, rules, LOOSE)
    check("kept seed is the first meeting every limit (12345 here)",
          man["seed_used"] == d["seed"] == "12345" and man["attempt"] == 0)
    fx = load_csv(os.path.join(out, "fixed_species.csv"))
    fixed = sorted(d["values"]["fixed_species"][50])
    check(f"fixed_species.csv is the shared set at k = 50 ({len(fx)} species)",
          sorted(x["species_id"] for x in fx) == fixed and len(fx) > 0)
    k100 = set(d["values"]["fixed_species"][100])
    check("its k = 100 flag marks the species usable at 100 in both",
          {x["species_id"] for x in fx if x["in_k100_set"] == "1"} == k100
          and k100 <= set(fixed))
    check("its held-out flag marks the held-out genera's species",
          all((x["heldout_genus"] == "1") == (x["genus"] in held) for x in fx))
    att = json.load(open(os.path.join(out, "draw_attempts.json")))
    check("draw_attempts.json holds the one attempt made",
          len(att) == 1 and att[0]["seed"] == "12345" and att[0]["failed"] == [])
    lines = []
    entry.report(out, log=lines.append)
    check("the report prints the kept seed and held-out genera",
          any("Kept seed 12345" in x for x in lines)
          and any("Held-out genera" in x for x in lines))
    return run, rules, out


# ------------------------------------------------------------- 2 attempts
def test_attempts(base):
    print("2. attempts")
    run, rules = make_world(os.path.join(base, "w2"))
    inp = R.load_draw_input(os.path.join(run["out"], "records"), rules, quiet)
    caps = [D.draw_once(inp, rules, str(12345 + a))["values"]["heldout_cap"]
            for a in range(rules["max_attempts"])]
    best = caps.index(min(caps))
    lim = dict(LOOSE, heldout_cap_percent=float(min(caps)) + 1e-9)
    out = C.cut(run, spec_of(rules, lim), {"commit": "test"}, log=quiet)
    man = json.load(open(os.path.join(out, "split_manifest.json")))
    check(f"the first draw meeting the cap kept (attempt {best}, seed "
          f"{12345 + best})", man["seed_used"] == str(12345 + best)
          and man["attempt"] == best and best > 0)
    check("each earlier attempt logged with the limit it missed",
          len(man["attempts"]) == best + 1
          and all(a["failed"] == ["heldout_cap"] for a in man["attempts"][:-1])
          and man["attempts"][-1]["failed"] == [])


# ----------------------------------------------------------- 3 determinism
def test_determinism(base, run, rules, out):
    print("3. determinism")
    run2 = {"out": os.path.join(base, "w1b")}
    shutil.copytree(os.path.join(run["out"], "records"),
                    os.path.join(run2["out"], "records"))
    out2 = C.cut(run2, spec_of(rules, LOOSE), {"commit": "test"}, log=quiet)
    same = all(open(os.path.join(out, n), "rb").read()
               == open(os.path.join(out2, n), "rb").read()
               for n in os.listdir(out) if n != "split_manifest.json")
    check("a second cut gives byte-identical files", same)
    m1 = json.load(open(os.path.join(out, "split_manifest.json")))
    m2 = json.load(open(os.path.join(out2, "split_manifest.json")))
    drop = ("written", "elapsed_s")
    check("and the same manifest, but for the time written",
          {k: v for k, v in m1.items() if k not in drop}
          == {k: v for k, v in m2.items() if k not in drop})


# -------------------------------------------------------------- 4 refusals
def test_refusals(base, run, rules):
    print("4. refusals")
    check("an existing split is never written into",
          raises(lambda: C.cut(run, spec_of(rules, LOOSE), {}, log=quiet),
                 R.RecordError))
    run3, rules3 = make_world(os.path.join(base, "w3"))
    check("refuses limits not yet set", raises(
        lambda: C.cut(run3, spec_of(rules3, dict(LOOSE, unseen_min=None)), {},
                      log=quiet), ValueError))
    other = copy.deepcopy(rules3)
    other["seed"] = 1
    check("refuses a record list built under other rules", raises(
        lambda: C.cut(run3, spec_of(other, LOOSE), {}, log=quiet), R.RecordError))
    imp = dict(LOOSE, fixed_set_min=10 ** 6)
    refused = raises(lambda: C.cut(run3, spec_of(rules3, imp), {}, log=quiet),
                     R.RecordError)
    f = os.path.join(run3["out"], "split.failed.json")
    fj = json.load(open(f)) if os.path.exists(f) else {}
    check("limits no draw meets: refused, nothing written, 10 attempts logged",
          refused and not os.path.exists(os.path.join(run3["out"], "split"))
          and not os.path.exists(os.path.join(run3["out"], "split.part"))
          and len(fj.get("attempts", [])) == 10
          and all("fixed_set" in a["failed"] for a in fj["attempts"]))
    out3 = C.cut(run3, spec_of(rules3, LOOSE), {}, log=quiet)
    check("a later good cut clears split.failed.json",
          os.path.isdir(out3) and not os.path.exists(f))


# --------------------------------------------------------- 5 planted faults
def test_faults(base, run, rules, out):
    print("5. planted faults (each check must fail on a split broken for it)")
    rec_dir = os.path.join(run["out"], "records")
    inp = R.load_draw_input(rec_dir, rules, quiet)
    d, _log = C.the_draw(inp, rules, LOOSE, log=quiet)
    man = inp.meta["records_manifest"]
    n = [0]

    def trial(fault, mutate, rules_=None, d_=None, man_=None, limits_=None):
        n[0] += 1
        f = os.path.join(base, f"fault{n[0]}")
        shutil.copytree(out, f)
        mutate(f)
        checks, det, _ = C.run_checks(f, rec_dir, rules_ or rules,
                                      limits_ or LOOSE, d_ or d, man_ or man)
        shutil.rmtree(f)
        return checks, det

    checks, det = trial(None, lambda f: None)
    check("control: an unbroken copy passes checks 1-11",
          all(checks.values()) and len(checks) == 11, str(det))

    def first(rows, pred):
        return next(i for i, x in enumerate(rows) if pred(x))

    def edit(s, pred, fn):
        def m(f):
            def g(rows):
                i = first(rows, pred)
                rows[i] = fn(list(rows[i]))
                return rows
            rewrite(f, s, g)
        return m

    def set_cols(**kw):
        idx = {c: i for i, c in enumerate(C.SPLIT_COLUMNS)}

        def fn(row):
            for k, v in kw.items():
                row[idx[k]] = v
            return row
        return fn

    oz_test = lambda x: x[1] == "ozfish" and x[2] == "test" and x[4] == "0"  # noqa: E731
    faults = [
        ("1", "a record dropped",
         lambda f: rewrite(f, "crops", lambda rows: rows[:-1])),
        ("1", "a label not among the five",
         edit("crops", oz_test, set_cols(split="dev"))),
        ("1", "a public id changed",
         edit("square-m00", oz_test, set_cols(public_id="x"))),
        ("2", "one record of a group in another partition",
         edit("square-m00", oz_test, set_cols(split="validation",
                                              partition="validation"))),
        ("2", "groups.csv disagreeing with the files", None),
        ("3", "a held-out-genus record labelled train",
         edit("crops", lambda x: x[2] == "heldout", set_cols(split="train"))),
        ("4", "one key labelled differently in two sets",
         edit("square-m10", oz_test, set_cols(heldout_genus="1"))),
        ("5", "a FishWIO shooting in train", None),
        ("5", "a YOLO-BRUV deployment in validation", None),
        ("6", "two OzFish deployments in different surveys swapped", None),
        ("7", "a background frame in another partition from its deployment",
         edit("background", lambda x: x[1] == "ozfish" and x[5] == "test",
              set_cols(split="validation", partition="validation"))),
        ("8", "an input hash not as pinned", None),
        ("9", "the draw's values not those of the files", None),
        ("9", "the draw's fixed species not those of the files", None),
        ("9", "limits the files' own values miss", None),
        ("10", "an ungrouped record labelled test",
         edit("crops", lambda x: x[2] == "ungrouped", set_cols(split="test"))),
        ("11", "a flag set on a record of a genus not held out",
         edit("crops", oz_test, set_cols(heldout_genus="1"))),
        ("11", "a flag cleared on a held-out-genus record",
         edit("crops", lambda x: x[4] == "1" and x[2] == "test",
              set_cols(heldout_genus="0"))),
        ("11", "heldout_genera.csv missing a genus", None),
        ("11", "the draw's genera not those of heldout_genera.csv", None),
    ]
    # the faults needing more than one row changed
    gl = load_csv(os.path.join(out, "groups.csv"))

    def groups_csv_wrong(f):
        rows = load_csv(os.path.join(f, "groups.csv"))
        rows[0]["partition"] = {"train": "test", "validation": "test",
                                "test": "train"}[rows[0]["partition"]]
        C._csv(os.path.join(f, "groups.csv"), list(rows[0].keys()),
               [list(r.values()) for r in rows])

    def regroup(f, moves):
        """moves: {(source, group): new partition}, in every file."""
        for s in R.SETS:
            def g(rows):
                outr = []
                for x in rows:
                    p = moves.get((x[1], x[3]))
                    if p:
                        x = list(x)
                        x[5] = p
                        x[2] = "heldout" if (p == "train" and x[4] == "1") else p
                    outr.append(x)
                return outr
            rewrite(f, s, g)
        rows = load_csv(os.path.join(f, "groups.csv"))
        for r in rows:
            r["partition"] = moves.get((r["source"], r["group"]), r["partition"])
        C._csv(os.path.join(f, "groups.csv"), list(rows[0].keys()),
               [list(r.values()) for r in rows])

    fw = next(x for x in gl if x["source"] == "fishwio")
    yb = next(x for x in gl if x["source"] == "yolo-bruv")
    a = next(x for x in gl if x["source"] == "ozfish" and x["stratum"] == "A"
             and x["partition"] == "test")
    b = next(x for x in gl if x["source"] == "ozfish" and x["stratum"] == "B"
             and x["partition"] == "validation")
    special = {
        "groups.csv disagreeing with the files": dict(mutate=groups_csv_wrong),
        "a YOLO-BRUV deployment in validation": dict(
            mutate=lambda f: regroup(f, {("yolo-bruv", yb["group"]): "validation"})),
        "limits the files' own values miss": dict(
            mutate=lambda f: None,
            limits_=dict(LOOSE, fixed_set_min=d["values"]["fixed_set"][50] + 1)),
        "the draw's genera not those of heldout_genera.csv": dict(
            mutate=lambda f: None,
            d_=dict(d, genera=sorted(d["genera"])[1:] + [
                next(g for g in inp.eligible if g not in d["genera"])])),
        "a FishWIO shooting in train": dict(
            mutate=lambda f: regroup(f, {("fishwio", fw["group"]): "train"})),
        "two OzFish deployments in different surveys swapped": dict(
            mutate=lambda f: regroup(f, {("ozfish", a["group"]): "validation",
                                         ("ozfish", b["group"]): "test"})),
        "an input hash not as pinned": dict(
            mutate=lambda f: None,
            man_=dict(man, inputs=dict(man["inputs"], coco_main_sha256={
                "path": "x", "sha256": "0" * 64}))),
        "the draw's values not those of the files": dict(
            mutate=lambda f: None,
            d_=dict(d, values=dict(d["values"], heldout_cap=d["values"]["heldout_cap"] + 1))),
        "the draw's fixed species not those of the files": dict(
            mutate=lambda f: None,
            d_=dict(d, values=dict(d["values"], fixed_species={
                **d["values"]["fixed_species"],
                50: sorted(d["values"]["fixed_species"][50])[1:]}))),
        "heldout_genera.csv missing a genus": dict(
            mutate=lambda f: C._csv(
                os.path.join(f, "heldout_genera.csv"), ["genus"],
                [[g] for g in sorted(d["genera"])[1:]])),
    }
    for num, name, mutate in faults:
        kw = special.get(name, {"mutate": mutate})
        checks, det = trial(name, kw.pop("mutate"), **kw)
        target = C.CHECKS[int(num) - 1]
        failed = [c.split("_")[0] for c, ok in checks.items() if not ok]
        check(f"check {num} fails on {name}", not checks[target],
              f"failed: {failed}")


# --------------------------------------------------------------- 6 check 12
def test_check12(base):
    print("6. check 12")
    run, rules = make_world(os.path.join(base, "w6"))
    real = C.the_draw
    calls = [0]

    def drifting(inp, rules_, limits, log=print):
        calls[0] += 1
        if calls[0] == 2:                  # the second draw differs
            r2 = copy.deepcopy(rules_)
            r2["seed"] += 1
            return real(inp, r2, limits, log)
        return real(inp, rules_, limits, log)

    C.the_draw = drifting
    try:
        refused = raises(lambda: C.cut(run, spec_of(rules, LOOSE), {}, log=quiet),
                         R.RecordError)
    finally:
        C.the_draw = real
    fj = json.load(open(os.path.join(run["out"], "split.failed.json")))
    bad = [c for c, ok in fj["checks"].items() if not ok]
    check("a second draw that differs: refused on check 12 alone, nothing kept",
          refused and bad == [C.CHECKS[11]]
          and not os.path.exists(os.path.join(run["out"], "split"))
          and not os.path.exists(os.path.join(run["out"], "split.part"))
          and not os.path.exists(os.path.join(run["out"], "split.again")),
          str(bad))


if __name__ == "__main__":
    base = tempfile.mkdtemp(prefix="wp22_cut_")
    try:
        run, rules, out = test_clean(base)
        test_attempts(base)
        test_determinism(base, run, rules, out)
        test_refusals(base, run, rules)
        test_faults(base, run, rules, out)
        test_check12(base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
