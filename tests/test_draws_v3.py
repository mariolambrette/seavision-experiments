#!/usr/bin/env python3
"""Checks of the v3 draws (evaluate/draws.py v3 part, evaluate/check_draws.py,
experiments/v3_draws/make.py; schedule WP23), on a made-up world.

  1  sha256 order   make_draws(order="sha256"): a three-deployment example
                    worked by hand (only one division exists; the attempt
                    accepted is the first order starting with it); a
                    k_max per species; the cap stops the run; job label and
                    crop ids required; a repeated crop id refused; WP8's
                    default order untouched (tests/test_usable.py holds its
                    fingerprint)
  2  a clean build  every file written; D1-D12 pass; species sets and k_max
                    as designed; references nested 1..k_max; species by k
                    counted by hand; one draw rebuilt by a third
                    implementation written here; retries happen and are
                    recorded
  3  refusals       an existing output; an input changed since pinning; a
                    spec whose q_min or largest_k differs from the split's;
                    a fixed species that is not usable; the cap reached (in
                    each case nothing is written); spec validation
  4  planted faults each of D1-D12 fails on draws broken for it; an
                    unbroken copy passes them all
  5  D10            a second build that differs: the build fails on D10 and
                    nothing is kept
  6  entry script   make.py refuses a dirty tree and reports from the
                    manifest

    python tests/test_draws_v3.py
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
import sys
import tempfile

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import check_draws as CD  # noqa: E402
from evaluate import draws as D  # noqa: E402
from splits import standards  # noqa: E402
from splits.spec import load_spec, rules_hash  # noqa: E402

SPLIT_SPEC = load_spec(os.path.join(ROOT, "experiments", "v3_split",
                                    "spec.yaml"))
with open(os.path.join(ROOT, "experiments", "v3_draws", "spec.yaml"),
          encoding="utf-8") as _fh:
    REAL_SPEC = yaml.safe_load(_fh)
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


def quiet(*a, **k):
    pass


def hx(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# ------------------------------------------------------------ the world
# Species: id -> (genus, {partition: [crops per deployment]}). Designed so
# that the fixed set at k = 50 is S1, S2, S3, S8 and the k = 100 set S1, S8;
# in test, S4 reaches k = 20, S5 and S7 k = 5, S6 nothing (one deployment).
# S7 and S8 admit few orders (retries); S8 test leaves exactly 10 queries.
WORLD = {
    "200001": ("Alpha", {"validation": [40, 35, 30, 20, 12],
                         "test": [45, 30, 30, 15, 11], "train": [50, 40]}),
    "200002": ("Alpha", {"validation": [30, 25, 12, 8],
                         "test": [28, 26, 14], "train": [30]}),
    "200003": ("Heldo", {"validation": [20, 20, 15, 10],
                         "test": [25, 25, 12], "train": [20, 9]}),
    "200004": ("Beta", {"validation": [5, 5], "test": [15, 10, 8]}),
    "200005": ("Beta", {"test": [6, 12], "train": [7, 7]}),
    "200006": ("Gamma", {"test": [40], "validation": [12]}),
    "200007": ("Gamma", {"test": [3, 4, 10]}),
    "200008": ("Delta", {"validation": [60, 45, 12], "test": [60, 45, 10]}),
}
HELDOUT = ["Heldo"]
FIXED = ["200001", "200002", "200003", "200008"]
K100 = {"200001", "200008"}
ADD_KMAX = {"200001": 100, "200002": 50, "200003": 50, "200004": 20,
            "200005": 5, "200007": 5, "200008": 100}


def _gz(path, header, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _plain(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def make_world(tmp):
    """Write the world's inputs under tmp. -> (run, spec)."""
    rec_dir, split_dir = os.path.join(tmp, "records"), os.path.join(tmp, "split")
    os.makedirs(rec_dir)
    os.makedirs(split_dir)
    recs, split, video = [], [], 0
    oz_keys = []
    for sp, (genus, parts) in WORLD.items():
        for part in ("train", "validation", "test"):
            for n in parts.get(part, []):
                video += 1
                vid = f"A{video:06d}"
                for i in range(n):
                    key = f"ozfish-{hx(f'{vid}|{sp}|{i}')[:10]}"
                    pub = f"uid-{vid}-{sp}-{i:03d}"
                    recs.append([key, "ozfish", vid, "A", sp, f"Sp {sp}",
                                 genus, pub])
                    lab = ("heldout" if part == "train" and genus in HELDOUT
                           else part)
                    split.append([key, "ozfish", lab, vid,
                                  int(genus in HELDOUT), part, pub])
                    oz_keys.append(key)
    # a genus-only OzFish crop and other sources' species crops: ignored
    recs.append(["ozfish-genusonly", "ozfish", "A000001", "A", "", "",
                 "Alpha", "uid-genusonly"])
    split.append(["ozfish-genusonly", "ozfish", "train", "A000001", 0, "train",
                  "uid-genusonly"])
    oz_keys.append("ozfish-genusonly")
    for i in range(30):
        recs.append([f"fishwio-{i:010d}", "fishwio", "S1", "site", "200001",
                     "Sp 200001", "Alpha", f"fw/{i}"])
        split.append([f"fishwio-{i:010d}", "fishwio", "test", "S1", 0, "test",
                      f"fw/{i}"])
        recs.append([f"fn-{i:010d}", "fathomnet", "g1", "inst", "200002",
                     "Sp 200002", "Alpha", f"fnbox{i}"])
        split.append([f"fn-{i:010d}", "fathomnet", "validation", "g1", 0,
                      "validation", f"fnbox{i}"])
    _gz(os.path.join(rec_dir, "records_crops.csv.gz"), D.RECORD_COLUMNS, recs)
    _gz(os.path.join(split_dir, "split_crops.csv.gz"), D.SPLIT_COLUMNS, split)
    # fixed species from the split's own counting function (as WP22 did)
    groups, part_of, genus_of = {}, {}, {}
    for key, src, vid, _s, sp, _n, gen, _p in recs:
        if src == "ozfish" and sp:
            groups.setdefault(sp, {}).setdefault(vid, 0)
            groups[sp][vid] += 1
            genus_of[sp] = gen
    for row in split:
        if row[1] == "ozfish":
            part_of[row[3]] = row[5]
    r = SPLIT_SPEC["rules"]
    v = standards.measure(groups, genus_of, part_of, set(HELDOUT),
                          partitions=r["partitions"],
                          nominal_percent=r["sources"]["ozfish"]["shares_percent"],
                          ks=[50, 100], q_min=10, unseen_k=20)
    assert v["fixed_species"][50] == FIXED, v["fixed_species"][50]
    assert set(v["fixed_species"][100]) == K100, v["fixed_species"][100]
    _plain(os.path.join(split_dir, "fixed_species.csv"), D.FIXED_COLUMNS,
           [[sp, f"Sp {sp}", WORLD[sp][0], int(WORLD[sp][0] in HELDOUT),
             int(sp in K100)] for sp in FIXED])
    man = {"spec_rules_sha256": rules_hash(SPLIT_SPEC),
           "spec_limits": SPLIT_SPEC["limits"],
           "files_sha256": {n: D.sha256_file(os.path.join(split_dir, n))
                            for n in ("split_crops.csv.gz",
                                      "fixed_species.csv")},
           "records_manifest_files": {"records_crops.csv.gz": D.sha256_file(
               os.path.join(rec_dir, "records_crops.csv.gz"))},
           "checks": {"1": True, "13": True},
           "heldout_genera": HELDOUT}
    with open(os.path.join(split_dir, "split_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(man, fh, indent=2, sort_keys=True)
    emb = os.path.join(tmp, "embeddings", "v3")
    for bb in ("bbA", "bbB"):
        for geo, st in (("letterbox", "crops"), ("square_m00", "square-m00")):
            for opt in ("none-orig", "clahe-mirror"):
                for t, chunk in enumerate((oz_keys[::2], oz_keys[1::2])):
                    d = os.path.join(emb, bb, "224px", geo, opt, st,
                                     f"{st}-ozfish-{t:06d}")
                    os.makedirs(d)
                    with open(os.path.join(d, "keys.txt"), "w",
                              encoding="utf-8") as fh:
                        fh.write("\n".join(chunk) + "\n")
    run = {"spec": "experiments/v3_draws/spec.yaml", "records": rec_dir,
           "split": split_dir, "embeddings": emb,
           "out": os.path.join(tmp, "draws", "v3")}
    return run, pin(run, copy.deepcopy(REAL_SPEC))


def pin(run, spec):
    for p in D.INPUTS:
        spec["inputs"][p] = D.sha256_file(D.input_path(run, p))
    return spec


def build(run, spec):
    return D.v3_build(run, spec, {"commit": "test"}, ROOT, log=quiet)


def read_rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write_rows(path, rows, header):
    if path.endswith(".gz"):
        _gz(path, header, [[r[h] for h in header] for r in rows])
    else:
        _plain(path, header, [[r[h] for h in header] for r in rows])


# ------------------------------------------------------------ section 1
def section1():
    print("1. sha256 order in make_draws")
    labels, deps, cid = [], {"sp": {}}, {}
    for dep, n in (("a", 30), ("b", 25), ("c", 12)):
        deps["sp"][("ozfish", dep)] = n
        for i in range(n):
            k = f"{dep}{i:02d}"
            labels.append({"key": k, "species": "sp", "source": "ozfish",
                           "deployment": dep})
            cid[k] = f"pub-{k}"
    res = D.make_draws(labels, deps, 3, 50, 10, 7, max_tries=500,
                       order="sha256", job="toy", crop_id=cid)
    # by hand: only references {a, b} (55) leave >= 10 queries (c, 12); an
    # order works only if its first two deployments are a and b
    for d in range(3):
        first = next(a for a in range(500)
                     if set(sorted("abc", key=lambda x: hx(
                         f"7|toy|{d}|sp|{a}|{x}"))[:2]) == {"a", "b"})
        s = res["draws"][d]["sp"]
        check(f"draw {d}: references from a and b, queries all of c",
              sorted(s["ref_deps"]) == ["ozfish|a", "ozfish|b"]
              and s["query"] == [f"c{i:02d}" for i in range(12)])
        check(f"draw {d}: attempt {first} is the first order starting with a, b",
              res["attempts"][d]["sp"] == first)
        want = sorted((k for k in cid if k[0] in "ab"),
                      key=lambda k: (hx(f"7|toy|{d}|sp|refs|pub-{k}"),
                                     f"pub-{k}"))
        check(f"draw {d}: reference order by sha256 of the public id",
              s["ref"] == want)
    check("retried orders counted", res["redraws"] ==
          sum(res["attempts"][d]["sp"] for d in range(3)))
    two = {"sp": deps["sp"], "sq": {("ozfish", "c"): 12, ("ozfish", "a"): 30}}
    lab2 = labels + [{"key": f"q{i}", "species": "sq", "source": "ozfish",
                      "deployment": "c" if i < 12 else "a"} for i in range(42)]
    cid2 = dict(cid, **{f"q{i}": f"pq{i}" for i in range(42)})
    r2 = D.make_draws(lab2, two, 1, {"sp": 50, "sq": 12}, 10, 7,
                      order="sha256", job="toy", crop_id=cid2)
    check("k_max per species: each filled to its own",
          sum(1 for k in r2["draws"][0]["sq"]["ref"]) in (12, 30)
          and len(r2["draws"][0]["sp"]["ref"]) == 55)
    check("the cap stops the run (DrawError), nothing dropped",
          raises(lambda: D.make_draws(labels, deps, 1, 60, 10, 7, max_tries=50,
                                      order="sha256", job="toy", crop_id=cid),
                 D.DrawError, "no division"))
    check("sha256 needs a job label",
          raises(lambda: D.make_draws(labels, deps, 1, 50, 10, 7,
                                      order="sha256", crop_id=cid), ValueError))
    check("sha256 needs crop ids",
          raises(lambda: D.make_draws(labels, deps, 1, 50, 10, 7,
                                      order="sha256", job="toy"), ValueError))
    bad = dict(cid, b00="pub-a00")
    check("a repeated crop id is refused",
          raises(lambda: D.make_draws(labels, deps, 1, 50, 10, 7,
                                      order="sha256", job="toy",
                                      crop_id=bad), D.DrawError, "repeats"))
    check("an unknown order is refused",
          raises(lambda: D.make_draws(labels, deps, 1, 50, 10, 7,
                                      order="md5"), ValueError))
    a = D.make_draws(labels, deps, 2, 50, 10, 7)
    b = D.make_draws(labels, deps, 2, 50, 10, 7, order="numpy")
    check("default order is NumPy (WP8), as before", a == b
          and "attempts" not in a)
    check("sha256_order ties broken by the item",
          D.sha256_order(["x", "x"], "p") == ["x", "x"]
          and D.sha256_order(["b", "a"], "") == sorted(
              ["b", "a"], key=lambda t: (hx(t), t)))


# ------------------------------------------------------------ section 2
def section2(tmp):
    print("2. a clean build")
    run, spec = make_world(tmp)
    out = build(run, spec)
    names = sorted(os.path.relpath(os.path.join(dp, f), out).replace(os.sep, "/")
                   for dp, _d, fs in os.walk(out) for f in fs)
    check("every file written", names == sorted(
        [f"{j}/{f}" for j in D.JOBS for f in ("draws.csv.gz", "species.csv")]
        + ["species_by_k.csv", "draws_manifest.json"]), str(names))
    with open(os.path.join(out, "draws_manifest.json"), encoding="utf-8") as fh:
        man = json.load(fh)
    check("D1-D12 all pass", all(man["checks"].values())
          and sorted(man["checks"]) == sorted(CD.CHECKS), str(man["checks"]))
    check("no .part or .failed.json left",
          not os.path.exists(out + ".part")
          and not os.path.exists(out + ".failed.json"))
    sp = {j: read_rows(os.path.join(out, j, "species.csv")) for j in D.JOBS}
    check("main jobs: the fixed set, k_max 50",
          all([r["species_id"] for r in sp[j]] == FIXED
              and {r["k_max"] for r in sp[j]} == {"50"}
              for j in ("main-validation", "main-test")))
    check("additional job: every species usable in test, k_max as designed",
          {r["species_id"]: int(r["k_max"]) for r in sp["additional-test"]}
          == ADD_KMAX)
    check("held-out flag and k = 100 flag as fixed_species.csv",
          {r["species_id"]: (r["heldout_genus"], r["in_k100_set"])
           for r in sp["main-test"]}
          == {s: (str(int(WORLD[s][0] in HELDOUT)), str(int(s in K100)))
              for s in FIXED})
    rows = read_rows(os.path.join(out, "additional-test", "draws.csv.gz"))
    by = {}
    for r in rows:
        by.setdefault((r["draw"], r["species_id"]), []).append(r)
    check("references nested: ranks 1..k_max in every draw", all(
        sorted(int(r["rank"]) for r in v if r["role"] == "ref")
        == list(range(1, ADD_KMAX[s] + 1)) for (d, s), v in by.items()))
    check("10 draws per job", {r["draw"] for r in rows}
          == {str(d) for d in range(10)})
    # one draw rebuilt by a third implementation, written here
    w_by = {}
    for r in read_rows(os.path.join(run["records"], "records_crops.csv.gz")):
        if r["source"] == "ozfish" and r["species_id"] == "200008":
            w_by.setdefault(r["group"], []).append(r)
    part = {r["key"]: r["partition"]
            for r in read_rows(os.path.join(run["split"], "split_crops.csv.gz"))}
    test_deps = {g: v for g, v in w_by.items() if part[v[0]["key"]] == "test"}
    att = int(sp["main-test"][FIXED.index("200008")]["attempt_4"])
    order = sorted(test_deps, key=lambda g: hx(f"12345|main-test|4|200008|"
                                               f"{att}|{g}"))
    refs = order[:2] if sum(len(test_deps[g]) for g in order[:1]) < 50 \
        else order[:1]
    pubs = sorted((r["public_id"] for g in refs for r in test_deps[g]),
                  key=lambda p: hx(f"12345|main-test|4|200008|refs|{p}"))[:50]
    mrows = [r for r in read_rows(os.path.join(out, "main-test",
                                               "draws.csv.gz"))
             if r["draw"] == "4" and r["species_id"] == "200008"]
    got = [r["public_id"] for r in sorted(
        (r for r in mrows if r["role"] == "ref"), key=lambda r: int(r["rank"]))]
    check("main-test draw 4, species 200008, rebuilt here: same references",
          got == pubs)
    check("... and its queries are exactly the crops left",
          sorted(r["public_id"] for r in mrows if r["role"] == "query")
          == sorted(r["public_id"] for g in order if g not in refs
                    for r in test_deps[g]))
    retried = sum(int(r[f"attempt_{d}"]) > 0 for j in D.JOBS for r in sp[j]
                  for d in range(10))
    check("retries happen and are recorded", retried > 0
          and man["counts"]["additional-test"]["attempts_over_0"] > 0,
          f"{retried} species-draws retried")
    sbk = {int(r["k"]): r for r in read_rows(os.path.join(out,
                                                          "species_by_k.csv"))}
    check("species by k: fixed set 4 at 50 and 2 at 100; test as designed",
          sbk[50]["fixed_set"] == "4" and sbk[100]["fixed_set"] == "2"
          and [int(sbk[k]["test"]) for k in (1, 5, 20, 50, 100)]
          == [7, 7, 5, 4, 2] and sbk[50]["fixed_set_no_heldout"] == "3"
          and sbk[120]["test"] == "1")
    check("species by k: seed column 12345, the trial's grid",
          {r["seed"] for r in sbk.values()} == {"12345"}
          and sorted(sbk) == REAL_SPEC["species_by_k"]["ks"])
    check("other sources and genus-only crops never drawn",
          not any(r["key"].startswith(("fishwio", "fn-", "ozfish-genusonly"))
                  for j in D.JOBS for r in read_rows(
                      os.path.join(out, j, "draws.csv.gz"))))
    return run, spec, out, man


# ------------------------------------------------------------ section 3
def section3(tmp):
    print("3. refusals")
    run, spec = make_world(tmp)
    build(run, spec)
    check("an existing output is refused",
          raises(lambda: build(run, spec), D.DrawError, "never written into"))
    shutil.rmtree(run["out"])
    with open(D.input_path(run, "fixed_species_sha256"), "a",
              encoding="utf-8") as fh:
        fh.write("\n")
    check("an input changed since pinning: refused, nothing written",
          raises(lambda: build(run, spec), D.DrawError, "is not the pinned")
          and not os.path.exists(run["out"])
          and not os.path.exists(run["out"] + ".part"))
    run, spec = make_world(os.path.join(tmp, "w2"))
    s2 = copy.deepcopy(spec)
    s2["q_min"] = 9
    check("q_min not the split's: refused",
          raises(lambda: build(run, s2), D.DrawError, "q_min differs"))
    s3 = copy.deepcopy(spec)
    s3["largest_k"] = 20
    s3["jobs"]["main-validation"]["ks"] = [1, 5, 20]
    s3["jobs"]["main-test"]["ks"] = [1, 5, 20]
    check("largest_k not the split's: refused",
          raises(lambda: build(run, s3), D.DrawError, "largest_k differs"))
    s4 = copy.deepcopy(spec)
    s4["max_attempts"] = 1
    check("the cap reached: refused, nothing written",
          raises(lambda: build(run, s4), D.DrawError, "no division")
          and not os.path.exists(run["out"])
          and not os.path.exists(run["out"] + ".part"))
    fx = D.input_path(run, "fixed_species_sha256")
    rows = read_rows(fx)
    rows.append({"species_id": "200004", "species_name": "Sp 200004",
                 "genus": "Beta", "heldout_genus": "0", "in_k100_set": "0"})
    write_rows(fx, rows, D.FIXED_COLUMNS)
    s5 = pin(run, copy.deepcopy(spec))
    check("a fixed species that is not usable at 50: refused",
          raises(lambda: build(run, s5), D.DrawError, "not usable"))
    run6, spec6 = make_world(os.path.join(tmp, "w3"))
    sc = D.input_path(run6, "split_crops_sha256")
    rows = read_rows(sc)
    i = next(i for i, r in enumerate(rows) if r["source"] == "ozfish"
             and r["partition"] == "validation")
    rows[i] = dict(rows[i], partition="test", split="test")
    write_rows(sc, rows, D.SPLIT_COLUMNS)
    check("a deployment in two partitions: refused",
          raises(lambda: build(run6, pin(run6, copy.deepcopy(spec6))),
                 D.DrawError, "two partitions"))
    for name, f in (
            ("an order formula the code does not implement",
             lambda s: s["order"].__setitem__("references",
                                              "sha256('{seed}|{crop}')")),
            ("main ks not ending at largest_k",
             lambda s: s["jobs"]["main-test"].__setitem__("ks", [1, 5, 20])),
            ("additional ks without 100",
             lambda s: s["jobs"]["additional-test"].__setitem__(
                 "ks", [1, 5, 20, 50])),
            ("a lower-case pin",
             lambda s: s["inputs"].__setitem__(
                 "split_crops_sha256", s["inputs"]["split_crops_sha256"].lower())),
            ("a job missing", lambda s: s["jobs"].pop("main-test")),
            ("a species_by_k grid without a job's k",
             lambda s: s["species_by_k"].__setitem__("ks", [1, 5, 20, 50])),
            ("another source", lambda s: s.__setitem__("source", "fishwio")),
            ("main job on the wrong partition",
             lambda s: s["jobs"]["main-test"].__setitem__("partition",
                                                          "validation"))):
        s = copy.deepcopy(REAL_SPEC)
        f(s)
        check(f"spec refused: {name}",
              raises(lambda: D.validate_v3_spec(s), D.DrawError))
    check("the committed spec passes validation",
          not raises(lambda: D.validate_v3_spec(copy.deepcopy(REAL_SPEC))))


# ------------------------------------------------------------ section 4
def run_on(folder, run, spec, counts):
    checks, prob = CD.run_checks(folder, run, spec, ROOT, counts, log=quiet)
    return checks, prob


def variant(tmp, run, spec, name, patches, draw_spec=None):
    """Draw with the draw code patched; write the files (no checks). ->
    (folder, counts)."""
    saved = {k: getattr(D, k) for k in patches}
    try:
        for k, v in patches.items():
            setattr(D, k, v)
        ds = draw_spec or spec
        inp = D.v3_inputs(run, ds, ROOT)
        jobs = D.v3_jobs(inp, ds)
        files = D.v3_tables(inp, ds, jobs, D.v3_species_by_k(inp, ds))
        counts = D.v3_counts(ds, jobs)
    finally:
        for k, v in saved.items():
            setattr(D, k, v)
    folder = os.path.join(tmp, name)
    D._write(folder, files)
    return folder, counts


def section4(tmp, run, spec, out, man):
    print("4. planted faults (each check must fail on draws broken for it)")
    counts = man["counts"]
    base, _ = run_on(out, run, spec, counts)
    check("unbroken copy passes every check", all(base.values()), str(base))

    def copy_out(name):
        dst = os.path.join(tmp, name)
        shutil.copytree(out, dst)
        return dst

    def edit(folder, job, fn, which="draws.csv.gz"):
        path = os.path.join(folder, job, which)
        rows = read_rows(path)
        header = (D.DRAW_COLUMNS if which == "draws.csv.gz"
                  else list(rows[0].keys()))
        write_rows(path, fn(rows), header)

    def expect(name, folder, target, c=counts, r=run, s=spec):
        checks, prob = run_on(folder, r, s, c)
        others = [k for k, v in checks.items() if not v and k != target]
        check(f"{target} fails: {name}", not checks[target],
              f"(also: {', '.join(others) or 'none'})")
        return prob

    def first(rows, **kw):
        return next(i for i, r in enumerate(rows)
                    if all(r[k] == v for k, v in kw.items()))

    # D1: a pin that differs
    s = copy.deepcopy(spec)
    s["inputs"]["records_crops_sha256"] = "0" * 64
    expect("a pin that differs from the file", out, "D1_inputs", s=s)
    s = copy.deepcopy(spec)
    s["q_min"] = 11
    expect("q_min not the split spec's", out, "D1_inputs", s=s)
    s = copy.deepcopy(spec)
    s["largest_k"] = 20
    expect("largest_k not the split spec's", out, "D1_inputs", s=s)
    for name, fn in (
            ("the split manifest's rules hash",
             lambda m: m.__setitem__("spec_rules_sha256", "0" * 64)),
            ("the split manifest's limits",
             lambda m: m["spec_limits"].__setitem__("fixed_set_min", 60)),
            ("the split manifest's record of split_crops.csv.gz",
             lambda m: m["files_sha256"].__setitem__("split_crops.csv.gz",
                                                     "0" * 64)),
            ("the split manifest's record of fixed_species.csv",
             lambda m: m["files_sha256"].__setitem__("fixed_species.csv",
                                                     "0" * 64)),
            ("the split manifest's record of the record list",
             lambda m: m["records_manifest_files"].__setitem__(
                 "records_crops.csv.gz", "0" * 64)),
            ("a split check that failed",
             lambda m: m["checks"].__setitem__("13", False))):
        sd = os.path.join(tmp, "split_" + str(abs(hash(name)) % 10**6))
        shutil.copytree(run["split"], sd)
        mp = os.path.join(sd, "split_manifest.json")
        with open(mp, encoding="utf-8") as fh:
            m = json.load(fh)
        fn(m)
        with open(mp, "w", encoding="utf-8") as fh:
            json.dump(m, fh)
        r2 = dict(run, split=sd)
        expect(name + " (re-pinned)", out, "D1_inputs", r=r2,
               s=pin(r2, copy.deepcopy(spec)))

    # D2: a species missing; an extra species
    f = copy_out("d2a")
    edit(f, "main-test", lambda rows: [r for r in rows
                                       if r["species_id"] != "200002"])
    edit(f, "main-test", lambda rows: [r for r in rows
                                       if r["species_id"] != "200002"],
         "species.csv")
    expect("a fixed species missing", f, "D2_species_sets")
    f = copy_out("d2b")
    edit(f, "additional-test",
         lambda rows: [dict(r, k_max="20") if r["species_id"] == "200002"
                       else r for r in rows], "species.csv")
    expect("a k_max not the largest usable", f, "D2_species_sets")
    f = copy_out("d2c")
    edit(f, "main-test", lambda rows: [r for r in rows if not (
        r["draw"] == "3" and r["species_id"] == "200001")])
    expect("a species missing from one draw only", f, "D2_species_sets")
    f = copy_out("d2d")
    edit(f, "main-test", lambda rows: rows + [dict(rows[0], draw="10")])
    expect("a row in draw 10 (draws are 0..9)", f, "D2_species_sets")

    # D3: a key from the training partition; a wrong public id
    train_key = next(r["key"] for r in read_rows(
        os.path.join(run["split"], "split_crops.csv.gz"))
        if r["partition"] == "train" and r["source"] == "ozfish"
        and r["key"] != "ozfish-genusonly"
        and any(x["key"] == r["key"] and x["species_id"] == "200001"
                for x in read_rows(os.path.join(run["records"],
                                                "records_crops.csv.gz"))))

    train_rec = next(r for r in read_rows(os.path.join(
        run["records"], "records_crops.csv.gz")) if r["key"] == train_key)

    def swap_train(rows):
        # consistent in species, deployment and public id: only the
        # partition is wrong
        i = first(rows, species_id="200001", role="query")
        rows[i] = dict(rows[i], key=train_key, deployment=train_rec["group"],
                       public_id=train_rec["public_id"])
        return rows
    f = copy_out("d3a")
    edit(f, "main-test", swap_train)
    expect("a key from the training partition", f, "D3_rows")

    def bad_pub(rows):
        i = first(rows, role="ref")
        rows[i] = dict(rows[i], public_id="uid-wrong")
        return rows
    f = copy_out("d3b")
    edit(f, "main-validation", bad_pub)
    expect("a wrong public id", f, "D3_rows")

    def bad_role(rows):
        i = first(rows, role="query")
        rows[i] = dict(rows[i], role="queries")
        return rows
    f = copy_out("d3c")
    edit(f, "main-validation", bad_role)
    expect("a role that is neither ref nor query", f, "D3_rows")

    def bad_dep(rows):
        qs = [i for i, r in enumerate(rows) if r["draw"] == "0"
              and r["species_id"] == "200001" and r["role"] == "query"]
        deps = sorted({rows[i]["deployment"] for i in qs})
        i = next(i for i in qs if rows[i]["deployment"] == deps[0])
        rows[i] = dict(rows[i], deployment=deps[1])
        return rows
    f = copy_out("d3d")
    edit(f, "main-validation", bad_dep)
    expect("a query row naming another query deployment", f, "D3_rows")

    # D4: a reference crop also listed as a query
    def both_sides(rows):
        i = first(rows, draw="2", species_id="200001", role="ref")
        rows.append(dict(rows[i], role="query", rank=""))
        return rows
    f = copy_out("d4")
    edit(f, "main-validation", both_sides)
    expect("a reference crop also a query", f, "D4_separation")
    recs_v = {r["key"]: r for r in read_rows(os.path.join(
        run["records"], "records_crops.csv.gz")) if r["source"] == "ozfish"}

    def dep_only(rows):
        # a crop of a reference deployment, not among the references, listed
        # as a query: consistent row, deployment on both sides, no crop twice
        i = first(rows, draw="2", species_id="200001", role="ref")
        dep = rows[i]["deployment"]
        used = {r["key"] for r in rows if r["draw"] == "2"
                and r["species_id"] == "200001"}
        k = next(k for k, r in recs_v.items() if r["group"] == dep
                 and r["species_id"] == "200001" and k not in used)
        rows.append(dict(rows[i], role="query", rank="", key=k,
                         public_id=recs_v[k]["public_id"]))
        return rows
    f = copy_out("d4b")
    edit(f, "main-validation", dep_only)
    expect("another crop of a reference deployment as a query", f,
           "D4_separation")

    def crop_only(rows):
        # a reference crop listed again as a query under a query deployment
        i = first(rows, draw="2", species_id="200001", role="ref")
        qd = next(r["deployment"] for r in rows if r["draw"] == "2"
                  and r["species_id"] == "200001" and r["role"] == "query")
        rows.append(dict(rows[i], role="query", rank="", deployment=qd))
        return rows
    f = copy_out("d4c")
    edit(f, "main-validation", crop_only)
    expect("a reference crop as a query under a query deployment", f,
           "D4_separation")

    # D5: a query missing; 9 queries
    def drop_query(rows):
        del rows[first(rows, species_id="200001", role="query")]
        return rows
    f = copy_out("d5a")
    edit(f, "main-test", drop_query)
    expect("a query missing", f, "D5_queries_complete")

    def nine(rows):
        del rows[first(rows, draw="0", species_id="200008", role="query")]
        return rows
    def swapped_query(rows):
        i = first(rows, draw="2", species_id="200001", role="query")
        used = {r["key"] for r in rows if r["draw"] == "2"
                and r["species_id"] == "200001"}
        dep = next(r["deployment"] for r in rows if r["draw"] == "2"
                   and r["species_id"] == "200001" and r["role"] == "ref")
        k = next(k for k, r in recs_v.items() if r["group"] == dep
                 and r["species_id"] == "200001" and k not in used)
        rows[i] = dict(rows[i], key=k, deployment=dep,
                       public_id=recs_v[k]["public_id"])
        return rows
    f = copy_out("d5c")
    edit(f, "main-validation", swapped_query)
    expect("a query swapped for another crop (same count)", f,
           "D5_queries_complete")
    f = copy_out("d5b")
    edit(f, "additional-test", nine)
    p = expect("9 queries (S8 filled to 100 leaves exactly 10)", f,
               "D5_queries_complete")
    check("... reported as fewer than 10",
          any("9 queries < 10" in x for x in p.get("D5_queries_complete", [])))

    # D6: a gap in ranks; an over-long fill
    def gap(rows):
        del rows[first(rows, draw="1", species_id="200002", role="ref",
                       rank="3")]
        return rows
    f = copy_out("d6a")
    edit(f, "main-validation", gap)
    expect("a gap in the ranks", f, "D6_references")

    def ref_from_query_side(rows):
        i = first(rows, draw="1", species_id="200002", role="ref", rank="2")
        q = next(r for r in rows if r["draw"] == "1"
                 and r["species_id"] == "200002" and r["role"] == "query")
        rows[i] = dict(rows[i], key=q["key"], public_id=q["public_id"],
                       deployment=q["deployment"])
        return rows
    f = copy_out("d6c")
    edit(f, "main-validation", ref_from_query_side)
    expect("a reference taken from a query deployment", f, "D6_references")

    def drop_query_dep(rows):
        q = [r for r in rows if r["draw"] == "6" and r["species_id"] == "200001"
             and r["role"] == "query"]
        gone = sorted({r["deployment"] for r in q})[0]
        return [r for r in rows if not (r["draw"] == "6"
                and r["species_id"] == "200001" and r["role"] == "query"
                and r["deployment"] == gone)]
    f = copy_out("d6d")
    edit(f, "main-test", drop_query_dep)
    expect("a whole query deployment missing (reference side too long)", f,
           "D6_references")

    real_fill = D._fill

    def long_fill(order_, counts_, kx):
        ref, q, n, nq = real_fill(order_, counts_, kx)
        if len(q) > 1:                       # one deployment too many
            ref, q = ref + q[:1], q[1:]
            n, nq = n + counts_[ref[-1]], nq - counts_[ref[-1]]
        return ref, q, n, nq
    f, c = variant(tmp, run, spec, "d6b", {"_fill": long_fill})
    expect("an over-long fill (one deployment too many)", f, "D6_references",
           c=c)

    # D7: a NumPy order; a wrong job label; another seed
    import numpy as np

    def numpy_order(items, prefix, ident=str):
        h = int(hx(prefix)[:16], 16)
        items = sorted(items, key=ident)
        return [items[i] for i in np.random.default_rng(h).permutation(
            len(items))]
    def swap_ranks(rows):
        i = first(rows, draw="3", species_id="200002", role="ref", rank="1")
        j = first(rows, draw="3", species_id="200002", role="ref", rank="2")
        rows[i], rows[j] = dict(rows[i], rank="2"), dict(rows[j], rank="1")
        return rows
    f = copy_out("d7e")
    edit(f, "main-test", swap_ranks)
    expect("two references' ranks swapped", f, "D7_orders_rebuilt")
    f, c = variant(tmp, run, spec, "d7a", {"sha256_order": numpy_order})
    expect("a NumPy-ordered draw", f, "D7_orders_rebuilt", c=c)
    real_make = D.make_draws

    def one_label(*a, **k):
        return real_make(*a, **dict(k, job="main-test"))
    f, c = variant(tmp, run, spec, "d7b", {"make_draws": one_label})
    expect("every job drawn under one job label", f, "D7_orders_rebuilt", c=c)
    s = copy.deepcopy(spec)
    s["seed"] = 12346
    f, c = variant(tmp, run, spec, "d7c", {}, draw_spec=s)
    expect("drawn with another seed", f, "D7_orders_rebuilt", c=c)
    seen = {}

    def skip_first(order_, counts_, kx):
        ref, q, n, nq = real_fill(order_, counts_, kx)
        if n >= kx and nq >= 10:
            key = (id(counts_), kx)
            seen[key] = seen.get(key, 0) + 1
            if seen[key] % 2 == 1:           # pass over the first valid order
                return ref, q, n, 0
        return ref, q, n, nq
    f, c = variant(tmp, run, spec, "d7d", {"_fill": skip_first})
    p = expect("the second valid order taken, not the first", f,
               "D7_orders_rebuilt", c=c)
    check("... and only the attempt is wrong (D5, D6 pass)",
          not p.get("D5_queries_complete") and not p.get("D6_references"))

    # D8: a manifest count off by one; species.csv crops wrong
    for field in ("ref_rows", "query_rows", "species", "max_attempt",
                  "attempts_over_0"):
        c = copy.deepcopy(counts)
        c["additional-test"][field] += 1
        expect(f"the manifest's {field} off by one", out, "D8_counts", c=c)
    f = copy_out("d8b")
    edit(f, "main-validation",
         lambda rows: [dict(r, crops=str(int(r["crops"]) + 1))
                       if r["species_id"] == "200003" else r for r in rows],
         "species.csv")
    expect("species.csv crops off by one", f, "D8_counts")

    # D9: a key missing from one option folder's keys.txt
    emb = os.path.join(tmp, "emb_broken")
    shutil.copytree(run["embeddings"], emb)
    drawn = read_rows(os.path.join(out, "main-test", "draws.csv.gz"))[0]["key"]
    for dp, _d, fs in os.walk(os.path.join(emb, "bbB", "224px", "letterbox",
                                           "clahe-mirror")):
        for fn in fs:
            pth = os.path.join(dp, fn)
            with open(pth, encoding="utf-8") as fh:
                keep = [ln for ln in fh if ln.strip() != drawn]
            with open(pth, "w", encoding="utf-8") as fh:
                fh.writelines(keep)
    expect("a drawn key missing from one option folder", out,
           "D9_keys_in_embeddings", r=dict(run, embeddings=emb))
    expect("no option folders at all", out, "D9_keys_in_embeddings",
           r=dict(run, embeddings=os.path.join(tmp, "nowhere")))

    # D11: the k = 100 readout cut short in one draw
    def short100(rows):
        del rows[first(rows, draw="5", species_id="200008", role="ref",
                       rank="100")]
        return rows
    f = copy_out("d11")
    edit(f, "additional-test", short100)
    expect("a k = 100 species with no reference at rank 100", f,
           "D11_k100_readout")
    f = copy_out("d11b")
    edit(f, "additional-test",
         lambda rows: [dict(r, k_max="50") if r["species_id"] == "200001"
                       else r for r in rows], "species.csv")
    expect("a k = 100 species listed with k_max 50", f, "D11_k100_readout")

    # D12: a species-by-k count changed
    f = copy_out("d12")
    path = os.path.join(f, "species_by_k.csv")
    rows = read_rows(path)
    rows = [dict(r, test=str(int(r["test"]) + 1)) if r["k"] == "20" else r
            for r in rows]
    write_rows(path, rows, REAL_SPEC["species_by_k"]["columns"])
    expect("test at k = 20 off by one", f, "D12_species_by_k")
    cols = REAL_SPEC["species_by_k"]["columns"]
    for name, fn, header in (
            ("fixed_set at 50 off by one",
             lambda rr: [dict(r, fixed_set=str(int(r["fixed_set"]) + 1))
                         if r["k"] == "50" else r for r in rr], cols),
            ("fixed_set at 100 off by one",
             lambda rr: [dict(r, fixed_set=str(int(r["fixed_set"]) + 1))
                         if r["k"] == "100" else r for r in rr], cols),
            ("another seed in the seed column",
             lambda rr: [dict(r, seed="trial-1") for r in rr], cols),
            ("the k = 75 row missing",
             lambda rr: [r for r in rr if r["k"] != "75"], cols),
            ("columns in another order",
             lambda rr: rr, cols[:2] + [cols[3], cols[2]] + cols[4:])):
        f = copy_out("d12_" + str(abs(hash(name)) % 10**6))
        path = os.path.join(f, "species_by_k.csv")
        write_rows(path, fn(read_rows(path)), header)
        expect(name, f, "D12_species_by_k")


# ------------------------------------------------------------ section 5
def section5(tmp):
    print("5. D10: a second build that differs")
    run, spec = make_world(tmp)
    real = D.v3_tables
    calls = []

    def drifting(*a, **k):
        files = real(*a, **k)
        calls.append(1)
        if len(calls) > 1:
            files = dict(files)
            files["species_by_k.csv"] += b"#\n"
        return files
    D.v3_tables = drifting
    try:
        ok = raises(lambda: build(run, spec), D.DrawError, "D10_repeatable")
    finally:
        D.v3_tables = real
    with open(run["out"] + ".failed.json", encoding="utf-8") as fh:
        failed = json.load(fh)
    check("the build fails on D10, nothing kept", ok
          and not os.path.exists(run["out"])
          and not os.path.exists(run["out"] + ".part"))
    check("... on D10 alone", [k for k, v in failed["checks"].items() if not v]
          == ["D10_repeatable"], str(failed["checks"]))
    out = build(run, spec)
    check("a clean build afterwards removes the .failed.json",
          os.path.isdir(out) and not os.path.exists(out + ".failed.json"))
    run2, spec2 = make_world(os.path.join(tmp, "again"))
    out2 = build(run2, spec2)
    same = all(open(os.path.join(out, j, f), "rb").read()
               == open(os.path.join(out2, j, f), "rb").read()
               for j in D.JOBS for f in ("draws.csv.gz", "species.csv"))
    check("two builds of the same world give identical files", same)


# ------------------------------------------------------------ section 6
def section6(out):
    print("6. the entry script")
    sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_draws"))
    import make as entry
    lines = []
    entry.report(out, log=lines.append)
    text = "\n".join(lines)
    check("report: fixed set and k = 100 set from the manifest",
          "Fixed set 4 species; k = 100 set 2" in text, text.split("\n")[1])
    check("report: one line per job", all(j in text for j in D.JOBS))
    real_gs, real_build, argv = entry.git_state, entry.draws.v3_build, sys.argv
    called = []
    try:
        entry.git_state = lambda root: {"dirty": True, "status": [" M x"],
                                        "commit": "c"}
        entry.draws.v3_build = lambda *a, **k: called.append(1)
        sys.argv = ["make.py"]
        refused = raises(entry.main, SystemExit, "uncommitted")
        entry.git_state = lambda root: {"dirty": None, "status": None,
                                        "commit": None}
        refused_none = raises(entry.main, SystemExit, "uncommitted")
    finally:
        entry.git_state, entry.draws.v3_build, sys.argv = (real_gs,
                                                           real_build, argv)
    check("a dirty tree (or no git) is refused before anything is drawn",
          refused and refused_none and not called)


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="draws_v3_")
    try:
        section1()
        run, spec, out, man = section2(os.path.join(tmp, "s2"))
        section3(os.path.join(tmp, "s3"))
        section4(os.path.join(tmp, "s4"), run, spec, out, man)
        section5(os.path.join(tmp, "s5"))
        section6(out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\nALL PASSED" if not FAILS else f"\n{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
