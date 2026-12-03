#!/usr/bin/env python3
"""Checks of the published split and check 13 (splits/publish.py,
experiments/v3_split/publish.py; WP22 part 2d-ii), on the record-list
fixture world (collation files, raw archives, shards), drawn with one genus
held out.

  1  a clean run    every file written; check 13 passes over every record;
                    each published row as worked out by hand from the
                    fixture (OzFish deployments, FishWIO videos incl. the
                    ungrouped one, FathomNet images incl. the ungrouped one,
                    AphiaIDs); the copy into the repository
  2  determinism    the same run from a copy gives identical files
  3  refusals       an existing folder; no split; a split file changed; a
                    split drawn under other limits or rules; a copy onto a
                    non-empty folder or of a changed file
  4  units          a FishWIO video in two shootings and a FathomNet image in
                    two groups are refused, never published
  5  check 13       fails on each of: a deployment's partition changed, a
                    video missing, an image moved to ungrouped, a held-out
                    genus dropped or one added, a YOLO-BRUV record outside
                    test; an unbroken copy passes

    python tests/test_split_publish.py
"""
from __future__ import annotations

import copy
import csv
import gzip
import json
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "experiments", "v3_split"))
from splits import cut as C  # noqa: E402
from splits import publish as P  # noqa: E402
from splits import records as R  # noqa: E402
import test_split_records as recs  # noqa: E402
import publish as entry  # noqa: E402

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


def load_csv(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def world(tmp):
    """The fixture world, its record list and its real draw (one genus
    held out: the tiny world needs looser eligibility). -> (run, spec)."""
    run, rules, _truth = recs.make_fixture(tmp)
    rules["usable"]["q_min"] = 1
    rules["heldout_genera"].update({"n": 1, "eligible_k": 1,
                                    "eligible_min_species": 1})
    R.build(run, rules, run["out"], log=quiet)
    spec = {"rules": rules, "limits": dict(LOOSE)}
    C.cut(run, spec, {"commit": "test"}, log=quiet)
    return run, spec


# ------------------------------------------------------------ 1 clean run
def test_clean(base):
    print("1. a clean run")
    run, spec = world(os.path.join(base, "w1"))
    out = P.publish(run, spec, {"commit": "test"}, log=quiet)
    names = sorted(os.listdir(out))
    check("every file written", names == sorted(P.REPO_FILES + [P.FATHOMNET_FILE]),
          str(names))
    man = json.load(open(os.path.join(out, "published_manifest.json")))
    n_rec = sum(sum(v.values()) for v in spec["rules"]["expected_records"].values())
    check(f"check 13 passes over every record ({man['records_compared']})",
          man["checks"] == {"13_labels_rebuilt_from_published_files": True}
          and man["records_compared"] == n_rec)
    check("manifest hashes equal the files",
          all(R.sha256_file(os.path.join(out, k)) == v
              for k, v in man["files_sha256"].items())
          and len(man["files_sha256"]) == 6)
    split = os.path.join(run["out"], "split")
    gp = {(r["source"], r["group"]): r["partition"]
          for r in load_csv(os.path.join(split, "groups.csv"))}
    oz = load_csv(os.path.join(out, "ozfish_deployments.csv"))
    check("OzFish: one row per deployment, survey and partition as drawn",
          [(r["video_id"], r["survey"], r["partition"]) for r in oz]
          == [("A000001", "A", gp[("ozfish", "A000001")]),
              ("A000002", "A", gp[("ozfish", "A000002")]),
              ("B000001", "B", gp[("ozfish", "B000001")])])
    fw = load_csv(os.path.join(out, "fishwio_videos.csv"))
    want = [("v1", "sh1", "S1", gp[("fishwio", "sh1")]),
            ("v2", "sh2", "S2", gp[("fishwio", "sh2")]),
            ("v3", "sh3", "S3", gp[("fishwio", "sh3")]),
            ("v9", "", "", "ungrouped")]
    check("FishWIO: one row per video, the video with no metadata ungrouped",
          [(r["video_name"], r["shooting"], r["site"], r["partition"])
           for r in fw] == want, str(fw))
    fn = load_csv(os.path.join(out, P.FATHOMNET_FILE))
    check("FathomNet: one row per image (crops' and background's), the "
          "ungrouped one marked",
          [(r["image_uuid"], r["partition"]) for r in fn]
          == [("imgU1", gp[("fathomnet", "D1")]),
              ("imgU2", gp[("fathomnet", "S01")]), ("imgU3", "ungrouped")])
    hg = load_csv(os.path.join(out, "heldout_genera.csv"))
    sg = load_csv(os.path.join(split, "heldout_genera.csv"))
    check("held-out genera as drawn, with AphiaID where a genus-rank "
          "category exists (Gb 201) and blank where not",
          [r["genus"] for r in hg] == [r["genus"] for r in sg] and len(hg) == 1
          and all(r["aphia_id"] == ("201" if r["genus"] == "Gb" else "") for r in hg),
          str(hg))
    col = R.Collation([run["coco_main"], run["coco_fathomnet"]],
                      run["fathomnet_groups"], quiet)
    check("genus_aphia: Gb 201, Ga blank, a family name blank",
          (P.genus_aphia(col, "Gb"), P.genus_aphia(col, "Ga"),
           P.genus_aphia(col, "Fx")) == ("201", "", ""))
    check("fixed_species.csv copied from the split unchanged",
          open(os.path.join(out, "fixed_species.csv"), "rb").read()
          == open(os.path.join(split, "fixed_species.csv"), "rb").read())
    rd = open(os.path.join(out, "README.md"), encoding="utf-8").read()
    check("README says how to rebuild a label, and that YOLO-BRUV is all test",
          "Rebuilding a label" in rd and "every YOLO-BRUV record is test" in rd)
    repo = os.path.join(base, "repo_published")
    copied = P.verify_and_copy(out, repo)
    check("copy into the repository: the six small files, FathomNet's kept "
          "back for Zenodo",
          sorted(os.listdir(repo)) == sorted(P.REPO_FILES)
          and all(copied[n] == man["files_sha256"].get(n, copied[n])
                  for n in copied))
    lines = []
    entry.report(out, log=lines.append)
    check("the report prints the units and check 13",
          any("Check 13: passed" in x for x in lines))
    return run, spec, out


# ----------------------------------------------------------- 2 determinism
def test_determinism(base, run, spec, out):
    print("2. determinism")
    run2 = dict(run, out=os.path.join(base, "w1b"))
    os.makedirs(run2["out"])
    for d in ("records", "split"):
        shutil.copytree(os.path.join(run["out"], d), os.path.join(run2["out"], d))
    out2 = P.publish(run2, spec, {"commit": "test"}, log=quiet)
    same = all(open(os.path.join(out, n), "rb").read()
               == open(os.path.join(out2, n), "rb").read()
               for n in os.listdir(out) if n != "published_manifest.json")
    check("a second run gives identical files", same)


# -------------------------------------------------------------- 3 refusals
def test_refusals(base, run, spec):
    print("3. refusals")
    check("an existing folder is never written into",
          raises(lambda: P.publish(run, spec, {}, log=quiet), R.RecordError))

    def copy_world(name, keep=("records", "split")):
        r = dict(run, out=os.path.join(base, name))
        os.makedirs(r["out"])
        for d in keep:
            shutil.copytree(os.path.join(run["out"], d), os.path.join(r["out"], d))
        return r
    r = copy_world("r_nosplit", keep=("records",))
    check("refuses when there is no split",
          raises(lambda: P.publish(r, spec, {}, log=quiet), R.RecordError))
    r = copy_world("r_changed")
    p = os.path.join(r["out"], "split", "groups.csv")
    open(p, "a", encoding="utf-8").write("x,y,z,test\n")
    check("refuses a split file changed since it was written",
          raises(lambda: P.publish(r, spec, {}, log=quiet), R.RecordError))
    r = copy_world("r_limits")
    s2 = dict(spec, limits=dict(LOOSE, unseen_min=1))
    check("refuses when the spec's limits changed after the draw",
          raises(lambda: P.publish(r, s2, {}, log=quiet), R.RecordError))
    r = copy_world("r_rules")
    s3 = copy.deepcopy(spec)
    s3["rules"]["seed"] = 1
    check("refuses a split drawn under other rules",
          raises(lambda: P.publish(r, s3, {}, log=quiet), R.RecordError))
    r = copy_world("r_records")
    mp = os.path.join(r["out"], "split", "split_manifest.json")
    m = json.load(open(mp))
    k0 = sorted(m["records_manifest_files"])[0]
    m["records_manifest_files"][k0] = "0" * 64    # drawn from another list
    json.dump(m, open(mp, "w"))
    check("refuses a record list other than the one the split was drawn from",
          raises(lambda: P.publish(r, spec, {}, log=quiet), R.RecordError))
    r = copy_world("r_checks")
    mp = os.path.join(r["out"], "split", "split_manifest.json")
    m = json.load(open(mp))
    m["checks"][C.CHECKS[6]] = False
    json.dump(m, open(mp, "w"))
    check("refuses a split whose own checks did not all pass",
          raises(lambda: P.publish(r, spec, {}, log=quiet), R.RecordError))
    r = copy_world("r_c13")
    real = P.check13
    P.check13 = lambda *a, **k: (False, {"planted": ["x"]}, 0)
    try:
        refused = raises(lambda: P.publish(r, spec, {}, log=quiet), R.RecordError)
    finally:
        P.check13 = real
    check("check 13 failing: refused, nothing kept, the reason written",
          refused and not os.path.exists(os.path.join(r["out"], "published"))
          and not os.path.exists(os.path.join(r["out"], "published.part"))
          and "planted" in json.load(open(os.path.join(
              r["out"], "published.failed.json")))["problems"])
    out = os.path.join(run["out"], "published")
    repo = os.path.join(base, "repo_nonempty")
    os.makedirs(repo)
    open(os.path.join(repo, "x.txt"), "w").write("x")
    check("refuses to copy onto a non-empty folder",
          raises(lambda: P.verify_and_copy(out, repo), R.RecordError))
    bad = os.path.join(base, "pub_changed")
    shutil.copytree(out, bad)
    open(os.path.join(bad, "README.md"), "a").write("x")
    check("refuses to copy a published file changed since it was written",
          raises(lambda: P.verify_and_copy(bad, os.path.join(base, "repo_x")),
                 R.RecordError))


# ----------------------------------------------------------------- 4 units
def test_units(base, run):
    print("4. units")
    col = R.Collation([run["coco_main"], run["coco_fathomnet"]],
                      run["fathomnet_groups"], quiet)
    split = os.path.join(run["out"], "split")
    rec = os.path.join(run["out"], "records")
    units, info, prob = P.collect_units(split, rec, col)
    check("control: the fixture's units are all whole", not prob, str(dict(prob)))
    c2 = copy.deepcopy(col)
    fw = sorted(u for u, d in c2.img.items() if d["source"] == "fishwio"
                and d["deployment"] == "sh2")
    c2.img[fw[0]]["video_name"] = "v1"            # v1 belongs to sh1
    _u, _i, prob = P.collect_units(split, rec, c2)
    check("a FishWIO video in two shootings is refused",
          any("fishwio unit in two groups" in k for k in prob), str(list(prob)))
    c3 = copy.deepcopy(col)
    fn = next(u for u, d in c3.img.items() if d["source"] == "fathomnet"
              and d["image_uuid"] == "imgU2")
    c3.img[fn]["image_uuid"] = "imgU1"            # imgU1's group is D1
    _u, _i, prob = P.collect_units(split, rec, c3)
    check("a FathomNet image in two groups is refused",
          any("fathomnet unit in two groups" in k for k in prob), str(list(prob)))
    sp = os.path.join(base, "split_two_parts")
    shutil.copytree(split, sp)
    _edit_split(sp, "square-m00", lambda x: x[1] == "ozfish" and x[5] == "train",
                {2: "validation", 5: "validation"})
    _u, _i, prob = P.collect_units(sp, rec, col)
    check("an OzFish deployment in two partitions is refused",
          any("ozfish unit in two partitions" in k for k in prob), str(list(prob)))
    c4 = copy.deepcopy(col)
    oz = next(u for u, d in c4.img.items() if d["source"] == "ozfish")
    c4.img[oz]["deployment"] = ""
    _u, _i, prob = P.collect_units(split, rec, c4)
    check("a record with no public unit is refused",
          any("no public unit" in k for k in prob), str(list(prob)))


# --------------------------------------------------------------- 5 check 13
def test_check13(base, run, out):
    print("5. check 13 (each must fail on published files broken for it)")
    col = R.Collation([run["coco_main"], run["coco_fathomnet"]],
                      run["fathomnet_groups"], quiet)
    split = os.path.join(run["out"], "split")
    rec = os.path.join(run["out"], "records")
    n = [0]

    def trial(mutate, split_mutate=None):
        n[0] += 1
        f = os.path.join(base, f"c13_{n[0]}")
        shutil.copytree(out, f)
        sp = split
        if split_mutate:
            sp = os.path.join(base, f"c13s_{n[0]}")
            shutil.copytree(split, sp)
            split_mutate(sp)
        mutate(f)
        ok, det, _n = P.check13(f, sp, rec, col)
        return ok, det

    def edit_csv(name, fn):
        def m(f):
            rows = load_csv(os.path.join(f, name))
            rows = fn(rows)
            header = list(load_csv(os.path.join(out, name))[0].keys())
            if name.endswith(".gz"):
                C._gz_csv(os.path.join(f, name), header,
                          [list(r.values()) for r in rows])
            else:
                C._csv(os.path.join(f, name), header, [list(r.values()) for r in rows])
        return m

    def flip(rows, i=0):
        rows[i]["partition"] = {"train": "test", "validation": "train",
                                "test": "validation",
                                "ungrouped": "test"}[rows[i]["partition"]]
        return rows

    ok, det = trial(lambda f: None)
    check("control: an unbroken copy passes", ok, str(det))
    held = [r["genus"] for r in load_csv(os.path.join(out, "heldout_genera.csv"))]
    other = "Gb" if held != ["Gb"] else "Ga"
    faults = [
        ("an OzFish deployment's partition changed",
         edit_csv("ozfish_deployments.csv", flip), None),
        ("a FishWIO video missing",
         edit_csv("fishwio_videos.csv", lambda rows: rows[1:]), None),
        ("a FathomNet image moved to ungrouped",
         edit_csv(P.FATHOMNET_FILE, lambda rows: [
             dict(r, partition="ungrouped") if r["image_uuid"] == "imgU1" else r
             for r in rows]), None),
        ("the held-out genus dropped",
         edit_csv("heldout_genera.csv", lambda rows: []), None),
        ("another genus added as held out",
         edit_csv("heldout_genera.csv",
                  lambda rows: rows + [{"genus": other, "aphia_id": ""}]), None),
        ("a YOLO-BRUV record outside test (in the working split)",
         lambda f: None,
         lambda sp: _edit_split(sp, "crops", lambda x: x[1] == "yolo-bruv",
                                {2: "validation", 5: "validation"})),
    ]
    reason = {"a FishWIO video missing": "unit not in the published files"}
    for name, mutate, smut in faults:
        ok, det = trial(mutate, smut)
        want = reason.get(name, "label rebuilt differs")
        check(f"check 13 fails on {name}, for its own reason",
              not ok and want in det, str(list(det))[:80])


def _edit_split(sp, s, pred, cols):
    rows = list(C.read_split(os.path.join(sp, f"split_{s}.csv.gz")))
    i = next(i for i, x in enumerate(rows) if pred(x))
    for c, v in cols.items():
        rows[i][c] = v
    C._gz_csv(os.path.join(sp, f"split_{s}.csv.gz"), C.SPLIT_COLUMNS, rows)


if __name__ == "__main__":
    base = tempfile.mkdtemp(prefix="wp22_pub_")
    try:
        run, spec, out = test_clean(base)
        test_determinism(base, run, spec, out)
        test_refusals(base, run, spec)
        test_units(base, run)
        test_check13(base, run, out)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
