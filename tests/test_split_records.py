#!/usr/bin/env python3
"""Checks of the v3 record list (splits/records.py; WP22 part 2c-i), on a
small made-up collation, shard sets, raw archives and dev_v1 files built in
a temporary folder.

  1  a clean build: every check passes; counts, groups, strata, species,
     genus (a genus-rank record takes its own name), public ids (OzFish uid,
     FishWIO and YOLO-BRUV raw paths, FathomNet box uuid), background groups
     and strata, ungrouped records
  2  determinism: two builds give byte-identical files; a complete record
     list is never written into
  3  load_draw_input: strata from every set (a group seen only in background
     included), OzFish species, eligible genera; refuses a changed file or
     different rules
  4  planted faults, one at a time; each must stop the build, write nothing
     to records/ and name the right check: a wrong input hash, a key not in
     the collation, a key in the wrong source's tar, a group in two strata,
     a missing raw file, dev_v1 disagreeing, a record count off, an
     ungrouped count off, a stratum conflict not pinned in the spec or
     resolving to another stratum, an unknown OzFish background video, a duplicate
     key, an OzFish key missing from a square set, a grouped record with no
     stratum, a background record's source differing from its tar

    python tests/test_split_records.py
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
import tarfile
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from splits import records as R  # noqa: E402
from splits.spec import load_spec  # noqa: E402

SPEC = load_spec(os.path.join(ROOT, "experiments", "v3_split", "spec.yaml"))
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def h10(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:10]


# ------------------------------------------------------------ the fixture
def make_fixture(tmp, fault=None):
    """Build a tiny world. -> (run, rules, truth). `fault` plants one error."""
    raw = {s: os.path.join(tmp, "raw", s) for s in R.RAW_SOURCES}
    cats = [
        {"id": 101, "name": "Ga alpha", "rank": "Species", "lineage": {"genus": "Ga"}},
        {"id": 102, "name": "Ga beta", "rank": "Species", "lineage": {"genus": "Ga"}},
        {"id": 103, "name": "Gb gamma", "rank": "Species", "lineage": {"genus": "Gb"}},
        {"id": 201, "name": "Gb", "rank": "Genus", "lineage": {"family": "Fx"}},
        {"id": 301, "name": "Fx", "rank": "Family", "lineage": {}},
    ]
    main = {"datasets": [{"id": 1, "name": "yolo-bruv"}, {"id": 2, "name": "fishwio"},
                         {"id": 3, "name": "ozfish"}],
            "categories": cats, "images": [], "annotations": []}
    fn = {"datasets": [{"id": 4, "name": "fathomnet"}], "categories": cats,
          "images": [], "annotations": []}
    ids = {"img": 0, "ann": 0}
    truth = {s: [] for s in R.SETS}     # rows as COLUMNS, per set

    def add_image(doc, uid, ext, ds, prov, groups, sm, cat_ids):
        ids["img"] += 1
        doc["images"].append({"id": ids["img"], "file_name": uid + ext,
                              "dataset_id": ds, "crop_provenance": prov,
                              "groups": groups, "source_meta": sm})
        out = []
        for c in cat_ids:
            ids["ann"] += 1
            doc["annotations"].append({"id": ids["ann"], "image_id": ids["img"],
                                       "category_id": c})
            out.append(ids["ann"])
        return out

    taxon = {c["id"]: c for c in cats}

    def tx(c):
        if c is None:
            return "", "", ""
        t = taxon[c]
        g = t["lineage"].get("genus") or (t["name"] if t["rank"] == "Genus" else "")
        return (str(c), t["name"], g) if t["rank"] == "Species" else ("", "", g)

    # OzFish: survey A (two videos), survey B (one); pre-cropped
    oz = [("A000001", "A", 101), ("A000001", "A", 102), ("A000002", "A", 101),
          ("A000002", "A", 103), ("B000001", "B", 201), ("B000001", "B", 102)]
    for i, (vid, sv, c) in enumerate(oz):
        uid = f"ozfish-{h10(f'oz{i}')}"
        add_image(main, uid, ".png", 3, "pre_cropped",
                  {"survey": sv, "deployment": vid}, {"ozfish_uid": 5000 + i}, [c])
        row = [uid, "ozfish", vid, sv, *tx(c), str(5000 + i)]
        for s in ("crops", "square-m00", "square-m10"):
            truth[s].append(row)
    # FishWIO: sites S1, S2; one video with no metadata (ungrouped); one
    # shipped background crop (no annotation); paths hashed from the raw root
    fw = [("lab1/v1_1_10x10+0+0.jpeg", "sh1", "S1", 101),
          ("lab1/v1_2_10x10+0+0.jpeg", "sh1", "S1", 103),
          ("lab1/v1_3_10x10+0+0.jpeg", "sh1", "S2", 102),   # pinned conflict
          ("lab2/v2_1_10x10+0+0.jpeg", "sh2", "S2", 102),
          ("lab3/v3_1_10x10+0+0.jpeg", "sh3", "S4", 101),   # tied vote:
          ("lab3/v3_2_10x10+0+0.jpeg", "sh3", "S3", 101),   # S3 alphabetical
          ("lab2/v9_1_10x10+0+0.jpeg", "", "", 101),
          ("bg_sand/v2_5_10x10+0+0.jpeg", "sh2", "S2", None)]
    for rel, sh, site, c in fw:
        rel = "data/" + rel
        uid = f"fishwio-{h10(rel)}"
        if fault == "fishwio_site_conflict" and rel.endswith("v1_2_10x10+0+0.jpeg"):
            site = "S2"
        if fault == "no_stratum" and rel.endswith("v1_2_10x10+0+0.jpeg"):
            site = ""
        g = {"site": site, "deployment": sh} if sh else {}
        add_image(main, uid, ".jpg", 2, "pre_cropped", g,
                  {"video_name": rel.split("/")[-1].split("_")[0]},
                  [c] if c else [])
        if fault != "raw_missing" or not rel.endswith("v2_1_10x10+0+0.jpeg"):
            p = os.path.join(raw["fishwio"], *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, "wb").write(b"x")
        resolved = {"sh1": "S1", "sh2": "S2", "sh3": "S3"}.get(sh, "")
        if fault == "fishwio_site_conflict" and sh == "sh1":
            resolved = "S2"
        truth["crops"].append([uid, "fishwio", sh, resolved, *tx(c), rel])
    os.makedirs(raw["fishwio"], exist_ok=True)
    open(os.path.join(raw["fishwio"], "data", "lab1", "._junk.jpeg"), "wb").write(b"j")
    # YOLO-BRUV: frames; keys {uid}-a{ann}; one empty frame (background only)
    yb = [("frames/MET01_01/f1.jpg", "MET01_01", [101, 103]),
          ("frames/MET01_01/f2.jpg", "MET01_01", [102]),
          ("frames/MET01_02/f3.jpg", "MET01_02", [])]
    yb_uid = {}
    for rel, dep, cs in yb:
        uid = f"yolo-bruv-{h10(rel)}"
        yb_uid[rel] = uid
        anns = add_image(main, uid, ".jpg", 1, "frame",
                         {"site": "MET01", "deployment": dep}, {"opcode": dep}, cs)
        p = os.path.join(raw["yolo-bruv"], *rel.split("/"))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(b"f")
        for a, c in zip(anns, cs):
            row = [f"{uid}-a{a}", "yolo-bruv", dep, "", *tx(c), rel]
            for s in ("crops", "square-m00", "square-m10"):
                truth[s].append(row)
    # FathomNet: cut from frames; groups from the groups file; one ungrouped
    fnd = [("box1", "imgU1", "MBARI", "D1", 103), ("box2", "imgU1", "MBARI", "D1", 101),
           ("box3", "imgU2", "SEFSC", "S01", 301), ("box4", "imgU3", "MBARI", "", 102)]
    fn_rows = []
    for box, img, inst, grp, c in fnd:
        uid = f"fn-{h10(box)}"
        add_image(fn, uid, ".jpg", 4, "cut_from_frame", {},
                  {"fathomnet_box_uuid": box, "fathomnet_image_uuid": img,
                   "owner_institution": inst}, [c])
        fn_rows.append({"uid": uid, "inferred_deployment": grp,
                        "fathomnet_image_uuid": img})
        row = [uid, "fathomnet", grp, inst if grp else "", *tx(c), box]
        for s in ("crops", "square-m00", "square-m10"):
            truth[s].append(row)
    # background records: (source, key, frame_key, group, stratum)
    bg = [("ozfish", "ozfish-A000001_L_100-bg00", "ozfish-A000001_L_100", "A000001", "A"),
          ("ozfish", "ozfish-B000001_R_7-bg00", "ozfish-B000001_R_7", "B000001", "B"),
          ("fathomnet", "fathomnet-imgU1-bg00", "fathomnet-imgU1", "D1", "MBARI"),
          ("fathomnet", "fathomnet-imgU3-bg00", "fathomnet-imgU3", "", ""),
          ("yolo-bruv", yb_uid["frames/MET01_02/f3.jpg"] + "-bg00",
           yb_uid["frames/MET01_02/f3.jpg"], "MET01_02", "")]
    if fault == "oz_bg_unknown":
        bg[0] = ("ozfish", "ozfish-Z999999_L_1-bg00", "ozfish-Z999999_L_1", "", "")
    for src, key, fk, grp, st in bg:
        truth["background"].append([key, src, grp, st, "", "", "", fk])

    # write the collation and groups file
    coll = os.path.join(tmp, "collated")
    os.makedirs(coll)
    for name, doc in (("seavision.json", main), ("seavision_fathomnet.json", fn)):
        json.dump(doc, open(os.path.join(coll, name), "w", encoding="utf-8"))
    gpath = os.path.join(coll, "fathomnet_inferred_deployment.csv.gz")
    with gzip.open(gpath, "wt", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, ["uid", "inferred_deployment", "fathomnet_image_uuid"])
        w.writeheader()
        w.writerows(fn_rows)

    # shards: one tar per set and source, key.jpg + key.json members
    shards = os.path.join(tmp, "shards")
    for s in R.SETS:
        rows = [list(r) for r in truth[s]]
        if fault == "not_in_collation" and s == "crops":
            rows.append(["ozfish-ffffffffff", "ozfish"])
        if fault == "wrong_tar" and s == "crops":
            rows = [[r[0], "ozfish" if r[1] == "fishwio" and r[0].startswith(
                "fishwio") and r[4] == "101" else r[1]] + r[2:] for r in rows]
        if fault == "duplicate_key" and s == "crops":
            rows.append(list(rows[0]))
        if fault == "missing_in_square" and s == "square-m10":
            rows = [r for r in rows if r[0] != truth["crops"][0][0]]
        by_src = {}
        for r in rows:
            by_src.setdefault(r[1], []).append(r)
        d = os.path.join(shards, s)
        os.makedirs(d)
        for src, rs in by_src.items():
            with tarfile.open(os.path.join(d, f"{s}-{src}-000000.tar"), "w") as tf:
                for r in rs:
                    meta = {"source": src}
                    if s == "background":
                        meta = {"source": src, "frame_key": r[7], "kind": "background"}
                        if fault == "bg_source" and src == "fathomnet":
                            meta["source"] = "ozfish"
                    for name, payload in ((f"{r[0]}.jpg", b"img"),
                                          (f"{r[0]}.json", json.dumps(meta).encode())):
                        ti = tarfile.TarInfo(name)
                        ti.size = len(payload)
                        tf.addfile(ti, io.BytesIO(payload))
        json.dump({"set": s}, open(os.path.join(d, "build_manifest.json"), "w"))

    # dev_v1 split files (the truth's key, source, group)
    dev = os.path.join(tmp, "dev_v1")
    os.makedirs(dev)
    for s in R.SETS:
        with gzip.open(os.path.join(dev, f"split_{s}.csv.gz"), "wt", newline="",
                       encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["key", "source", "split", "group"])
            for i, r in enumerate(truth[s]):
                grp = r[2]
                if fault == "dev_v1_differs" and s == "crops" and i == 0:
                    grp = "A000099"
                w.writerow([r[0], r[1], "main" if grp else "ungrouped", grp])

    run = {"coco_main": os.path.join(coll, "seavision.json"),
           "coco_fathomnet": os.path.join(coll, "seavision_fathomnet.json"),
           "fathomnet_groups": gpath, "shards": shards, "raw": raw,
           "dev_v1": dev, "out": os.path.join(tmp, "out")}
    rules = copy.deepcopy(SPEC["rules"])
    for name, path in R.input_paths(run).items():
        a, _, b = name.partition("/")
        val = R.sha256_file(path)
        if b:
            rules["inputs"][a][b] = val
        else:
            rules["inputs"][a] = val
    exp, unexp = {}, {}
    for s in R.SETS:
        e, u = {}, {}
        for r in truth[s]:
            e[r[1]] = e.get(r[1], 0) + 1
            if not r[2]:
                u[r[1]] = u.get(r[1], 0) + 1
        exp[s], unexp[s] = e, u
    rules["expected_records"] = exp
    for src in rules["sources"]:
        rules["sources"][src]["stratum_conflicts"] = {}
    if fault != "unpinned_conflict":
        rules["sources"]["fishwio"]["stratum_conflicts"] = {"sh1": "S1",
                                                            "sh3": "S3"}
    rules["expected_ungrouped"] = {s: u for s, u in unexp.items() if u}
    if fault == "wrong_hash":
        rules["inputs"]["coco_main_sha256"] = "0" * 64
    if fault == "count_off":
        rules["expected_records"]["crops"]["ozfish"] += 1
    if fault == "count_shifted":           # same total, one record moved
        rules["expected_records"]["crops"]["ozfish"] += 1
        rules["expected_records"]["crops"]["fathomnet"] -= 1
    if fault == "ungrouped_off":
        rules["expected_ungrouped"]["crops"]["fishwio"] += 1
    return run, rules, truth


def quiet(*a, **k):
    pass


def read_set(out, s):
    return list(R.read_rows(os.path.join(out, "records", f"records_{s}.csv.gz")))


# ---------------------------------------------------------------- tests
def test_clean(tmp):
    print("1. a clean build")
    run, rules, truth = make_fixture(tmp)
    try:
        man = R.build(run, rules, run["out"], provenance={"commit": "test"},
                      log=quiet)
    except R.RecordError as e:
        check("the clean build succeeds", False, str(e)[:160])
        return None, None
    check("every check passes", all(man["checks"].values()), str(man["checks"]))
    ok = all(sorted(read_set(run["out"], s)) == sorted(truth[s]) for s in R.SETS)
    check("every row as the fixture's truth (all four sets)", ok)
    crops = {r[0]: r for r in read_set(run["out"], "crops")}
    gen = [r for r in crops.values() if r[1] == "ozfish" and r[6] == "Gb" and not r[4]]
    check("a genus-rank record takes its own name as genus", len(gen) == 1)
    fw = [r for r in crops.values() if r[1] == "fishwio"]
    check("FishWIO public ids are raw-archive paths",
          all(r[7].startswith("data/") for r in fw) and len(fw) == 8)
    check("a shooting at two sites takes the site most of its crops name",
          {r[3] for r in fw if r[2] == "sh1"} == {"S1"}
          and man["stratum_conflicts"]["fishwio/sh1"] == {
              "counts": {"S1": 2, "S2": 1}, "chosen": "S1"})
    check("a tied vote goes to the stratum first in alphabetical order",
          {r[3] for r in fw if r[2] == "sh3"} == {"S3"}
          and man["stratum_conflicts"]["fishwio/sh3"] == {
              "counts": {"S3": 1, "S4": 1}, "chosen": "S3"})
    yb = [r for r in crops.values() if r[1] == "yolo-bruv"]
    check("YOLO-BRUV keys {uid}-a{ann}, public id the frame path",
          len(yb) == 3 and all("-a" in r[0] and r[7].startswith("frames/") for r in yb))
    check("FathomNet: group from the groups file, stratum the institution",
          any(r[1] == "fathomnet" and r[2] == "D1" and r[3] == "MBARI"
              for r in crops.values()))
    check("ungrouped: FishWIO 1, FathomNet 1 (crops); FathomNet 1 (background)",
          man["ungrouped"]["crops"] == {"fishwio": 1, "fathomnet": 1}
          and man["ungrouped"]["background"] == {"fathomnet": 1})
    check("manifest records the rules fingerprint and provenance",
          len(man["spec_rules_sha256"]) == 64 and man["provenance"] == {"commit": "test"})
    check("no failure report left behind",
          not os.path.exists(os.path.join(run["out"], "records.failed.json")))
    return run, rules


def test_determinism(tmp, run, rules):
    print("2. determinism")
    run2 = dict(run, out=os.path.join(tmp, "out2"))
    R.build(run2, rules, run2["out"], log=quiet)
    same = all(open(os.path.join(run["out"], "records", f"records_{s}.csv.gz"), "rb").read()
               == open(os.path.join(run2["out"], "records", f"records_{s}.csv.gz"), "rb").read()
               for s in R.SETS)
    check("two builds give byte-identical record files", same)
    try:
        R.build(run, rules, run["out"], log=quiet)
        refused = False
    except R.RecordError:
        refused = True
    check("a complete record list is never written into", refused)


def test_draw_input(run, rules):
    print("3. load_draw_input")
    rd = os.path.join(run["out"], "records")
    inp = R.load_draw_input(rd, rules, log=quiet)
    check("strata include a group seen only in background (YOLO-BRUV MET01_02)",
          "MET01_02" in inp.strata["yolo-bruv"][""])
    check("OzFish strata by survey", inp.strata["ozfish"] == {
        "A": ["A000001", "A000002"], "B": ["B000001"]})
    check("FishWIO strata by site, each shooting once",
          inp.strata["fishwio"] == {"S1": ["sh1"], "S2": ["sh2"], "S3": ["sh3"]})
    check("OzFish species-level crops by deployment",
          inp.species_groups == {"101": {"A000001": 1, "A000002": 1},
                                 "102": {"A000001": 1, "B000001": 1},
                                 "103": {"A000002": 1}})
    check("genus of each species from the lineage",
          inp.genus_of == {"101": "Ga", "102": "Ga", "103": "Gb"})
    check("no eligible genera at k = 20 in so small a world", inp.eligible == [])
    r2 = copy.deepcopy(rules)
    r2["seed"] = 1
    try:
        R.load_draw_input(rd, r2, log=quiet)
        refused = False
    except R.RecordError:
        refused = True
    check("refuses a record list built under different rules", refused)
    p = os.path.join(rd, "records_crops.csv.gz")
    keep = open(p, "rb").read()
    open(p, "ab").write(b"\x00")
    try:
        R.load_draw_input(rd, rules, log=quiet)
        refused = False
    except R.RecordError:
        refused = True
    open(p, "wb").write(keep)
    check("refuses a record file changed since it was written", refused)


FAULTS = [   # (fault, check named in the error, problem in the report)
    ("wrong_hash", "inputs", None),
    ("not_in_collation", "no_record_problems", "key not in the collation"),
    ("wrong_tar", "no_record_problems", "tar source differs from the collation"),
    ("fishwio_site_conflict", "no_record_problems",
     "stratum conflicts differ from the spec"),
    ("unpinned_conflict", "no_record_problems",
     "stratum conflicts differ from the spec"),
    ("raw_missing", "no_record_problems", "fishwio record with no public id"),
    ("dev_v1_differs", "14_agrees_with_dev_v1", "14_dev_v1"),
    ("count_off", "1_records_as_shard_builds", None),
    ("count_shifted", "1_records_as_shard_builds", None),
    ("ungrouped_off", "10_ungrouped_as_expected", None),
    ("oz_bg_unknown", "no_record_problems",
     "background frame with unknown OzFish deployment"),
    ("duplicate_key", "no_record_problems", "crops: duplicate key"),
    ("missing_in_square", "ozfish_keys_same_in_crops_and_squares", None),
    ("no_stratum", "no_record_problems",
     "collation: a grouped record with no stratum"),
    ("bg_source", "no_record_problems",
     "background record source differs from its tar"),
]


def test_faults(base):
    print("4. planted faults (each must stop the build, for its own reason)")
    for fault, want, problem in FAULTS:
        tmp = os.path.join(base, fault)
        os.makedirs(tmp)
        run, rules, _ = make_fixture(tmp, fault)
        try:
            R.build(run, rules, run["out"], log=quiet)
            msg = None
        except R.RecordError as e:
            msg = str(e)
        nothing = not os.path.exists(os.path.join(run["out"], "records"))
        named = msg is not None and (want in msg or (want == "inputs"
                                                     and "inputs differ" in msg))
        rep = os.path.join(run["out"], "records.failed.json")
        found = True
        if problem is not None:
            found = os.path.exists(rep) and problem in json.load(
                open(rep, encoding="utf-8"))["problems"]
        check(f"{fault}: stopped, nothing written, names {want}"
              + (f" / '{problem}'" if problem else ""),
              msg is not None and nothing and named and found,
              "" if named and found else str(msg)[:120])


if __name__ == "__main__":
    base = tempfile.mkdtemp(prefix="wp22_records_")
    try:
        t1 = os.path.join(base, "clean")
        os.makedirs(t1)
        run, rules = test_clean(t1)
        if run is not None:
            test_determinism(t1, run, rules)
            test_draw_input(run, rules)
        test_faults(base)
    finally:
        shutil.rmtree(base, ignore_errors=True)
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
