#!/usr/bin/env python3
"""Checks of the v3 taxonomy tree (evaluate/taxonomy.py; schedule WP16,
code part 2; project doc "WP16 config decisions"), on a made-up collation
with every answer worked out by hand.

  1  spec        the committed spec is accepted, its pins equal WP22's and
                 WP23's; every tree rule changed is refused, as are other
                 checks, outputs, inputs or expected keys
  2  rules       placeholders dissolved (any case, trimmed) and each family
                 given its own order node; gaps filled, two in a row named
                 from the same taxon; categories at other ranks at their
                 finest rank; the lineage, never the name; AphiaIDs only at
                 a category's own rank; every kind of conflict stops the
                 build; input order plays no part; path, ancestor, route
  3  files       nodes.csv, categories.csv and fault_a_report.csv by hand
  4  build       end to end through v3_build: pins, files, manifest, counts;
                 refusals (pin, existing output, non-empty published/, a
                 category differing between the collation files)
  5  checks      each of T1-T8 fails on a tree broken for it
  6  publish     the copy equals the built files; never onto a non-empty
     and load    folder; load refuses a tampered or failed tree and gives
                 the same routes as the build

    python tests/test_tree.py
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import taxonomy as T  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    """True if fn raises exc (with text in its message); any other exception
    counts as False, not as a crash of the test file."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return isinstance(e, exc) and (text is None or text in str(e))
    return False


def built_or_none(cats, spec):
    try:
        return T.build(cats, spec)
    except Exception as e:  # noqa: BLE001
        check("the made-up world builds", False, repr(e)[:200])
        return None


SPEC = load_yaml_strict(os.path.join(ROOT, "experiments", "v3_tree",
                                     "spec.yaml"))
EP, OV, HX = ("Eupercaria incertae sedis", "  ovalentaria Incertae Sedis ",
              "Hexasterophora incertae sedis")
FISH = {"kingdom": "Animalia", "phylum": "Chordata", "class": "Teleostei"}


def cat(cid, name, rank, **lin):
    return {"id": cid, "name": name, "rank": rank, "aphia_id": cid,
            "lineage": lin}


def world():
    """15 categories. Hand answers in HAND."""
    return {
        1001: cat(1001, "Labrus alpha", "Species", **FISH, order=EP,
                  family="Labridae", genus="Labrus", species="Labrus alpha"),
        1002: cat(1002, "Labrus beta", "Species", **FISH, order=EP,
                  family="Labridae", genus="Labrus", species="Labrus beta"),
        1003: cat(1003, "Lutjanus gamma", "Species", **FISH, order=EP,
                  family="Lutjanidae", genus="Lutjanus",
                  species="Lutjanus gamma"),
        1004: cat(1004, "Acanthurus delta", "Species", **FISH,
                  order="Acanthuriformes", family="Acanthuridae",
                  genus="Acanthurus", species="Acanthurus delta"),
        1005: cat(1005, "Labrus", "Genus", **FISH, order=EP,
                  family="Labridae", genus="Labrus"),
        1006: cat(1006, "Labridae", "Family", **FISH, order=EP,
                  family="Labridae"),
        1007: cat(1007, "Scarinae", "Subfamily", **FISH, order=EP,
                  family=" Labridae "),
        # name says Turrum, lineage says Carangoides: the lineage wins
        1008: cat(1008, "Turrum epsilon", "Species", **FISH,
                  order="Carangiformes", family="Carangidae",
                  genus="Carangoides", species="Turrum epsilon"),
        1009: cat(1009, "Pomacentrus zeta", "Species", **FISH, order=OV,
                  family="Pomacentridae", genus="Pomacentrus",
                  species="Pomacentrus zeta"),
        2001: cat(2001, "Psamminidae", "Family", kingdom="Chromista",
                  phylum="Foraminifera", **{"class": "Monothalamea"},
                  family="Psamminidae"),
        2002: cat(2002, "Heterorete", "Genus", kingdom="Animalia",
                  phylum="Porifera", **{"class": "Hexactinellida"},
                  order=HX, genus="Heterorete"),
        2003: cat(2003, "Actinopterygii", "Gigaclass", kingdom="Animalia",
                  phylum="Chordata"),
        2004: cat(2004, "Chelonia mydas agassizii", "Subspecies",
                  kingdom="Animalia", phylum="Chordata", order="Testudines",
                  family="Cheloniidae", genus="Chelonia",
                  species="Chelonia mydas"),
        2005: cat(2005, "Chelonia mydas", "Species", kingdom="Animalia",
                  phylum="Chordata", **{"class": ""}, order="Testudines",
                  family="Cheloniidae", genus="Chelonia",
                  species="Chelonia mydas"),
        2006: cat(2006, "Sagmatias obliquidens", "Species",
                  kingdom="Animalia", phylum="Chordata",
                  **{"class": "Mammalia"}, subclass="Theria",
                  order="Cetartiodactyla", family="Delphinidae",
                  genus="Sagmatias", tribe="",
                  species="Sagmatias obliquidens"),
    }


OZ = [1001, 1002, 1003, 1004, 1008, 1009]
FIXED = [1001, 1003, 1004]
GAPS = [2001, 2002, 2004, 2005]
HAND = {
    "categories": 15,
    "nodes_by_rank": {"root": 1, "kingdom": 2, "phylum": 3, "class": 5,
                      "order": 9, "family": 9, "genus": 8, "species": 8},
    "filled_nodes": {"order": {"placeholder": 4, "gap": 1},
                     "family": {"gap": 1}, "class": {"gap": 1}},
    "categories_by_node_rank": {"species": 9, "genus": 2, "family": 3,
                                "phylum": 1},
    "categories_with_placeholder": 8,
    "gapped_categories": 4,
    "placeholder_names": ["Eupercaria incertae sedis",
                          "Hexasterophora incertae sedis",
                          "ovalentaria Incertae Sedis"],
    "fixed_species": {"species": 3, "order_nodes": 3, "family_nodes": 3,
                      "genus_nodes": 3},
    "ozfish_species": {"species": 6, "order_nodes": 5,
                       "filled_order_nodes": 3},
    "fault_a_names": {"substitution": 1, "unresolved": 1},
}
AUDIT_SUB = [["genus", "Sagmatias", "Lagenorhynchus", "137020", "Genus", "1",
              "3"]]
AUDIT_UNRES = [["class", "Mammalia", "", "", "", "1", "4"]]


def _csv_text(header, rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([header] + rows)
    return buf.getvalue()


def make_inputs(tmp, cats=None, gaps=GAPS, crlf=False):
    """Write the made-up collation, record list and repo files under tmp.
    -> (run, spec, root)."""
    cats = cats or world()
    root = os.path.join(tmp, "repo")
    os.makedirs(os.path.join(root, "experiments", "v3_split", "published"))
    os.makedirs(os.path.join(root, "experiments", "v3_tree"))
    ids = sorted(cats)
    main = [cats[i] for i in ids[:9]] + [cats[ids[9]]]   # one in both files
    fn = [cats[i] for i in ids[9:]]
    with open(os.path.join(tmp, "main.json"), "w", encoding="utf-8") as fh:
        json.dump({"categories": main, "annotations": []}, fh)
    with open(os.path.join(tmp, "fn.json"), "w", encoding="utf-8") as fh:
        json.dump({"categories": fn, "annotations": []}, fh)
    rec = _csv_text(["key", "source", "group", "stratum", "species_id",
                     "species_name", "genus", "public_id"],
                    [[f"k{i}", "ozfish", "A1", "A", i, "", "", ""]
                     for i in OZ + OZ]
                    + [["kx", "ozfish", "A1", "A", "", "", "Labrus", ""],
                       ["ky", "fathomnet", "g", "i", 2005, "", "", ""]])
    with gzip.open(os.path.join(tmp, "rec.csv.gz"), "wt", encoding="utf-8",
                   newline="") as fh:
        fh.write(rec)
    files = {
        "experiments/v3_split/published/fixed_species.csv": _csv_text(
            ["species_id", "species_name", "genus", "heldout_genus",
             "in_k100_set"], [[i, "", "", 0, 0] for i in FIXED]),
        "lineage_rank_substitutions.csv": _csv_text(T.AUDIT_COLUMNS,
                                                    AUDIT_SUB),
        "lineage_rank_unresolved.csv": _csv_text(T.AUDIT_COLUMNS,
                                                 AUDIT_UNRES),
        "lineage_gaps.csv": _csv_text(T.GAP_COLUMNS,
                                      [[i, "", "", 1, ""] for i in gaps]),
    }
    for rel, text in files.items():
        data = text.encode("utf-8")
        if crlf:
            data = data.replace(b"\n", b"\r\n").rstrip(b"\r\n")
        with open(os.path.join(root, rel), "wb") as fh:
            fh.write(data)
    shutil.copy(os.path.join(ROOT, "experiments", "v3_tree", "spec.yaml"),
                os.path.join(root, "experiments", "v3_tree", "spec.yaml"))
    run = {"spec": "experiments/v3_tree/spec.yaml",
           "coco_main": os.path.join(tmp, "main.json"),
           "coco_fathomnet": os.path.join(tmp, "fn.json"),
           "records_crops": os.path.join(tmp, "rec.csv.gz"),
           "out": os.path.join(tmp, "taxonomy", "v3")}
    spec = copy.deepcopy(SPEC)
    for pin, key in T.PINS.items():
        spec["inputs"][pin] = T.sha256_file(run[key])
    for k, f in spec["inputs"]["repo_files"].items():
        f["sha256_normalised"] = T.sha256_normalised(os.path.join(root,
                                                                  f["path"]))
    spec["expected"] = copy.deepcopy(HAND)
    return run, spec, root


def quiet(*a, **k):
    pass


# ------------------------------------------------------------------ 1 spec
def test_spec():
    print("1 spec")
    check("the committed spec is accepted",
          raises(lambda: T.validate_spec(SPEC)) is False)
    split = load_yaml_strict(os.path.join(ROOT, "experiments", "v3_split",
                                          "spec.yaml"))
    draws = load_yaml_strict(os.path.join(ROOT, "experiments", "v3_draws",
                                          "spec.yaml"))
    check("its collation pins are WP22's, its record list WP23's",
          SPEC["inputs"]["coco_main_sha256"]
          == split["rules"]["inputs"]["coco_main_sha256"]
          and SPEC["inputs"]["coco_fathomnet_sha256"]
          == split["rules"]["inputs"]["coco_fathomnet_sha256"]
          and SPEC["inputs"]["records_crops_sha256"]
          == draws["inputs"]["records_crops_sha256"])
    tmp = tempfile.mkdtemp()
    try:
        pa, pb = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        open(pa, "wb").write(b"x,y\r\n1,2\r\n\r\n")
        open(pb, "wb").write(b"x,y\n1,2")
        check("the normalised hash by hand: CRLF and trailing newlines "
              "ignored, content not",
              T.sha256_normalised(pa) == T.sha256_normalised(pb)
              == hashlib.sha256(b"x,y\n1,2").hexdigest().upper()
              and T.sha256_file(pb) == hashlib.sha256(b"x,y\n1,2")
              .hexdigest().upper() != T.sha256_file(pa))
    finally:
        shutil.rmtree(tmp)
    check("its repo files match their pins (CRLF-safe hash)", all(
        T.sha256_normalised(os.path.join(ROOT, f["path"]))
        == f["sha256_normalised"]
        for f in SPEC["inputs"]["repo_files"].values()))
    bad = []
    for k, v in T.IMPLEMENTED.items():
        s = copy.deepcopy(SPEC)
        s["tree"][k] = (v + ["x"]) if isinstance(v, list) else str(v) + "x"
        if not raises(lambda: T.validate_spec(s), T.TreeError, k):
            bad.append(k)
    s = copy.deepcopy(SPEC)
    s["tree"]["extra"] = 1
    check("every tree rule changed is refused, and an extra one",
          not bad and raises(lambda: T.validate_spec(s), T.TreeError),
          str(bad))
    cases = {
        "checks": lambda s: s["checks"].pop("T8"),
        "outputs": lambda s: s["outputs"]["nodes"]["columns"].pop(),
        "published": lambda s: s["outputs"].__setitem__("published",
                                                        ["nodes.csv"]),
        "pin": lambda s: s["inputs"].__setitem__("coco_main_sha256", "ab"),
        "repo file": lambda s: s["inputs"]["repo_files"].pop("audit_gaps"),
        "expected key": lambda s: s["expected"].pop("fault_a_names"),
        "expected ranks": lambda s: s["expected"]["nodes_by_rank"].pop(
            "genus"),
        "filled reason": lambda s: s["expected"]["filled_nodes"][
            "order"].__setitem__("other", 1),
        "category sum": lambda s: s["expected"][
            "categories_by_node_rank"].__setitem__("phylum", 25),
        "section": lambda s: s.__setitem__("more", {}),
        "version": lambda s: s.__setitem__("version", "v3.1"),
    }
    missed = []
    for name, f in cases.items():
        s = copy.deepcopy(SPEC)
        f(s)
        if not raises(lambda: T.validate_spec(s), T.TreeError):
            missed.append(name)
    check("other checks, outputs, inputs, expected, sections refused",
          not missed, str(missed))


# ----------------------------------------------------------------- 2 rules
def test_rules():
    print("2 rules")
    tree = built_or_none(world(), SPEC)
    if tree is None:
        return
    n = tree.nodes
    ex = {
        "order:[order of Labridae]": ("placeholder", EP),
        "order:[order of Lutjanidae]": ("placeholder", EP),
        "order:[order of Pomacentridae]": ("placeholder", OV.strip()),
        "order:[order of Heterorete]": ("placeholder", HX),
        "order:[order of Psamminidae]": ("gap", ""),
        "family:[family of Heterorete]": ("gap", ""),
        "class:[class of Testudines]": ("gap", ""),
    }
    got = {k: (v["fill_reason"], v["removed_placeholder"])
           for k, v in n.items() if v["filled"]}
    check("the seven filled nodes, reasons and removed names by hand",
          got == ex, str(got))
    check("placeholder dissolved: each family its own order node",
          n["family:Labridae"]["parent_id"] == "order:[order of Labridae]"
          and n["family:Lutjanidae"]["parent_id"]
          == "order:[order of Lutjanidae]"
          and n["order:[order of Labridae]"]["parent_id"] == "class:Teleostei"
          and not any("incertae" in k.lower() for k in n))
    check("any case and surrounding spaces count as a placeholder",
          n["family:Pomacentridae"]["parent_id"]
          == "order:[order of Pomacentridae]")
    check("two missing ranks in a row named from the same taxon",
          n["genus:Heterorete"]["parent_id"] == "family:[family of Heterorete]"
          and n["family:[family of Heterorete]"]["parent_id"]
          == "order:[order of Heterorete]")
    check("a gap above an empty value is filled (class '' is absent)",
          n["order:Testudines"]["parent_id"] == "class:[class of Testudines]")
    check("ranks outside the seven ignored (subclass, tribe)",
          n["order:Cetartiodactyla"]["parent_id"] == "class:Mammalia"
          and not any(k.startswith(("subclass", "tribe")) for k in n))
    p = tree.placement
    check("categories at other ranks at their finest rank present",
          p[1007] == "family:Labridae" and p[2003] == "phylum:Chordata"
          and p[2004] == "species:Chelonia mydas")
    check("values trimmed (' Labridae ' is Labridae)",
          p[1007] == "family:Labridae" and "family: Labridae " not in n)
    check("the lineage, never the name (Turrum epsilon under Carangoides)",
          n["species:Turrum epsilon"]["parent_id"] == "genus:Carangoides"
          and "genus:Turrum" not in n)
    check("AphiaIDs only at a category's own rank",
          n["species:Chelonia mydas"]["aphia_id"] == 2005
          and n["family:Labridae"]["aphia_id"] == 1006
          and n["genus:Labrus"]["aphia_id"] == 1005
          and n["phylum:Chordata"]["aphia_id"] == ""
          and n["order:[order of Labridae]"]["aphia_id"] == "")
    counts = {r: sum(1 for v in n.values() if v["rank"] == r)
              for r in HAND["nodes_by_rank"]}
    check("node counts by rank by hand", counts == HAND["nodes_by_rank"],
          str(counts))
    check("path, ancestor and route",
          tree.path("genus:Labrus") == ["root:Biota", "kingdom:Animalia",
                                        "phylum:Chordata", "class:Teleostei",
                                        "order:[order of Labridae]",
                                        "family:Labridae", "genus:Labrus"]
          and tree.ancestor("species:Labrus beta", "order")
          == "order:[order of Labridae]"
          and tree.ancestor("family:Labridae", "genus") is None
          and tree.route(1003, ["order", "family", "genus", "species"])
          == {"order": "order:[order of Lutjanidae]",
              "family": "family:Lutjanidae", "genus": "genus:Lutjanus",
              "species": "species:Lutjanus gamma"})
    # conflicts
    w = world()
    w[1003]["lineage"]["family"] = "Labridae"     # Labridae under two orders?
    w[1003]["lineage"]["order"] = "Perciformes"
    check("a node reached from two parents stops the build",
          raises(lambda: T.build(w, SPEC), T.TreeError, "two parents"))
    w = world()
    w[1002]["lineage"]["order"] = ""             # a gap where 1001 has EP
    check("a filled node reached with two reasons stops the build",
          raises(lambda: T.build(w, SPEC), T.TreeError, "reached as"))
    w = world()
    w[1002]["lineage"]["order"] = "Labroidei incertae sedis"
    check("... or with two removed placeholders",
          raises(lambda: T.build(w, SPEC), T.TreeError, "reached as"))
    w = world()
    w[3001] = cat(3001, "Labrus beta", "Species",
                  **w[1002]["lineage"])           # a duplicate species
    check("two categories of one rank at one node stop the build",
          raises(lambda: T.build(w, SPEC), T.TreeError, "both at their own"))
    w = world()
    w[3002] = cat(3002, "Nothing", "Genus", tribe="x", genus="  ")
    check("a category with no rank in its lineage stops the build",
          raises(lambda: T.build(w, SPEC), T.TreeError, "no rank"))
    w = world()
    w[3003] = cat(3003, "Only placeholder", "Order", order=EP)
    check("... as does one whose only rank is a placeholder",
          raises(lambda: T.build(w, SPEC), T.TreeError, "no rank"))
    w = world()
    w[1003]["lineage"]["order"] = "Perciformes"
    w[1003]["lineage"]["family"] = "Labridae"
    w[1009]["lineage"]["genus"] = "Lutjanus"
    try:
        T.build(w, SPEC)
        n_conf = 0
    except T.TreeError as e:
        n_conf = int(str(e).split()[0])
    check("every conflict listed, not only the first", n_conf >= 2,
          str(n_conf))
    rev = {k: world()[k] for k in sorted(world(), reverse=True)}
    audit = {"substitution": [dict(zip(T.AUDIT_COLUMNS, r))
                              for r in AUDIT_SUB],
             "unresolved": [dict(zip(T.AUDIT_COLUMNS, r))
                            for r in AUDIT_UNRES]}
    check("input order plays no part (same bytes)",
          T.tables(T.build(rev, SPEC), audit) == T.tables(tree, audit))


# ----------------------------------------------------------------- 3 files
def test_files():
    print("3 files")
    audit = {"substitution": [dict(zip(T.AUDIT_COLUMNS, r))
                              for r in AUDIT_SUB],
             "unresolved": [dict(zip(T.AUDIT_COLUMNS, r)) for r in
                            AUDIT_UNRES + [["phylum", "Ctenophora", "", "",
                                            "", "28", "6195"]]]}
    tree = built_or_none(world(), SPEC)
    if tree is None:
        return
    f = T.tables(tree, audit)
    nodes = f["nodes.csv"].decode().splitlines()
    check("nodes.csv header", nodes[0] == ",".join(T.NODE_COLUMNS))
    check("root first, then by rank, then id",
          nodes[1] == "root:Biota,root,Biota,,0,,,"
          and nodes[2:4] == ["kingdom:Animalia,kingdom,Animalia,root:Biota,"
                             "0,,,", "kingdom:Chromista,kingdom,Chromista,"
                             "root:Biota,0,,,"]
          and nodes[-1].startswith("species:Turrum epsilon,species,"))
    check("a filled row by hand", "order:[order of Labridae],order,"
          "[order of Labridae],class:Teleostei,1,placeholder,"
          "Eupercaria incertae sedis," in nodes)
    check("a gap row by hand", "family:[family of Heterorete],family,"
          "[family of Heterorete],order:[order of Heterorete],1,gap,," in nodes)
    check("a real row with its AphiaID", "genus:Labrus,genus,Labrus,"
          "family:Labridae,0,,,1005" in nodes)
    check("a header and 45 nodes (1 + 2 + 3 + 5 + 9 + 9 + 8 + 8)",
          len(nodes) == 1 + 45)
    cats = f["categories.csv"].decode().splitlines()
    check("categories.csv by hand (sorted by id; the collation's rank)",
          cats[0] == ",".join(T.CATEGORY_COLUMNS)
          and cats[1] == "1001,Labrus alpha,Species,species:Labrus alpha,"
          "species"
          and cats[7] == "1007,Scarinae,Subfamily,family:Labridae,family"
          and cats[-1] == "2006,Sagmatias obliquidens,Species,"
          "species:Sagmatias obliquidens,species" and len(cats) == 16)
    fa = f["fault_a_report.csv"].decode().splitlines()
    check("fault-A report by hand: sorted by status, rank, name; a name "
          "not in the tree has no node",
          fa == [",".join(T.FAULT_A_COLUMNS),
                 "substitution,genus,Sagmatias,Lagenorhynchus,137020,1,3,"
                 "genus:Sagmatias",
                 "unresolved,phylum,Ctenophora,,,28,6195,",
                 "unresolved,class,Mammalia,,,1,4,class:Mammalia"], str(fa))
    check("LF line endings, UTF-8, final newline", all(
        b"\r" not in v and v.endswith(b"\n") for v in f.values()))


# ----------------------------------------------------------------- 4 build
def test_build():
    print("4 build")
    tmp = tempfile.mkdtemp()
    try:
        run, spec, root = make_inputs(tmp, crlf=True)
        try:
            out = T.v3_build(run, spec, {"commit": "test"}, root, log=quiet)
        except T.TreeError as e:
            check("the made-up world builds through v3_build", False, str(e))
            return
        m = json.load(open(os.path.join(out, T.MANIFEST), encoding="utf-8"))
        check("built; every check passes; nothing left over",
              all(m["checks"].values()) and list(m["checks"]) == T.CHECKS
              and not os.path.exists(out + ".part")
              and not os.path.exists(out + ".failed.json"))
        check("counts in the manifest equal the hand answers",
              m["counts"] == HAND, str(m["counts"]))
        check("files hashed in the manifest; inputs recorded",
              sorted(m["files_sha256"]) == sorted(T.FILES) and all(
                  T.sha256_file(os.path.join(out, k)) == h
                  for k, h in m["files_sha256"].items())
              and m["inputs_sha256"]["coco_main_sha256"]
              == spec["inputs"]["coco_main_sha256"]
              and m["spec_sha256"] == T.sha256_file(
                  os.path.join(root, run["spec"])))
        check("repo files pinned CRLF-safe (written with CRLF, no final "
              "newline)", m["checks"]["T1"])
        check("an existing output refused",
              raises(lambda: T.v3_build(run, spec, {}, root, log=quiet),
                     T.TreeError, "never written into"))
    finally:
        shutil.rmtree(tmp)
    tmp = tempfile.mkdtemp()
    try:
        run, spec, root = make_inputs(tmp)
        s = copy.deepcopy(spec)
        s["inputs"]["coco_fathomnet_sha256"] = "0" * 64
        check("a pin mismatch refused before anything is written",
              raises(lambda: T.v3_build(run, s, {}, root, log=quiet),
                     T.TreeError, "T1:")
              and not os.path.exists(run["out"])
              and not os.path.exists(run["out"] + ".part")
              and not os.path.exists(run["out"] + ".failed.json"))
        s = copy.deepcopy(spec)
        s["inputs"]["repo_files"]["audit_gaps"]["sha256_normalised"] = "A" * 64
        check("a repo-file pin mismatch refused",
              raises(lambda: T.v3_build(run, s, {}, root, log=quiet),
                     T.TreeError, "lineage_gaps.csv"))
        os.makedirs(T.published_dir(root))
        open(os.path.join(T.published_dir(root), "x"), "w").close()
        check("a non-empty published/ refused before building",
              raises(lambda: T.v3_build(run, spec, {}, root, log=quiet),
                     T.TreeError, "not empty")
              and not os.path.exists(run["out"]))
    finally:
        shutil.rmtree(tmp)
    tmp = tempfile.mkdtemp()
    try:
        run, spec, root = make_inputs(tmp)
        doc = json.load(open(run["coco_main"], encoding="utf-8"))
        doc["categories"][-1]["lineage"]["genus"] = "Other"
        json.dump(doc, open(run["coco_main"], "w", encoding="utf-8"))
        check("a category differing between the collation files refused",
              raises(lambda: T.load_categories([run["coco_main"],
                                                run["coco_fathomnet"]]),
                     T.TreeError, "differs"))
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------- 5 checks
def _built(tmp):
    """A clean tree written to a folder (no checks run yet). -> (folder,
    inp, spec, root, run)."""
    run, spec, root = make_inputs(tmp)
    inp = T.read_inputs(run, spec, root)
    folder = os.path.join(tmp, "t")
    os.makedirs(folder)
    for name, data in T.tables(T.build(inp.categories, spec),
                               inp.audit).items():
        with open(os.path.join(folder, name), "wb") as fh:
            fh.write(data)
    return folder, inp, spec, root, run


def _edit(folder, name, fn):
    path = os.path.join(folder, name)
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    rows = fn(rows)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\n").writerows(rows)


def _set(rows, key, col, value, header=None):
    h = header or rows[0]
    for r in rows[1:]:
        if r[0] == key:
            r[h.index(col)] = value
    return rows


def test_checks():
    print("5 checks (each fails on a tree broken for it)")
    tmp = tempfile.mkdtemp()
    try:
        folder, inp, spec, root, _ = _built(tmp)
        ok, prob, _ = T.run_checks(folder, inp, spec, root)
        check("the clean tree passes T1-T7", all(ok.values()), str(prob))
        clean = {n: open(os.path.join(folder, n), "rb").read()
                 for n in T.FILES}

        def case(name, which, breaker, spec_=None, inp_=None):
            for n, b in clean.items():
                with open(os.path.join(folder, n), "wb") as fh:
                    fh.write(b)
            breaker()
            ok_, prob_, _ = T.run_checks(folder, inp_ or inp, spec_ or spec,
                                         root)
            check(f"{which}: {name}", not ok_[which],
                  "" if not ok_[which] else "not caught")

        gaps_path = os.path.join(root, "lineage_gaps.csv")
        gaps_text = open(gaps_path, "rb").read()

        def t1():
            with open(gaps_path, "ab") as fh:
                fh.write(b"\n9999,x,Family,1,order")
        case("a repo file changed after reading", "T1", t1)
        with open(gaps_path, "wb") as fh:
            fh.write(gaps_text)
        inp1 = copy.copy(inp)
        inp1.hashes = dict(inp.hashes, coco_main_sha256="0" * 64)
        case("a recorded input hash not the pin", "T1", lambda: None,
             inp_=inp1)
        case("a category at the wrong rank", "T2", lambda: _edit(
            folder, "categories.csv", lambda r: _set(_set(
                r, "1001", "node_id", "genus:Labrus"), "1001", "node_rank",
                "genus")))
        case("a category at another rank placed above its finest rank",
             "T2", lambda: _edit(folder, "categories.csv", lambda r: _set(
                 _set(r, "1007", "node_id", "class:Teleostei"), "1007",
                 "node_rank", "class")))
        case("a category placed twice", "T2", lambda: _edit(
            folder, "categories.csv", lambda r: r + [r[1]]))
        case("a category missing", "T2", lambda: _edit(
            folder, "categories.csv", lambda r: r[:-1]))
        case("a node without its category's AphiaID", "T2", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(r, "genus:Labrus",
                                                "aphia_id", "")))
        case("a node skipping a rank", "T3", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(r, "genus:Lutjanus",
                                                "parent_id",
                                                "order:[order of Lutjanidae]")))
        case("a second root", "T3", lambda: _edit(
            folder, "nodes.csv", lambda r: r + [["root:Other", "root",
                                                 "Other", "", "0", "", "",
                                                 ""]]))
        case("a parent that does not exist", "T3", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(r, "species:Labrus beta",
                                                "parent_id", "genus:Nowhere")))
        case("an id that is not rank:name", "T3", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(r, "genus:Labrus", "name",
                                                "Labrusx")))
        case("a name at two ranks", "T4", lambda: _edit(
            folder, "nodes.csv", lambda r: r + [[
                "genus:Labridae", "genus", "Labridae", "family:Labridae",
                "0", "", "", ""]]))
        case("a bracket in a real name", "T4", lambda: _edit(
            folder, "nodes.csv", lambda r: r + [[
                "genus:[Odd]", "genus", "[Odd]", "family:Labridae", "0", "",
                "", ""]]))
        case("a filled name not in the spec's form", "T4", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(
                r, "order:[order of Labridae]", "name",
                "[family of Labridae]")))
        case("a placeholder left in the tree", "T5", lambda: _edit(
            folder, "nodes.csv", lambda r: r + [[
                "genus:Eupercaria incertae sedis", "genus",
                "Eupercaria incertae sedis", "family:Labridae", "0", "", "",
                ""]]))
        case("a filled node with two children", "T5", lambda: _edit(
            folder, "nodes.csv", lambda r: r + [[
                "genus:Extra", "genus", "Extra",
                "family:[family of Heterorete]", "0", "", "", ""]]))
        case("a filled node without its reason", "T5", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(
                r, "order:[order of Psamminidae]", "fill_reason", "")))
        case("a gap carrying a removed placeholder", "T5", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(
                r, "order:[order of Psamminidae]", "removed_placeholder",
                EP)))
        case("a placeholder node without the name removed", "T5",
             lambda: _edit(folder, "nodes.csv", lambda r: _set(
                 r, "order:[order of Labridae]", "removed_placeholder", "")))
        case("a real node with a fill reason", "T5", lambda: _edit(
            folder, "nodes.csv", lambda r: _set(r, "genus:Labrus",
                                                "fill_reason", "gap")))
        case("a fixed species without a genus", "T6", lambda: _edit(
            folder, "categories.csv", lambda r: _set(_set(
                r, "1004", "node_id", "family:Acanthuridae"), "1004",
                "node_rank", "family")))
        s6 = copy.deepcopy(spec)
        s6["expected"]["fixed_species"]["order_nodes"] = 4
        case("fixed-set counts not as expected", "T6", lambda: None,
             spec_=s6)
        s6 = copy.deepcopy(spec)
        s6["expected"]["ozfish_species"]["filled_order_nodes"] = 2
        case("OzFish counts not as expected", "T6", lambda: None, spec_=s6)
        s7 = copy.deepcopy(spec)
        s7["expected"]["nodes_by_rank"]["genus"] = 9
        case("node counts not as expected", "T7", lambda: None, spec_=s7)
        s7 = copy.deepcopy(spec)
        s7["expected"]["filled_nodes"]["class"]["gap"] = 2
        case("filled counts not as expected", "T7", lambda: None, spec_=s7)
        s7 = copy.deepcopy(spec)
        s7["expected"]["placeholder_names"] = HAND["placeholder_names"][:2]
        case("placeholder names not as expected", "T7", lambda: None,
             spec_=s7)
        inp7 = copy.copy(inp)
        inp7.gaps = set(GAPS[:3])
        case("gapped categories not the audit's", "T7", lambda: None,
             inp_=inp7)
        inp7 = copy.copy(inp)
        inp7.categories = copy.deepcopy(inp.categories)
        inp7.categories[1009]["lineage"]["order"] = "Ovalentaria"
        case("placeholders in the collation recounted", "T7", lambda: None,
             inp_=inp7)
        case("a fault-A name with no node", "T7", lambda: _edit(
            folder, "fault_a_report.csv", lambda r: _set(
                r, "unresolved", "node_id", "")))
    finally:
        shutil.rmtree(tmp)
    # T8: a second build that differs.
    tmp = tempfile.mkdtemp()
    real = T.tables
    calls = {"n": 0}

    def flaky(tree, audit):
        calls["n"] += 1
        f = real(tree, audit)
        if calls["n"] == 2:
            f["nodes.csv"] += b"x"
        return f
    try:
        run, spec, root = make_inputs(tmp)
        T.tables = flaky
        r = raises(lambda: T.v3_build(run, spec, {}, root, log=quiet),
                   T.TreeError, "T8")
        T.tables = real
        fpath = run["out"] + ".failed.json"
        failed = (json.load(open(fpath, encoding="utf-8"))
                  if os.path.exists(fpath) else {"checks": {"T8": None}})
        check("T8: a second build differing fails; nothing kept; reasons "
              "written", r and not os.path.exists(run["out"])
              and not os.path.exists(run["out"] + ".part")
              and failed["checks"]["T8"] is False
              and all(v for k, v in failed["checks"].items() if k != "T8"))
        out = T.v3_build(run, spec, {}, root, log=quiet)
        check("a later clean build removes the failure record",
              os.path.exists(out)
              and not os.path.exists(run["out"] + ".failed.json"))
    finally:
        T.tables = real
        shutil.rmtree(tmp)


# ---------------------------------------------------------- 6 publish/load
def test_publish_load():
    print("6 publish and load")
    tmp = tempfile.mkdtemp()
    try:
        run, spec, root = make_inputs(tmp)
        out = T.v3_build(run, spec, {}, root, log=quiet)
        pub = T.publish(out, root)
        check("published: nodes.csv and categories.csv, equal to the built",
              sorted(os.listdir(pub)) == ["categories.csv", "nodes.csv"]
              and all(open(os.path.join(pub, n), "rb").read()
                      == open(os.path.join(out, n), "rb").read()
                      for n in ("nodes.csv", "categories.csv")))
        check("never onto a non-empty folder",
              raises(lambda: T.publish(out, root), T.TreeError, "not empty"))
        built = T.build(T.read_inputs(run, spec, root).categories, spec)
        tree = T.load(out, spec)
        rr = spec["tree"]["route_ranks"]
        check("load gives the build's nodes, placements and routes",
              tree.placement == built.placement
              and tree.nodes == built.nodes
              and all(tree.route(c, rr) == built.route(c, rr)
                      for c in built.placement))
        m = os.path.join(out, T.MANIFEST)
        man = json.load(open(m, encoding="utf-8"))
        with open(os.path.join(out, "nodes.csv"), "ab") as fh:
            fh.write(b"genus:X,genus,X,family:Labridae,0,,,\n")
        check("load refuses a file differing from its manifest",
              raises(lambda: T.load(out, spec), T.TreeError, "differs"))
        shutil.rmtree(pub)
        check("publish refuses it too", raises(lambda: T.publish(out, root),
                                               T.TreeError, "differs"))
        bad = dict(man, checks=dict(man["checks"], T4=False))
        json.dump(bad, open(m, "w", encoding="utf-8"))
        check("load refuses a tree whose checks did not all pass",
              raises(lambda: T.load(out, spec), T.TreeError, "did not all"))
        os.remove(m)
        check("load refuses a folder without a manifest",
              raises(lambda: T.load(out, spec), T.TreeError, "no "))
    finally:
        shutil.rmtree(tmp)


def main():
    test_spec()
    test_rules()
    test_files()
    test_build()
    test_checks()
    test_publish_load()
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
