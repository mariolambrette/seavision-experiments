#!/usr/bin/env python3
"""Checks of the names table (evaluate/names.py; schedule WP25, the text
part; project doc "WP25 config decisions", "The text part"), on a made-up
GBIF archive with every answer worked out by hand.

  1  spec      the committed spec is accepted and its pins equal the v3
               search's and the tree's; its template lists are open_clip's;
               every rule changed is refused
  2  archive   only animal species are read; other ranks, kingdoms and
               languages are not; a line that cannot be read is counted;
               trails of synonyms, loops and dead ends
  3  matching  every step, with homonyms and several candidates; the English
               name by count, ties, case and duplicate rows
  4  table     names.csv by hand, row by row; the same bytes whatever the
               order of the inputs and Python's hash seed
  5  build     end to end; refusals; nothing left behind after a failure
  6  checks    each of N1-N6 fails on a table or an input broken for it;
               N3's reading of the archive agrees with the matching on every
               name and pair of names
  7  load      the table read back; refused if changed or not passed

    python tests/test_names.py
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
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import names as N  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402

FAILS = []
REAL = load_yaml_strict(os.path.join(ROOT, "experiments", "v3_text",
                                     "spec.yaml"))


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, text=None):
    """True if fn raises NamesError (with text in its message); any other
    exception counts as False, not as a crash of the test file."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return isinstance(e, N.NamesError) and (text is None
                                                or text in str(e))
    return False


def group(title, fn):
    """A group that crashes is a failed check, not a stopped test file."""
    print(title)
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(f"{title}: ran to the end", False, repr(e)[:300])


def quiet(*_):
    pass


# ------------------------------------------------------------- the world
TAXON = ["taxonID", "datasetID", "parentNameUsageID", "acceptedNameUsageID",
         "originalNameUsageID", "scientificName", "scientificNameAuthorship",
         "canonicalName", "genericName", "specificEpithet",
         "infraspecificEpithet", "taxonRank", "nameAccordingTo",
         "namePublishedIn", "taxonomicStatus", "nomenclaturalStatus",
         "taxonRemarks", "kingdom", "phylum", "class", "order", "family",
         "genus"]
VERNACULAR = ["taxonID", "vernacularName", "language", "country",
              "countryCode", "sex", "lifeStage", "source"]


def taxon(tid, name, status="accepted", acc="", fam="Labridae", cls="",
          order="Perciformes", kingdom="Animalia", rank="species"):
    return dict.fromkeys(TAXON, "") | {
        "taxonID": tid, "canonicalName": name, "taxonomicStatus": status,
        "acceptedNameUsageID": acc, "specificEpithet": name.split()[-1],
        "taxonRank": rank, "kingdom": kingdom, "phylum": "Chordata",
        "class": cls, "order": order, "family": fam,
        "genus": name.split()[0], "taxonRemarks": 'a "quote', }


TAXA = [
    taxon("10", "Labrus alpha"),
    taxon("11", "Labrus beta"),
    taxon("12", "Crenilabrus gamma", "synonym", "13"),
    taxon("13", "Symphodus gamma"),
    taxon("14", "Turrum delta", "doubtful", fam="Carangidae"),
    taxon("15", "Carangoides deltus", fam="Carangidae"),
    taxon("16", "Naso epsilon", fam="Acanthuridae"),          # no English ...
    taxon("17", "Naso epsilon", "synonym", "16"),             # ... but here
    taxon("18", "Pycno zeta"),                                # both accepted,
    taxon("19", "Chromis zeta"),                              # English here
    taxon("20", "Parapercis eta", cls="Elasmobranchii"),      # none anywhere
    taxon("22", "Aprion iota", fam="Lutjanidae"),             # 2 English
    taxon("21", "Aprion iota", fam="Tettigoniidae"),          # 1
    taxon("23", "Labrus alpha", kingdom="Plantae"),           # not an animal
    taxon("24", "Labrus alpha", rank="genus"),                # not a species
    taxon("25", "Old kappa", "synonym", "26"),                # a trail of two
    taxon("26", "Mid kappa", "homotypic synonym", "27"),
    taxon("27", "New kappa"),
    taxon("28", "Round one", "synonym", "29"),                # a loop
    taxon("29", "Round two", "synonym", "28"),
    taxon("30", "Echeneis mu"),                               # 1 English
    taxon("31", "Echeneis mu", "synonym", "32"),              # another's: 5
    taxon("32", "Echeneis nu"),                               # none by its name
    taxon("33", "Ante lambda"),                               # 1 English
    taxon("34", "Bis lambda"),                                # 2 English
    taxon("35", "Cis lambda"),                                # none
    taxon("36", "Lost xi", "synonym", "999"),                 # trail leaves
    taxon("37", "Par omicron"),                               # 1 English each:
    taxon("9", "Par omicron", fam="Other"),                   # lowest id wins
    taxon("38", "Dis lambda"),                                # 1 English
    taxon("40", "Novus theta", kingdom="Plantae"),            # names that are
    taxon("41", "Novus theta", rank="subspecies"),            # not the fish's
    taxon("42", "Rarus pius"),                                # 1 English
    taxon("43", "Rara pia", "synonym", "42"),
    taxon("44", "Homo pi", "synonym", "10"),                  # another's: 3
    taxon("45", "Obscurus rho"),                              # no English
    taxon("46", "Obscura rha", "synonym", "45"),
    taxon("47", "Alius rho", "synonym", "11"),                # another's: 2
    taxon("48", "Mutus sigmus"),                              # no English
    taxon("49", "Zalabrus gamma", "synonym", "13"),
]
NAMES = [  # (taxonID, name, language), in the file's order
    ("10", "blue wrasse", "en"), ("10", "Red Wrasse", "en"),
    ("10", "Lippfisch", "de"), ("10", "Lippfisch", "de"),
    ("10", "Lippfisch", "de"), ("10", " RED  wrasse ", "en"),
    ("11", "zeta fish", "en"), ("11", "alpha fish", "en"),
    ("13", "green wrasse", "en"), ("15", "yellow jack", "en"),
    ("17", "unicorn", "en"), ("19", "bicolour", "en"),
    ("22", "jobfish", "en"), ("21", "katydid", "en"),
    ("22", "jobfish", "en"), ("23", "a plant", "en"),
    ("27", "kappa fish", "en"), ("30", "sharksucker", "en"),
    *[("31", "remora", "en")] * 5, ("33", "first lambda", "en"),
    ("34", "second lambda", "en"), ("34", "other lambda", "en"),
    ("38", "third lambda", "en"), ("42", "rare fish", "en"), ("37", "far", "en"), ("9", "near", "en"), ("20", "  ", "en"),
]
# id -> (WoRMS name, its other names in WoRMS or None if step 1 is enough)
SPECIES = {
    101: ("Labrus alpha", None), 102: ("Labrus beta", None),
    103: ("Crenilabrus gamma", None),
    104: ("Turrum delta", ["Carangoides deltus", "Turrum delta"]),
    105: ("Naso epsilon", None),
    106: ("Pycno zeta", ["Chromis zeta"]),
    107: ("Parapercis eta", []),
    108: ("Novus theta", ["Vetus theta", "Lost xi"]),
    109: ("Multi lambda", ["Cis lambda", "Bis lambda", "Dis lambda",
                           "Ante lambda"]),
    110: ("Echeneis mu", None),
    111: ("Echeneis nu", []),
    112: ("Rarus pi", ["Homo pi", "Rara pia", "Rarus pius"]),   # 2 votes to 1
    113: ("Obscurus rho", ["Alius rho", "Obscura rha"]),   # its own name votes
    114: ("Novus sigma", ["Mutus sigmus"]),
}
FIXED = [101, 104]
F = {"phylum": "Chordata", "order": "Perciformes"}
A = "Animalia Chordata Perciformes "
HAND = {   # id: how, via, GBIF id and name, family, common, times, listings
    101: ("gbif_name", "", "10", "Labrus alpha", "Labridae", "red wrasse",
          2, 3, A + "Labridae Labrus alpha"),
    102: ("gbif_name", "", "11", "Labrus beta", "Labridae", "zeta fish", 1,
          2, A + "Labridae Labrus beta"),
    103: ("gbif_synonym", "", "13", "Symphodus gamma", "Labridae",
          "green wrasse", 1, 1, A + "Labridae Symphodus gamma"),
    104: ("worms_other_name", "Carangoides deltus", "15",
          "Carangoides deltus", "Carangidae", "yellow jack", 1, 1,
          A + "Carangidae Carangoides deltus"),
    105: ("gbif_name", "", "16", "Naso epsilon", "Acanthuridae", "unicorn",
          1, 1, A + "Acanthuridae Naso epsilon"),
    106: ("worms_other_name", "Chromis zeta", "19", "Chromis zeta",
          "Labridae", "bicolour", 1, 1, A + "Labridae Chromis zeta"),
    107: ("gbif_no_english", "", "20", "Parapercis eta", "Labridae", "", 0,
          0, "Animalia Chordata Elasmobranchii Perciformes Labridae "
             "Parapercis eta"),
    108: ("worms_only", "", "", "", "Thetidae", "", 0, 0,
          "Animalia Chordata Teleostei Thetidae Novus theta"),
    109: ("worms_other_name", "Bis lambda", "34", "Bis lambda", "Labridae",
          "second lambda", 1, 2, A + "Labridae Bis lambda"),
    110: ("gbif_name", "", "30", "Echeneis mu", "Labridae", "sharksucker",
          1, 1, A + "Labridae Echeneis mu"),
    111: ("gbif_no_english", "", "32", "Echeneis nu", "Labridae", "", 0, 0,
          A + "Labridae Echeneis nu"),
    112: ("worms_other_name", "Rarus pius", "42", "Rarus pius", "Labridae",
          "rare fish", 1, 1, A + "Labridae Rarus pius"),
    113: ("gbif_no_english", "", "45", "Obscurus rho", "Labridae", "", 0, 0,
          A + "Labridae Obscurus rho"),
    114: ("worms_other_name", "Mutus sigmus", "48", "Mutus sigmus",
          "Labridae", "", 0, 0, A + "Labridae Mutus sigmus"),
}
EXPECTED = {
    "species": 14,
    "matched_by": {"gbif_name": 4, "gbif_synonym": 1, "worms_other_name": 5,
                   "gbif_no_english": 3, "worms_only": 1},
    "fixed_matched_by": {"gbif_name": 1, "gbif_synonym": 0,
                         "worms_other_name": 1, "gbif_no_english": 0,
                         "worms_only": 0},
    "blank_ranks": {"class": 12, "order": 1},
    "without_english_name": [107, 108, 111, 113, 114], "shared_common_names": 0}


def archive(path, taxa=TAXA, vern=NAMES, odd=True):
    def tsv(head, rows):
        return "".join("\t".join(r) + "\n" for r in [head, *rows])
    t = tsv(TAXON, [[r[c] for c in TAXON] for r in taxa])
    v = tsv(VERNACULAR, [[i, n, lang, "", "", "", "", "a list"]
                         for i, n, lang in vern])
    if odd:                                 # two lines that cannot be read
        t += "99\tLabrus alpha\n"
        v += "10\tblue wrasse\ten\n"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("backbone/Taxon.tsv", t)
        z.writestr("backbone/VernacularName.tsv", v)
        z.writestr("backbone/eml.xml", "<x/>")


def write_csv(path, head, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(head)
        w.writerows(rows)


def worms_doc(species=None):
    return {"species": [
        {"aphia_id": i, "record": {"AphiaID": i, "scientificname": n,
                                   "status": "accepted"},
         "synonyms": [{"scientificname": o} for o in other]}
        for i, (n, other) in (species or SPECIES).items()
        if other is not None]}


class World:
    """A made-up repository, its inputs and a spec pinned to them."""

    def __init__(self, tmp, **kw):
        self.root = os.path.join(tmp, "repo")
        self.zip = os.path.join(tmp, "backbone.zip")
        rec = os.path.join(tmp, "records.csv.gz")
        archive(self.zip, kw.get("taxa", TAXA), kw.get("vern", NAMES))
        ids = list(kw.get("ids", SPECIES))
        with gzip.open(rec, "wt", encoding="utf-8", newline="") as fh:
            fh.write("key,source,species_id\n" + "".join(
                f"k{i}{j},ozfish,{i}\n" for j in range(2) for i in ids)
                + "a,fishwio,555\nb,ozfish,\n")
        p = {k: os.path.join(self.root, REAL["inputs"]["repo_files"][k][
            "path"]) for k in N.REPO_FILES}
        write_csv(p["fixed_species"], ["species_id", "species_name"],
                  [[i, SPECIES[i][0]] for i in kw.get("fixed", FIXED)])
        rank = kw.get("rank", {})
        write_csv(p["tree_categories"],
                  ["category_id", "name", "rank", "node_id", "node_rank"],
                  [[i, n, rank.get(i, "Species"), f"species:{n}", "species"]
                   for i, (n, _) in SPECIES.items()])
        nodes = [["root:Biota", "root", "Biota", "", 0],
                 ["kingdom:Animalia", "kingdom", "Animalia", "root:Biota", 0],
                 ["phylum:Chordata", "phylum", "Chordata",
                  "kingdom:Animalia", 0],
                 ["class:Teleostei", "class", "Teleostei",
                  "phylum:Chordata", 0],
                 ["order:[order of Thetidae]", "order", "[order of Thetidae]",
                  "class:Teleostei", 1],
                 ["family:Thetidae", "family", "Thetidae",
                  "order:[order of Thetidae]", 0],
                 ["genus:Vetus", "genus", "Vetus", "family:Thetidae", 0],
                 *[[f"species:{n}", "species", n, "genus:Vetus", 0]
                   for n, _ in SPECIES.values()]]
        write_csv(p["tree_nodes"],
                  ["node_id", "rank", "name", "parent_id", "filled"], nodes)
        os.makedirs(os.path.dirname(p["worms_names"]), exist_ok=True)
        with open(p["worms_names"], "w", encoding="utf-8") as fh:
            json.dump(kw.get("worms", worms_doc()), fh)
        self.paths = p
        self.spec = s = copy.deepcopy(REAL)
        s["inputs"]["gbif_backbone_sha256"] = N.sha256_file(self.zip)
        s["inputs"]["records_crops_sha256"] = N.sha256_file(rec)
        for k in N.REPO_FILES:
            s["inputs"]["repo_files"][k]["sha256_normalised"] = \
                N.sha256_normalised(p[k])
        s["expected"] = copy.deepcopy(kw.get("expected", EXPECTED))
        with open(os.path.join(self.root, "experiments", "v3_text",
                               "spec.yaml"), "w", encoding="utf-8") as fh:
            fh.write("a stand-in\n")
        self.run = {"spec": "experiments/v3_text/spec.yaml",
                    "gbif_backbone": self.zip, "records_crops": rec}

    def make(self, log=quiet):
        return N.v3_names(self.run, self.spec, {"commit": "c"}, self.root,
                          log=log)

    def left(self):
        d = os.path.join(self.root, "experiments", "v3_text")
        return sorted(x for x in os.listdir(d) if x.startswith("published"))


class Tmp:
    def __enter__(self):
        self.d = tempfile.mkdtemp()
        return self.d

    def __exit__(self, *_):
        """Windows cannot delete a file that is still open; where the system
        lists this process's open files (Linux), the same rule is applied."""
        fds = "/proc/self/fd"
        held = [p for p in (os.path.realpath(os.path.join(fds, f))
                            for f in (os.listdir(fds) if os.path.isdir(fds)
                                      else []))
                if p.startswith(os.path.realpath(self.d) + os.sep)]
        shutil.rmtree(self.d)
        if held:
            raise PermissionError(f"left open: {held}")


def gbif(taxa=TAXA, vern=NAMES):
    with Tmp() as tmp:
        p = os.path.join(tmp, "b.zip")
        archive(p, taxa, vern)
        return N.Backbone.read(p)


# ------------------------------------------------------------------ 1 spec
def test_spec():
    check("the committed spec is accepted", not raises(
        lambda: N.validate_spec(REAL)) and N.validate_spec(REAL) is None)
    exp = os.path.join(ROOT, "experiments")
    search = load_yaml_strict(os.path.join(exp, "v3_search", "spec.yaml"))
    tree = load_yaml_strict(os.path.join(exp, "v3_tree", "spec.yaml"))
    ext = load_yaml_strict(os.path.join(exp, "v3_extract", "spec.yaml"))
    ri, rf = REAL["inputs"], REAL["inputs"]["repo_files"]
    check("its records pin is the search's and the tree's; its fixed species "
          "the tree's", ri["records_crops_sha256"]
          == search["inputs"]["records_crops_sha256"]
          == tree["inputs"]["records_crops_sha256"] and rf["fixed_species"]
          == tree["inputs"]["repo_files"]["fixed_species"])
    check("every repo file it pins is the one in the repo", all(
        N.sha256_normalised(os.path.join(ROOT, f["path"]))
        == f["sha256_normalised"] for f in rf.values()))
    check("its backbones are the search's text backbones, in the extraction's"
          " spec", set(REAL["backbones"])
          == set(search["rules"]["text_backbones"])
          and set(REAL["backbones"]) <= set(ext["backbones"]))
    t = REAL["templates"]

    def sha(x):
        return hashlib.sha256("\n".join(x).encode()).hexdigest().upper()
    from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES as O
    eighty = [f("{}") for f in O]
    ours = [t["bioclip_81"]["first"], *eighty]
    check("openai_80 is open_clip's list; bioclip_81 puts 'a photo of {}.' "
          "before it", (len(eighty), sha(eighty)) == (t["openai_80"]["n"],
                                                      t["openai_80"]["sha256"])
          and (len(ours), sha(ours)) == (t["bioclip_81"]["n"],
                                         t["bioclip_81"]["sha256"])
          and t["bioclip_81"]["first"] == "a photo of {}."
          and t["bioclip_81"]["then"] == "openai_80")

    def broken(fn):
        s = copy.deepcopy(REAL)
        fn(s)
        return raises(lambda: N.validate_spec(s))
    rules = [(p, k) for p in ("names", "strings") for k in REAL[p]]
    check("every rule changed, missing or added is refused", all(
        broken(lambda s: s[p].update({k: "other"}))
        and broken(lambda s: s[p].pop(k)) for p, k in rules)
        and broken(lambda s: s["names"].update(new=1))
        and all(broken(lambda s: s["names"][g].update({k: "x"}))
                for g in ("gbif", "english") for k in REAL["names"][g]),
        f"{len(rules)} rules")
    check("so are other sections, checks, outputs, inputs, pins and expected "
          "keys", all(broken(f) for f in (
              lambda s: s.pop("expected"), lambda s: s.update(extra=1),
              lambda s: s.update(version="v4"),
              lambda s: s.update(spec_format=2),
              lambda s: s["checks"].pop("N3"),
              lambda s: s["outputs"]["names"]["columns"].pop(),
              lambda s: s["outputs"].update(manifest="m.json"),
              lambda s: s["inputs"].pop("records_crops_sha256"),
              lambda s: s["inputs"].update(gbif_backbone_sha256="abc"),
              lambda s: s["inputs"]["repo_files"].pop("tree_nodes"),
              lambda s: s["inputs"]["repo_files"]["worms_names"].update(
                  sha256_normalised=None),
              lambda s: s["expected"].pop("blank_ranks"),
              lambda s: s["expected"]["matched_by"].pop("worms_only"),
              lambda s: s["expected"]["fixed_matched_by"].update(x=1))))


# --------------------------------------------------------------- 2 archive
def test_archive():
    g = gbif()
    check("animal species only: not the plant, not the genus",
          set(g.rows) == {t["taxonID"] for t in TAXA} - {
              "23", "24", "40", "41"})
    r = g.rows["20"]
    check("a row's columns, found by their names", (
        r.name, r.epithet, r.status, r.accepted, r.kingdom, r.phylum,
        r.class_, r.order, r.family, r.genus) == (
        "Parapercis eta", "eta", "accepted", "", "Animalia", "Chordata",
        "Elasmobranchii", "Perciformes", "Labridae", "Parapercis"))
    check("English names only, lowered, single-spaced, blanks dropped",
          [n for _, n in g.english_of["10"]]
          == ["blue wrasse", "red wrasse", "red wrasse"]
          and "20" not in g.english_of and "23" not in g.english_of)
    check("lines that cannot be read are passed over and counted",
          g.skipped == {"Taxon.tsv": 1, "VernacularName.tsv": 1},
          str(g.skipped))
    check("trails: none needed, one hop, two hops; none from a doubtful "
          "name, a loop or a trail that leaves the species",
          [g.accepted(t) for t in ("10", "12", "25", "14", "28", "36", "0")]
          == ["10", "13", "27", None, None, None, None])
    check("a taxonID twice is refused", raises(
        lambda: gbif(TAXA + [TAXA[0]]), "twice"))

    def stops(bad):
        """Reading stops on a file without its columns, and closes it (Tmp
        raises PermissionError if not)."""
        try:
            with Tmp() as tmp:
                p = os.path.join(tmp, "b.zip")
                with zipfile.ZipFile(p, "w") as z:
                    for f, head in (("Taxon.tsv", TAXON),
                                    ("VernacularName.tsv", VERNACULAR)):
                        z.writestr(f, ("taxonID" if f == bad
                                       else "\t".join(head)) + "\nx\n" * 9)
                N.Backbone.read(p)
        except ValueError:
            return True
        return False
    check("a file without its columns stops the reading and is closed",
          stops("Taxon.tsv") and stops("VernacularName.tsv")
          and not stops(None))
    with Tmp() as tmp:
        p = os.path.join(tmp, "b.zip")
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("a/Taxon.tsv", "taxonID\n")
            z.writestr("b/taxon.tsv", "taxonID\n")
        check("two files of one name, or none, are refused",
              raises(lambda: N.Backbone.read(p), "2 files")
              and raises(lambda: N._member(zipfile.ZipFile(p), "x.tsv"),
                         "0 files"))


# -------------------------------------------------------------- 3 matching
def test_matching():
    g = gbif()
    for i, (name, other) in SPECIES.items():
        h = HAND[i]
        m = N.match(name, other or [], g)
        check(f"{name}: {h[0]}" + (f" via {h[1]}" if h[1] else ""),
              (m.how, m.via, m.taxon_id) == h[:3], str(m))
    check("an accepted bearer of the name comes before a synonym of it",
          g.species_of("Echeneis mu") == {"30"}
          and N.match("Echeneis mu", [], g).taxon_id == "30")
    check("English names: the most listed; ties to the first in the file; "
          "over the duplicate rows of the species; none from a row of the "
          "same name that belongs to another, nor from a row of another name",
          [g.english(t) for t in ("10", "11", "16", "30", "32", "20")]
          == [("red wrasse", 2, 3), ("zeta fish", 1, 2), ("unicorn", 1, 1),
              ("sharksucker", 1, 1), ("", 0, 0), ("", 0, 0)])
    late = gbif(vern=[("17", "late", "en")] + [
        v for v in NAMES if v[0] != "17"] + [("16", "early", "en")])
    check("ties across duplicate rows go by the file's order, not the rows'",
          late.english("16") == ("late", 1, 2))
    check("homonyms: the species with most English names; then the lowest "
          "taxonID, as a number", N.match("Aprion iota", [], g).taxon_id
          == "22" and N.match("Par omicron", [], g).taxon_id == "9")
    check("step 2 is not used when step 1 is enough",
          N.match("Labrus alpha", ["Bis lambda"], g).taxon_id == "10"
          and not N.needs_other_names("Labrus alpha", g)
          and N.needs_other_names("Pycno zeta", g)
          and N.needs_other_names("Turrum delta", g))
    check("step 2 prefers the species' own spelling as the name used",
          N.match("Novus", ["Crenilabrus gamma", "Symphodus gamma"], g)
          == ("worms_other_name", "Symphodus gamma", "13"))
    check("and if its spelling is not among them, the first by alphabet", [
        N.match("Novus", o, g).via for o in (
            ["Crenilabrus gamma", "Symphodus gamma", "Zalabrus gamma"],
            ["Zalabrus gamma", "Crenilabrus gamma"])]
        == ["Symphodus gamma", "Crenilabrus gamma"])
    check("step 2 takes the species most names lead to, whatever their "
          "English names: 2 names to 1, then 1 to 2", [
              N.match("Novus", o, g).taxon_id for o in (
                  ["Homo pi", "Rara pia", "Rarus pius"],
                  ["Homo pi", "Labrus alpha", "Rarus pius"])] == ["42", "10"])
    check("a name given twice votes once", N.match("Novus", [
        "Rarus pius", "Rarus pius", "Homo pi"], g).taxon_id == "10")
    check("equal votes: most English names, then the lowest number",
          N.match("Novus", ["Rarus pius", "Homo pi"], g).taxon_id == "10"
          and N.match("Novus", ["Mutus sigmus", "Obscurus rho"], g).taxon_id
          == "45")
    check("the species' own name votes: without it, another fish's English "
          "name would be taken", N.match("Obscurus rho", ["Alius rho",
          "Obscura rha"], g) == ("gbif_no_english", "", "45") and N.match(
              "Novus", ["Alius rho", "Cis lambda"], g).taxon_id == "11")
    check("a species without an English name is still found by another name",
          N.match("Novus theta", ["Cis lambda"], g)
          == ("worms_other_name", "Cis lambda", "35"))
    check("the order of the other names plays no part",
          N.match("Multi lambda", SPECIES[109][1][::-1], g).taxon_id == "34")


# ----------------------------------------------------------------- 4 table
def rows_of(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"),
                                           newline="")))


def test_table():
    with Tmp() as tmp:
        w = World(tmp)
        inp = N.read_inputs(w.run, w.spec, w.root)
        data = N.table(inp, N.Backbone.read(w.zip))
        rows = rows_of(data)
        check("one row per OzFish species, in AphiaID order, LF endings",
              [int(r["species_id"]) for r in rows] == sorted(SPECIES)
              and b"\r" not in data and list(rows[0]) == N.COLUMNS)
        for r in rows:
            h = HAND[int(r["species_id"])]
            name = h[3] or r["worms_name"]
            tail = f" with common name {h[5]}" if h[5] else ""
            got = (r["matched_by"], r["via_name"], r["gbif_taxon_id"],
                   r["gbif_name"], r["family"], r["common_name"],
                   int(r["times_listed"]), int(r["english_listings"]))
            check(f"row {r['species_id']} {r['worms_name']}", got == h[:8]
                  and r["worms_name"] == SPECIES[int(r["species_id"])][0]
                  and (r["scientific"], r["common"], r["taxonomic_common"])
                  == (name, h[5] or name, h[8] + tail),
                  r["taxonomic_common"])
        r = rows[7]
        check("a species GBIF lacks: WoRMS's lineage, the filled order "
              "blank, the genus from its name", (r["class"], r["order"],
                                                 r["genus"], r["epithet"])
              == ("Teleostei", "", "Novus", "theta"))
        check("a subgenus in a WoRMS name is not its epithet", N.table_row(
            1, "Novus (Sub) theta", {}, [], gbif())["taxonomic_common"]
            == "Novus theta")
        back = World(os.path.join(tmp, "b") if not os.mkdir(
            os.path.join(tmp, "b")) else "", ids=list(SPECIES)[::-1],
            taxa=TAXA[::-1])
        check("the order of the inputs plays no part", N.table(
            N.read_inputs(back.run, back.spec, back.root),
            N.Backbone.read(back.zip)) == data)
        inp.species = dict(reversed(inp.species.items()))
        check("nor the order the species are held in", list(inp.species)
              != sorted(SPECIES) and N.table(inp, N.Backbone.read(w.zip))
              == data)
        code = ("import sys, json; sys.path.insert(0, sys.argv[1])\n"
                "from evaluate import names as N\n"
                "a = json.load(sys.stdin)\n"
                "i = N.read_inputs(a['run'], a['spec'], a['root'])\n"
                "sys.stdout.buffer.write(N.table(i, N.Backbone.read("
                "a['run']['gbif_backbone'])))\n")
        outs = [subprocess.run(
            [sys.executable, "-c", code, ROOT], capture_output=True,
            input=json.dumps({"run": w.run, "spec": w.spec,
                              "root": w.root}, default=str).encode(),
            env={**os.environ, "PYTHONHASHSEED": s}).stdout
            for s in ("1", "2", "3")]
        check("the same bytes under three hash seeds",
              outs == [data] * 3)


# ----------------------------------------------------------------- 5 build
def test_build():
    with Tmp() as tmp:
        w = World(tmp)
        said = []
        out = w.make(lambda *a: said.append(" ".join(map(str, a))))
        man = json.load(open(os.path.join(out, N.MANIFEST),
                             encoding="utf-8"))
        data = open(os.path.join(out, N.TABLE), "rb").read()
        check("made: the table and its manifest, nothing else",
              sorted(os.listdir(out)) == ["names.csv", "names_manifest.json"]
              and w.left() == ["published"])
        check("the manifest: every check passed, the counts by hand, the "
              "table's hash, the commit, lines passed over, no machine path",
              list(man["checks"]) == N.CHECKS and all(man["checks"].values())
              and man["counts"] == EXPECTED
              and man["files_sha256"] == {"names.csv": hashlib.sha256(
                  data).hexdigest().upper()}
              and man["provenance"] == {"commit": "c"}
              and man["archive_lines_skipped"] == {
                  "Taxon.tsv": 1, "VernacularName.tsv": 1}
              and tmp not in json.dumps(man))
        check("every check is said to pass", sum(
            s.startswith("  ok    N") for s in said) == 6)
        check("a made table is never written over", raises(w.make, "exists"))

    def refused(text, change):
        with Tmp() as tmp:
            w = World(tmp)
            change(w)
            return raises(w.make, text) and w.left() == []

    def append(path):
        with open(path, "ab") as fh:
            fh.write(b"x")
    check("each input differing from its pin is refused, nothing left", all(
        [refused("N1", lambda w: append(w.zip)),
         refused("N1", lambda w: append(w.run["records_crops"])),
         *[refused("N1", lambda w, k=k: append(w.paths[k]))
           for k in N.REPO_FILES]]))
    check("a CRLF checkout of the repo files is the same input", not refused(
        "N1", lambda w: [open(p, "wb").write(b) for p, b in [
            (p, open(p, "rb").read().replace(b"\n", b"\r\n"))
            for p in w.paths.values()]]))
    check("a spec this code does not implement is refused", refused(
        "not implemented", lambda w: w.spec["names"].update(
            if_several="first")))
    with Tmp() as tmp:
        w = World(tmp, rank={105: "Genus"})
        check("an OzFish category that is not a species is refused",
              raises(w.make, "not a species") and w.left() == [])
    with Tmp() as tmp:
        w = World(tmp, ids=[*SPECIES, 999])
        check("so is one the tree lacks", raises(
            w.make, "not a species in the tree: [999]") and w.left() == [])
    with Tmp() as tmp:
        d = worms_doc()
        d["species"].append(d["species"][0])
        w = World(tmp, worms=d)
        check("so is WoRMS's file with a species twice", raises(
            w.make, "twice") and w.left() == [])


# ---------------------------------------------------------------- 6 checks
def test_two_readings():
    """N3's reading against Backbone's, on every name of the archive alone
    and every pair of names, as a species' WoRMS name and other names."""
    every = sorted({t["canonicalName"] for t in TAXA})
    asks = [(n, []) for n in every] + [
        ("Novus", [a, b]) for i, a in enumerate(every) for b in every[i:]]
    with Tmp() as tmp:
        p = os.path.join(tmp, "b.zip")
        archive(p)
        g = N.Backbone.read(p)
        other = {i: o for i, (_, o) in enumerate(asks)}
        rows = [{k: str(v) for k, v in N.table_row(
            i, n, {}, other[i], g).items()} for i, (n, _) in enumerate(asks)]
        bad = N._read_again(p, rows, other)
        check(f"N3 agrees with the matching on all {len(asks)} cases",
              bad == [], str(bad[:3]))
        two = [r for r in rows if r["gbif_taxon_id"] == "27"]
        check("trails of two synonyms among them, and names that lead "
              "nowhere", any(r["worms_name"] == "Old kappa" for r in two)
              and any(r["matched_by"] == "worms_only" for r in rows))
        gone = [{**r, "gbif_taxon_id": "", "gbif_name": "", "via_name": "",
                 "matched_by": "worms_only"} for r in rows]
        said = {b.split(":")[0] for b in N._read_again(p, gone, other)}
        check("N3 reports every one that GBIF has, called absent", said
              == {r["species_id"] for r in rows if r["gbif_taxon_id"]},
              f"{len(said)}")
        row = {**two[0], "worms_name": "Old kappa", "via_name": "",
               "matched_by": "gbif_synonym", "gbif_taxon_id": "26",
               "gbif_name": "Mid kappa", "genus": "Mid"}
        check("N3 refuses a row of GBIF that is itself a synonym", any(
            "is not the row written" in b
            for b in N._read_again(p, [row], {})))


def test_checks():
    def failing(change=None, edit=None, **kw):
        """Which checks fail: on inputs made with kw, then `change`d, then a
        table `edit`ed row by row after it was written."""
        with Tmp() as tmp:
            w = World(tmp, **kw)
            inp = N.read_inputs(w.run, w.spec, w.root)
            g = N.Backbone.read(w.zip)
            if change:
                change(w, inp)
            rows = rows_of(N.table(inp, g))
            rows = edit(rows) or rows if edit else rows
            p = os.path.join(tmp, "names.csv")
            write_csv(p, N.COLUMNS, [[r[c] for c in N.COLUMNS]
                                     for r in rows])
            ok, problems, _ = N.run_checks(p, inp, w.spec, w.run, g)
            assert set(problems) == {k for k in ok if not ok[k]}
            return {k for k in ok if not ok[k]}

    def put(i, **v):
        def edit(rows):
            for r in rows:
                if r["species_id"] == str(i):
                    r.update(v)
        return edit
    check("control: nothing fails on the table as made", failing() == set())

    def worms(fn):
        d = worms_doc()
        fn({s["aphia_id"]: s for s in d["species"]}, d["species"])
        return d
    check("N1: a hash that is not its pin", failing(
        lambda w, i: i.hashes.update(gbif_backbone_sha256="0")) == {"N1"})
    check("N1: WoRMS's file lacks a species that needs it", "N1" in failing(
        worms=worms(lambda d, s: s.remove(d[107]))))
    check("N1: WoRMS's file holds one that does not", failing(
        worms=worms(lambda d, s: s.append(
            {"aphia_id": 101, "record": {"AphiaID": 101, "scientificname":
             "Labrus alpha", "status": "accepted"}, "synonyms": []})))
        == {"N1"})
    check("N1: a species renamed, no longer accepted or another's record",
          all(failing(worms=worms(lambda d, s: d[107]["record"].update(v)))
              == {"N1"} for v in ({"scientificname": "Other eta"},
                                  {"status": "unaccepted"},
                                  {"AphiaID": 5})))
    check("N2: a row missing, twice, out of order or misnamed",
          all("N2" in failing(edit=e) for e in (
              lambda r: r[1:], lambda r: r + [r[0]], lambda r: r[::-1],
              put(107, worms_name="Parapercis theta"))))
    swap = {"gbif_taxon_id": "11", "gbif_name": "Labrus beta"}
    check("N3: another species' id, an id GBIF lacks, a rank, an epithet, a "
          "common name or a count changed", all("N3" in failing(edit=put(
              101, **v)) for v in (
                  swap, {"gbif_taxon_id": "777"}, {"order": "Other"},
                  {"class": "Teleostei"}, {"epithet": "other"},
                  {"common_name": "blue wrasse"}, {"times_listed": "3"},
                  {"english_listings": "2"})))
    check("N3: a way of matching the archive does not bear out", all(
        "N3" in failing(edit=put(i, **v)) for i, v in (
            (103, {"matched_by": "gbif_name"}),
            (104, {"via_name": "Chromis zeta"}),
            (104, {"via_name": ""}), (106, {"via_name": "Pycno zeta"}))))
    check("N3: a rank GBIF has left blank; a name GBIF's row does not bear",
          all("N3" in failing(edit=put(i, **v)) for i, v in (
              (101, {"order": ""}), (107, {"gbif_name": "Parapercis x"}))))
    check("N3: a GBIF row that is itself a synonym", "N3" in failing(
        edit=put(103, matched_by="worms_other_name", via_name="Old kappa",
                 gbif_taxon_id="26", gbif_name="Mid kappa", genus="Mid",
                 epithet="kappa", common_name="", times_listed="0",
                 english_listings="0")))
    check("N3: called absent from GBIF when its name, or another of its "
          "names, is there", all("N3" in failing(edit=put(
              i, gbif_taxon_id="", gbif_name="", via_name="", common_name="",
              matched_by="worms_only")) for i in (107, 104, 103)))
    check("N3: a species fewer of its names lead to, all else in order",
          "N3" in failing(edit=put(
              112, via_name="Homo pi", gbif_taxon_id="10", gbif_name=
              "Labrus alpha", genus="Labrus", epithet="alpha", common_name=
              "red wrasse", times_listed="2", english_listings="3")))
    check("N4: a string changed, a blank filled, a double space, a "
          "placeholder, another genus", all("N4" in failing(edit=put(i, **v))
                                            for i, v in (
        (101, {"scientific": "Labrus beta"}), (101, {"common": "x"}),
        (102, {"taxonomic_common": "x"}), (107, {"common": ""}),
        (101, {"class": "Teleostei"}), (101, {"genus": "Other"}),
        (101, {"genus": "Other", "taxonomic_common": A + "Labridae Other "
               "alpha with common name red wrasse"}),
        (108, {"order": "Eupercaria incertae sedis", "taxonomic_common":
               "Animalia Chordata Teleostei Eupercaria incertae sedis "
               "Thetidae Novus theta"}),
        (108, {"worms_name": "Novus  theta", "scientific": "Novus  theta",
               "common": "Novus  theta"}))))
    with Tmp() as tmp:
        w = World(tmp)
        p = os.path.join(tmp, "names.csv")
        write_csv(p, N.COLUMNS + ["extra"], [])
        check("a table with other columns is refused", raises(
            lambda: N.run_checks(p, N.read_inputs(w.run, w.spec, w.root),
                                 w.spec, w.run, N.Backbone.read(w.zip)),
            "columns"))
    two = {**SPECIES, 102: ("Labrus alpha", None)}
    real = dict(SPECIES)
    try:
        SPECIES.update(two)
        check("N5: two species on one GBIF species", "N5" in failing())
    finally:
        SPECIES.update(real)
    same = [v if v[0] != "15" else ("15", "red wrasse", "en") for v in NAMES]
    none = [v for v in NAMES if v[0] not in ("10",)]
    check("N5: two fixed species with one common name; a fixed species "
          "without one; the same name outside the 69 is no failure",
          "N5" in failing(vern=same)
          and "N5" in failing(vern=none, worms=worms_doc(
              {**SPECIES, 101: ("Labrus alpha", [])}))
          and failing(vern=[v if v[0] != "13" else ("13", "zeta fish", "en")
                            for v in NAMES]) == {"N6"})
    check("N5: a fixed species missing from the table", "N5" in failing(
        edit=lambda r: r[1:]))
    for k in N.EXPECTED_KEYS:
        e = copy.deepcopy(EXPECTED)
        if isinstance(e[k], dict):
            first = list(e[k])[0]
            e[k][first] += 1
        else:
            e[k] = [107] if isinstance(e[k], list) else e[k] + 1
        check(f"N6: {k} not as expected", failing(expected=e) == {"N6"})
    with Tmp() as tmp:
        e = copy.deepcopy(EXPECTED)
        e["species"] = 8
        w = World(tmp, expected=e)
        said = []
        check("a failed check keeps nothing and says why", raises(
            lambda: w.make(lambda *a: said.append(str(a[0]))),
            "checks failed: N6") and w.left() == []
            and any("species: 14, expected 8" in s for s in said))


# ------------------------------------------------------------------ 7 load
def test_load():
    with Tmp() as tmp:
        w = World(tmp)
        check("nothing to load before it is made", raises(
            lambda: N.load(w.root), "no names_manifest.json"))
        out = w.make()
        table = os.path.join(out, N.TABLE)
        man = os.path.join(out, N.MANIFEST)
        data, m = open(table, "rb").read(), json.load(
            open(man, encoding="utf-8"))
        want = [{**r, "species_id": int(r["species_id"])}
                for r in rows_of(data)]
        check("read back, row for row", N.load(w.root) == want
              and len(want) == 14)
        with open(table, "wb") as fh:
            fh.write(data.replace(b"\n", b"\r\n"))
        check("a CRLF checkout is the same table", N.load(w.root) == want)
        with open(table, "wb") as fh:
            fh.write(data.replace(b"zeta fish", b"zeta Fish"))
        check("a changed table is refused", raises(
            lambda: N.load(w.root), "differs"))
        with open(table, "wb") as fh:
            fh.write(data)

        def with_checks(c):
            with open(man, "w", encoding="utf-8") as fh:
                json.dump({**m, "checks": c}, fh)
            return raises(lambda: N.load(w.root), "did not all pass")
        check("so is one whose checks did not all pass, or were not all run",
              with_checks({**m["checks"], "N3": False})
              and with_checks({k: True for k in N.CHECKS[:-1]}))


def main():
    for title, fn in (("1 spec", test_spec), ("2 archive", test_archive),
                      ("3 matching", test_matching), ("4 table", test_table),
                      ("5 build", test_build), ("6 checks", test_checks),
                      ("6b two readings", test_two_readings),
                      ("7 load", test_load)):
        group(title, fn)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
