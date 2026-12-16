"""The names of OzFish's species as the image-text backbones know them, and
the strings written from them (schedule WP25; project doc "WP25 config
decisions", "The text part"; config experiments/v3_text/).

Labels, splits and the tree stay WoRMS; only the text given to the models
uses GBIF's names, because BioCLIP's training text does (Gu et al., 2025,
https://doi.org/10.52202/085713-3436). Rules alone, no row edited by hand,
so that a deployed SeaVision can do the same for a new species:

  - matching (point 3): exact spellings only. GBIF's accepted species of the
    species' WoRMS name, or the one that name is a synonym of; if that gives
    no species with an English name, the same look-up for all its names in
    WoRMS, and the GBIF species most of them lead to (an old name can belong
    to another fish too); or, if GBIF has none of its names, its WoRMS name
    and lineage. Exact look-ups through recorded synonyms, no fuzzy matching:
    Grenie et al. (2022), https://doi.org/10.1111/2041-210X.13802;
  - the common name (point 2): the English name GBIF lists most often, over
    every row with the species' exact name that belongs to it; ties go to
    the name first in the file;
  - the strings (2a, point 5): BioCLIP's wording, a blank rank left out.

  Backbone         GBIF's animal species, read from its archive
  match()          one species -> its GBIF species, and how it was found
  write_strings()  its three strings
  table()          names.csv, as bytes
  v3_names()       inputs pinned -> table -> checks N1-N6 on the file as
                   written -> kept only if all pass
  load()           the table read back, checked against its manifest
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict, namedtuple
from contextlib import closing

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus"]
# What this code implements; the spec's sections must equal these exactly (a
# value the code does not implement is refused, never ignored).
IMPLEMENTED = {
    "names": {
        "species": "ozfish",
        "gbif": {"kingdom": "Animalia", "rank": "species"},
        "match": ["worms_name", "all_names_in_worms", "worms_lineage"],
        "if_several": ["most_names", "most_english_names",
                       "lowest_taxon_id"],
        "english": {"language": "en", "case": "lowered",
                    "choose": "most_listed", "ties": "first_in_file",
                    "count_over": "rows_of_the_same_name"},
    },
    "strings": {
        "ranks": RANKS,
        "blank_rank": "left_out",
        "placeholder_suffix": "incertae sedis",
        "scientific": "{name}",
        "common": "{common}",
        "taxonomic_common": "{ranks} {epithet} with common name {common}",
    },
}
# How a species was matched: by its WoRMS name; by another of its names; by its
# WoRMS name, GBIF having no English name for it; not at all.
HOW = ["gbif_name", "gbif_synonym", "worms_other_name", "gbif_no_english",
       "worms_only"]
COLUMNS = ["species_id", "worms_name", "matched_by", "via_name",
           "gbif_taxon_id", "gbif_name", *RANKS, "epithet", "common_name",
           "times_listed", "english_listings", "scientific", "common",
           "taxonomic_common"]
CHECKS = ["N1", "N2", "N3", "N4", "N5", "N6"]
SECTIONS = ["spec_format", "version", "decided", "inputs", "names",
            "strings", "templates", "backbones", "truncation", "extraction",
            "expected", "checks", "outputs"]
EXPECTED_KEYS = ["species", "matched_by", "fixed_matched_by", "blank_ranks",
                 "without_english_name", "shared_common_names"]
REPO_FILES = ["fixed_species", "tree_categories", "tree_nodes", "worms_names"]
PINS = {"gbif_backbone_sha256": "gbif_backbone",
        "records_crops_sha256": "records_crops"}
TABLE, MANIFEST = "names.csv", "names_manifest.json"
HEX64 = re.compile(r"^[0-9A-F]{64}$")
csv.field_size_limit(1 << 30)               # the archive's remarks can be long


class NamesError(Exception):
    pass


# ------------------------------------------------------------------- spec
def validate_spec(spec):
    """The parts of the spec this code carries out. Raises NamesError."""
    if not isinstance(spec, dict) or list(spec) != SECTIONS:
        raise NamesError(f"spec sections must be {SECTIONS}")
    if spec["spec_format"] != 1 or spec["version"] != "v3":
        raise NamesError("spec_format must be 1 and version v3")
    for part, want in IMPLEMENTED.items():
        if spec[part] != want:
            diff = sorted(k for k in set(spec[part]) | set(want)
                          if spec[part].get(k) != want.get(k))
            raise NamesError(f"{part} rules not implemented as written: "
                             f"{diff}")
    if list(spec["checks"]) != CHECKS:
        raise NamesError(f"checks {list(spec['checks'])} != {CHECKS}")
    if spec["outputs"] != {"names": {"columns": COLUMNS},
                           "manifest": MANIFEST}:
        raise NamesError("outputs differ from what this code writes")
    inp = spec["inputs"]
    if list(inp) != [*PINS, "repo_files"] or list(
            inp["repo_files"]) != REPO_FILES:
        raise NamesError(f"inputs must be {[*PINS, 'repo_files']}, with "
                         f"repo_files {REPO_FILES}")
    shas = [inp[p] for p in PINS] + [f.get("sha256_normalised")
                                     for f in inp["repo_files"].values()]
    if not all(HEX64.match(str(h)) for h in shas):
        raise NamesError("an input's pin is not a sha256")
    exp = spec["expected"]
    if list(exp) != EXPECTED_KEYS or any(
            list(exp[k]) != HOW for k in ("matched_by", "fixed_matched_by")):
        raise NamesError(f"expected must hold {EXPECTED_KEYS}, each "
                         f"matched_by with {HOW}")


# ------------------------------------------------------------------- GBIF
Row = namedtuple("Row", ["taxon_id", "name", "epithet", "status", "accepted",
                         *(r if r != "class" else "class_" for r in RANKS)])


def _member(zf, ending):
    """The one file of the archive ending so, whatever its case or folder."""
    hits = [n for n in zf.namelist()
            if n.lower().rsplit("/", 1)[-1] == ending]
    if len(hits) != 1:
        raise NamesError(f"archive: {len(hits)} files called {ending}")
    return hits[0]


def _lines(zf, name, skipped):
    """(line number, fields) of a tab-separated file of the archive; line 0
    is the header. A line without the header's number of fields cannot be
    read: passed over and counted in `skipped`, which the manifest keeps."""
    with zf.open(name) as fh:
        width = None
        for i, line in enumerate(fh):
            f = line.decode("utf-8").rstrip("\r\n").split("\t")
            width = width or len(f)
            if len(f) == width:
                yield i, f
            else:
                skipped[name.rsplit("/", 1)[-1]] += 1


def tidy(name):
    """An English name as counted and written: lower case, single spaces."""
    return " ".join(name.lower().split())


class Backbone:
    """GBIF's rows for animal species, and their English names."""

    def __init__(self, rows, english, skipped=None):
        self.skipped = dict(skipped or {})  # file -> lines passed over
        self.rows = rows                    # taxonID -> Row
        self.english_of = english           # taxonID -> [(line, name)]
        self.by_name = defaultdict(list)    # exact name -> [taxonID]
        for t, r in rows.items():
            self.by_name[r.name].append(t)

    @classmethod
    def read(cls, path, kingdom="Animalia", rank="species", language="en"):
        rows, english, skipped = {}, defaultdict(list), Counter()
        # closing(): an archive refused half-way is not left open
        with zipfile.ZipFile(path) as zf:
            with closing(_lines(zf, _member(zf, "taxon.tsv"), skipped)) as it:
                head = next(it)[1]
                at = [head.index(c) for c in (
                    "taxonID", "canonicalName", "specificEpithet",
                    "taxonomicStatus", "acceptedNameUsageID", *RANKS)]
                k, r = head.index("kingdom"), head.index("taxonRank")
                for _, f in it:
                    if f[k] == kingdom and f[r] == rank:
                        v = [f[i] for i in at]
                        if v[0] in rows:
                            raise NamesError(f"archive: taxonID {v[0]} twice")
                        rows[v[0]] = Row(*v[:3], *map(sys.intern, v[3:]))
            with closing(_lines(zf, _member(zf, "vernacularname.tsv"),
                                skipped)) as it:
                head = next(it)[1]
                t, n, lang = (head.index(c) for c in (
                    "taxonID", "vernacularName", "language"))
                for i, f in it:
                    if f[lang] == language and f[t] in rows and tidy(f[n]):
                        english[f[t]].append((i, tidy(f[n])))
        return cls(rows, english, skipped)

    def accepted(self, taxon_id):
        """The accepted species a row belongs to, or None (a "doubtful" row
        points to none; neither does one whose trail leaves the species)."""
        seen = set()
        while taxon_id in self.rows and taxon_id not in seen:
            if self.rows[taxon_id].status == "accepted":
                return taxon_id
            seen.add(taxon_id)
            taxon_id = self.rows[taxon_id].accepted
        return None

    def species_of(self, name):
        """The accepted species an exact name leads to: those that bear it
        or, if none does, those it is a synonym of."""
        ids = self.by_name.get(name, [])
        own = {t for t in ids if self.rows[t].status == "accepted"}
        return own or {self.accepted(t) for t in ids} - {None}

    def english(self, taxon_id):
        """-> (common name, times it is listed, all English listings) of an
        accepted species; ("", 0, 0) if it has none."""
        name = self.rows[taxon_id].name
        listed = sorted(x for t in self.by_name[name]
                        if self.accepted(t) == taxon_id
                        for x in self.english_of.get(t, ()))
        if not listed:
            return "", 0, 0
        # Counter keeps the order first seen, and max() takes the first of
        # equals: ties go to the name first in the file.
        count = Counter(n for _, n in listed)
        best = max(count, key=count.get)
        return best, count[best], len(listed)

    def choose(self, votes):
        """Of several species, the one most names lead to (votes: taxonID ->
        names), then most English names listed, then the lowest taxonID."""
        return min(votes, key=lambda t: (-votes[t], -self.english(t)[2],
                                         int(t)))


Match = namedtuple("Match", ["how", "via", "taxon_id"])


def needs_other_names(name, gbif):
    """Does the WoRMS name alone lead to no species with an English name?"""
    return not any(gbif.english(t)[2] for t in gbif.species_of(name))


def match(name, other_names, gbif):
    """One species, by its accepted WoRMS name and its other names there."""
    own = gbif.species_of(name)
    if not needs_other_names(name, gbif):
        t = gbif.choose(dict.fromkeys(own, 1))
        return Match("gbif_name" if gbif.rows[t].name == name
                     else "gbif_synonym", "", t)
    votes, via = Counter(), {}
    for n in sorted({name, *other_names}):
        for t in gbif.species_of(n):
            votes[t] += 1
            if t not in via or n == gbif.rows[t].name:  # the plainest trail
                via[t] = n
    if not votes:
        return Match("worms_only", "", "")
    t = gbif.choose(votes)
    if t in own:
        return Match("gbif_no_english", "", t)
    return Match("worms_other_name", via[t], t)


# ---------------------------------------------------------------- strings
def write_strings(name, ranks, epithet, common):
    """The three forms. `ranks` is rank -> name, "" where blank."""
    tax = " ".join([ranks[r] for r in RANKS if ranks[r]] + [epithet])
    return {"scientific": name, "common": common or name,
            "taxonomic_common":
                f"{tax} with common name {common}" if common else tax}


def table_row(species_id, name, lineage, other_names, gbif):
    """One row of names.csv."""
    m = match(name, other_names, gbif)
    if m.taxon_id:
        r = gbif.rows[m.taxon_id]
        ranks = {k: getattr(r, "class_" if k == "class" else k)
                 for k in RANKS}
        gname, epithet = r.name, r.epithet
        common, times, listed = gbif.english(m.taxon_id)
    else:                                   # GBIF lacks the species
        genus, epithet = name.split()[0], name.split()[-1]
        ranks = {**{k: lineage.get(k, "") for k in RANKS}, "genus": genus}
        gname, common, times, listed = "", "", 0, 0
    return {"species_id": species_id, "worms_name": name,
            "matched_by": m.how, "via_name": m.via,
            "gbif_taxon_id": m.taxon_id, "gbif_name": gname, **ranks,
            "epithet": epithet, "common_name": common,
            "times_listed": times, "english_listings": listed,
            **write_strings(gname or name, ranks, epithet, common)}


def table(inp, gbif):
    """names.csv as bytes, one row per species, in AphiaID order."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator="\n")
    w.writeheader()
    for sid in sorted(inp.species):
        w.writerow(table_row(sid, inp.species[sid], inp.lineage[sid],
                             inp.other_names.get(sid, []), gbif))
    return buf.getvalue().encode("utf-8")


# ----------------------------------------------------------------- inputs
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest().upper()


def sha256_normalised(path):
    """The repository's file rule: line endings normalised, trailing newlines
    removed, so a CRLF checkout hashes the same."""
    with open(path, "rb") as fh:
        b = fh.read()
    return hashlib.sha256(b.replace(b"\r\n", b"\n").rstrip(b"\n")
                          ).hexdigest().upper()


def _rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class Inputs:
    """Everything the table is made from except the archive itself."""

    def __init__(self, species, lineage, other_names, worms, fixed, hashes):
        self.species = species          # AphiaID -> accepted WoRMS name
        self.lineage = lineage          # AphiaID -> rank -> name (no blanks)
        self.other_names = other_names  # AphiaID -> its other names in WoRMS
        self.worms = worms              # AphiaID -> its record in WoRMS
        self.fixed = fixed              # set of AphiaIDs
        self.hashes = hashes            # what was hashed, as read


def read_inputs(run, spec, root):
    """Pins first (N1), then the files. Raises NamesError."""
    inp, hashes = spec["inputs"], {}
    for pin, key in PINS.items():
        hashes[pin] = sha256_file(run[key])
        if hashes[pin] != inp[pin]:
            raise NamesError(f"N1: {run[key]} sha256 {hashes[pin]} != "
                             f"pinned {inp[pin]}")
    path = {}
    for k in REPO_FILES:
        f = inp["repo_files"][k]
        path[k] = os.path.join(root, f["path"])
        hashes[f"repo_files.{k}"] = h = sha256_normalised(path[k])
        if h != f["sha256_normalised"]:
            raise NamesError(f"N1: {f['path']} sha256 {h} != pinned "
                             f"{f['sha256_normalised']}")
    with gzip.open(run["records_crops"], "rt", encoding="utf-8",
                   newline="") as fh:
        ids = {int(r["species_id"]) for r in csv.DictReader(fh)
               if r["source"] == "ozfish" and r["species_id"]}
    cats = {int(r["category_id"]): r for r in _rows(path["tree_categories"])}
    nodes = {r["node_id"]: r for r in _rows(path["tree_nodes"])}
    wrong = sorted(i for i in ids
                   if i not in cats or cats[i]["rank"] != "Species")
    if wrong:
        raise NamesError(f"not a species in the tree: {wrong[:20]}")
    lineage = {}
    for i in ids:
        lineage[i], n = {}, nodes.get(cats[i]["node_id"])
        while n:                            # a filled node is a blank rank
            if n["filled"] == "0" and n["rank"] in RANKS:
                lineage[i][n["rank"]] = n["name"]
            n = nodes.get(n["parent_id"])
    with open(path["worms_names"], encoding="utf-8") as fh:
        doc = json.load(fh)
    worms = {s["aphia_id"]: s["record"] for s in doc["species"]}
    if len(worms) != len(doc["species"]):
        raise NamesError("N1: a species twice in WoRMS's file")
    other = {s["aphia_id"]: [x["scientificname"] for x in s["synonyms"]]
             for s in doc["species"]}
    fixed = {int(r["species_id"]) for r in _rows(path["fixed_species"])}
    return Inputs({i: cats[i]["name"] for i in ids}, lineage, other, worms,
                  fixed, hashes)


# ----------------------------------------------------------------- checks
def _read_again(path, rows, other_names, language="en"):
    """N3's own reading of the archive: nothing from Backbone. For the GBIF
    species in `rows`: its line; whether the name it was found by leads to
    it, and no other species is led to by more of its names; its English
    names recounted. -> list of problems."""
    want = {r["gbif_taxon_id"]: r for r in rows if r["gbif_taxon_id"]}
    asked = {n for names in other_names.values() for n in names} | {
        r[k] for r in rows for k in ("worms_name", "via_name", "gbif_name")}
    line, bearers, points = {}, defaultdict(set), {}

    def lines(zf, ending):
        with zf.open(_member(zf, ending)) as fh:
            for d in csv.DictReader(io.TextIOWrapper(fh, "utf-8", newline=""),
                                    delimiter="\t", quoting=csv.QUOTE_NONE):
                if None not in d and None not in d.values():    # readable
                    yield d

    def end(t):
        """Where a row's trail of synonyms ends: an accepted row points to
        itself; None if it ends nowhere (20 steps: a loop)."""
        for _ in range(20):
            if points.get(t) == t:
                return t
            t = points.get(t)
        return None

    def led_to(name):
        """The species that bear the name, else those it is a synonym of."""
        own = {t for t in bearers[name] if points[t] == t}
        return own or {end(t) for t in bearers[name]} - {None}
    with zipfile.ZipFile(path) as zf:
        for d in lines(zf, "taxon.tsv"):
            if d["kingdom"] != "Animalia" or d["taxonRank"] != "species":
                continue
            t = d["taxonID"]
            points[t] = (t if d["taxonomicStatus"] == "accepted"
                         else d["acceptedNameUsageID"])
            if d["canonicalName"] in asked:
                bearers[d["canonicalName"]].add(t)
            if t in want:
                line[t] = d
        owner = {t: g for g, r in want.items()
                 for t in bearers[r["gbif_name"]] if end(t) == g}
        tally = defaultdict(list)
        for d in lines(zf, "vernacularname.tsv"):
            if d["language"] == language and d["taxonID"] in owner:
                tally[owner[d["taxonID"]]].append(
                    " ".join(d["vernacularName"].lower().split()))
    bad = []
    for r in rows:
        g, sid = r["gbif_taxon_id"], r["species_id"]
        found_by = r["via_name"] or r["worms_name"]
        votes = Counter(t for n in {r["worms_name"], *other_names.get(
            int(sid), [])} for t in led_to(n))
        if not g:
            if votes:
                bad.append(f"{sid}: GBIF has {r['worms_name']}")
            continue
        d = line.get(g)
        if d is None or points[g] != g or d["canonicalName"] != r[
                "gbif_name"] or d["specificEpithet"] != r["epithet"] or any(
                d[k] != r[k] for k in RANKS):
            bad.append(f"{sid}: GBIF {g} is not the row written")
            continue
        if g not in led_to(found_by) or (
                r["matched_by"] == "gbif_name" and g not in bearers[found_by]):
            bad.append(f"{sid}: {found_by} does not lead to GBIF {g}")
        elif votes[g] < max(votes.values(), default=0):
            bad.append(f"{sid}: more of its names lead to another species "
                       f"than to GBIF {g}")
        names = [n for n in tally[g] if n]
        top = max((names.count(n) for n in set(names)), default=0)
        first = next((n for n in names if names.count(n) == top), "")
        if (r["common_name"], r["times_listed"], r["english_listings"]) != (
                first, str(top), str(len(names))):
            bad.append(f"{sid}: common name {r['common_name']!r}, recounted "
                       f"{first!r} ({top} of {len(names)})")
    return bad


def run_checks(path, inp, spec, run, gbif):
    """N1-N6 on names.csv as written. -> (checks, problems, counts)."""
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        if rd.fieldnames != COLUMNS:
            raise NamesError(f"{TABLE}: columns {rd.fieldnames}")
    exp, bad = spec["expected"], {k: [] for k in CHECKS}

    pins = {**{p: spec["inputs"][p] for p in PINS}, **{
        f"repo_files.{k}": f["sha256_normalised"]
        for k, f in spec["inputs"]["repo_files"].items()}}
    if inp.hashes != pins:
        bad["N1"].append("an input differs from its pin")
    need = {i for i, n in inp.species.items() if needs_other_names(n, gbif)}
    if set(inp.other_names) != need:
        bad["N1"].append("WoRMS's file must cover exactly "
                         f"{sorted(need)}: {sorted(need ^ set(inp.other_names))}"
                         " differ")
    bad["N1"] += [f"{i}: WoRMS now has {r.get('scientificname')!r}, "
                  f"{r.get('status')!r}" for i, r in sorted(inp.worms.items())
                  if (r.get("AphiaID"), r.get("scientificname"),
                      r.get("status")) != (i, inp.species.get(i), "accepted")]

    ids = [int(r["species_id"]) for r in rows]
    if ids != sorted(inp.species):
        bad["N2"].append("species_id is not every OzFish species, once each, "
                         "in order")
    bad["N2"] += [f"{r['species_id']}: named {r['worms_name']}" for r in rows
                  if inp.species.get(int(r["species_id"])) != r["worms_name"]]

    bad["N3"] = _read_again(run["gbif_backbone"], rows, inp.other_names)

    suffix = spec["strings"]["placeholder_suffix"]
    for r in rows:
        name = r["gbif_name"] or r["worms_name"]
        parts = [r[k] for k in RANKS] + [r["epithet"]]
        tax = re.sub(" +", " ", " ".join(parts)).strip()
        if r["common_name"]:
            tax += " with common name " + r["common_name"]
        text = [r["scientific"], r["common"], r["taxonomic_common"]]
        if text != [name, r["common_name"] or name, tax] or not name.startswith(
                r["genus"] + " ") or any(
                not x or x != " ".join(x.split()) or suffix in x.lower()
                for x in text):
            bad["N4"].append(f"{r['species_id']}: {text}")

    def shared(rows_, key):
        c = Counter(r[key] for r in rows_)
        return sorted(v for v, n in c.items() if v and n > 1)
    fixed = [r for r in rows if int(r["species_id"]) in inp.fixed]
    for k in ("scientific", "taxonomic_common", "gbif_taxon_id"):
        bad["N5"] += [f"{k} shared: {v}" for v in shared(rows, k)]
    bad["N5"] += [f"shared within the fixed species: {v}"
                  for v in shared(fixed, "common_name")]
    bad["N5"] += [f"fixed species {r['species_id']}: no English name"
                  for r in fixed if not r["common_name"]]
    if len(fixed) != len(inp.fixed):
        bad["N5"].append(f"{len(fixed)} of {len(inp.fixed)} fixed species")

    def how(rows_):
        return {h: sum(r["matched_by"] == h for r in rows_) for h in HOW}
    counts = {
        "species": len(rows), "matched_by": how(rows),
        "fixed_matched_by": how(fixed),
        "blank_ranks": {k: n for k in RANKS
                        if (n := sum(not r[k] for r in rows))},
        "without_english_name": [int(r["species_id"]) for r in rows
                                 if not r["common_name"]],
        "shared_common_names": len(shared(rows, "common_name"))}
    bad["N6"] = [f"{k}: {counts[k]}, expected {exp[k]}"
                 for k in EXPECTED_KEYS if counts[k] != exp[k]]
    return ({k: not v for k, v in bad.items()},
            {k: v for k, v in bad.items() if v}, counts)


# ------------------------------------------------------------------ build
def published_dir(root):
    return os.path.join(root, "experiments", "v3_text", "published")


def v3_names(run, spec, provenance, root, log=print):
    """Make the names table. -> the published folder.

    Written to <published>.part, checked as written, renamed only if every
    check passes; otherwise nothing is kept. Raises NamesError."""
    t0 = time.time()
    validate_spec(spec)
    out = published_dir(root)
    part = out + ".part"
    if os.path.exists(out):
        raise NamesError(f"{out} exists: a made table is never written over "
                         "(a change is a new version)")
    log("1. inputs (pinned)")
    inp = read_inputs(run, spec, root)
    log(f"   {len(inp.species)} species, {len(inp.fixed)} of them fixed; "
        f"WoRMS's other names for {len(inp.other_names)}")
    log(f"2. the GBIF archive [{time.time() - t0:,.0f}s]")
    g, e = spec["names"]["gbif"], spec["names"]["english"]
    gbif = Backbone.read(run["gbif_backbone"], g["kingdom"], g["rank"],
                         e["language"])
    log(f"   {len(gbif.rows):,} animal species names; lines that cannot be "
        f"read {gbif.skipped or 'none'}")
    log(f"3. the table [{time.time() - t0:,.0f}s]")
    data = table(inp, gbif)
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    try:
        with open(os.path.join(part, TABLE), "wb") as fh:
            fh.write(data)
        log("4. checks on the table as written, the archive read again "
            f"[{time.time() - t0:,.0f}s]")
        checks, problems, counts = run_checks(os.path.join(part, TABLE), inp,
                                              spec, run, gbif)
        for k in CHECKS:
            log(f"  {'ok  ' if checks[k] else 'FAIL'}  {k}  "
                f"{spec['checks'][k]}")
            for p in problems.get(k, [])[:20]:
                log(f"          {p}")
        if not all(checks.values()):
            raise NamesError("checks failed: " + ", ".join(problems)
                             + "; nothing kept")
        manifest = {
            "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "provenance": provenance,
            "spec_sha256_normalised": sha256_normalised(
                os.path.join(root, run["spec"])),
            "inputs_sha256": inp.hashes, "counts": counts, "checks": checks,
            "archive_lines_skipped": gbif.skipped,
            "files_sha256": {TABLE: hashlib.sha256(data).hexdigest().upper()},
            "elapsed_s": round(time.time() - t0, 1)}
        with open(os.path.join(part, MANIFEST), "w", encoding="utf-8",
                  newline="\n") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        os.replace(part, out)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return out


def load(root):
    """names.csv read back -> list of rows (dicts, species_id an int), after
    checking it against its manifest and that every check passed. The text
    extraction reads the table through this, never by itself."""
    folder = published_dir(root)
    path = os.path.join(folder, MANIFEST)
    if not os.path.exists(path):
        raise NamesError(f"{folder}: no {MANIFEST}")
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    if list(man.get("checks", {})) != CHECKS or not all(
            man["checks"].values()):
        raise NamesError("the names table's checks did not all pass")
    # A CRLF checkout is the same table: compared with LF line endings.
    with open(os.path.join(folder, TABLE), "rb") as fh:
        data = fh.read().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest().upper() != man["files_sha256"].get(
            TABLE):
        raise NamesError(f"{TABLE} differs from its manifest")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))
    return [{**r, "species_id": int(r["species_id"])} for r in rows]
