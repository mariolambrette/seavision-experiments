"""The v3 record list (schedule WP22, part 2c-i; decision "Record list").

Every record of the four shard sets, with what the split needs about it:

    key, source, group, stratum, species_id, species_name, genus, public_id

Keys are listed from the shard tars themselves (what every later step reads).
Everything else comes from the collation (one source of truth), plus the
FathomNet groups file for FathomNet's inferred groups. FishWIO and YOLO-BRUV
public paths are recovered from the raw archives: each uid is
'{prefix}-' + sha256(path relative to the raw root)[:10] (converters/common.py
uid_for), so the one path that hashes to a record's uid is its path.

    groups    OzFish deployment (video); FishWIO shooting; FathomNet inferred
              group; YOLO-BRUV deployment. '' = ungrouped.
    strata    OzFish survey; FishWIO site; FathomNet owner institution;
              YOLO-BRUV '' (one stratum). A group whose records name more
              than one stratum takes the one most of its records name (ties
              alphabetical); every such group must be pinned in the spec
              (sources.<source>.stratum_conflicts) or the build stops (D7e).
    species   category id (accepted AphiaID) and name, species rank only.
    genus     lineage genus; for a genus-rank category, its own name.
    public_id OzFish crop_metadata.csv uid; FishWIO archive path; FathomNet
              box uuid; YOLO-BRUV frame path; background: the frame key.

Written to <out>/records/ only if every check passes (checks 1, 10 and 14 of
the WP22 list, plus the loader's own); otherwise nothing is written there and
the failures go to <out>/records.failed.json. Never written into once
complete.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import platform
import re
import shutil
import sys
import tarfile
import time
from collections import Counter, defaultdict

from splits.spec import rules_hash

SETS = ["crops", "square-m00", "square-m10", "background"]
COLUMNS = ["key", "source", "group", "stratum", "species_id", "species_name",
           "genus", "public_id"]
PREFIX_SOURCE = {"ozfish": "ozfish", "fishwio": "fishwio",
                 "yolo-bruv": "yolo-bruv", "fn": "fathomnet"}
UID_RE = re.compile(r"^(?P<prefix>ozfish|fishwio|yolo-bruv|fn)-[0-9a-f]{10}$")
FRAME_KEY_RE = re.compile(r"^(?P<uid>.+)-a(?P<ann>\d+)$")
TAR_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{6})\.tar$")
OZ_BG = re.compile(r"^ozfish-(?P<video>.+)_(?P<cam>[A-Za-z]+)_(?P<frame>\d+)$")
FN_BG = "fathomnet-"
RAW_SOURCES = ("fishwio", "yolo-bruv")


class RecordError(Exception):
    pass


# --------------------------------------------------------------- hashing
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest().upper()


def input_paths(run):
    """Every pinned input -> its path on this machine."""
    out = {"coco_main_sha256": run["coco_main"],
           "coco_fathomnet_sha256": run["coco_fathomnet"],
           "fathomnet_groups_sha256": run["fathomnet_groups"]}
    for s in SETS:
        out[f"shard_build_manifest_sha256/{s}"] = os.path.join(
            run["shards"], s, "build_manifest.json")
        out[f"dev_v1_split_sha256/{s}"] = os.path.join(
            run["dev_v1"], f"split_{s}.csv.gz")
    return out


def pinned(rules, name):
    a, _, b = name.partition("/")
    v = rules["inputs"][a]
    return (v[b] if b else v).upper()


def verify_inputs(run, rules, log=print):
    """sha256 of every pinned input against the spec. -> {name: sha256}."""
    got, bad = {}, []
    for name, path in input_paths(run).items():
        if not os.path.isfile(path):
            bad.append(f"{name}: missing {path}")
            continue
        log(f"  hashing {path}")
        got[name] = sha256_file(path)
        if got[name] != pinned(rules, name):
            bad.append(f"{name}: {got[name][:12]}… != pinned "
                       f"{pinned(rules, name)[:12]}…")
    if bad:
        raise RecordError("inputs differ from the spec:\n  " + "\n  ".join(bad))
    return got


# ------------------------------------------------------------- collation
def uid_source(uid):
    m = UID_RE.match(uid)
    return PREFIX_SOURCE[m["prefix"]] if m else None


def key_uid(key, provenance_frame):
    """-> (uid, annotation id or None) by the shard builder's key rule."""
    if provenance_frame:
        m = FRAME_KEY_RE.match(key)
        return (m["uid"], int(m["ann"])) if m else (key, None)
    return key, None


class Collation:
    """What the split needs from the two COCO files and the groups file."""

    def __init__(self, coco_paths, fathomnet_groups, log=print):
        self.img = {}          # uid -> dict(source, frame, groups..., public)
        self.ann_of = {}       # uid -> [(ann id, category id)]
        self.cat = {}          # category id -> (rank, name, genus)
        self.problems = defaultdict(list)
        for path in coco_paths:
            log(f"  loading {path}")
            with open(path, encoding="utf-8") as fh:
                doc = json.load(fh)
            for c in doc["categories"]:
                rank = str(c.get("rank", "")).lower()
                lin = c.get("lineage") or {}
                genus = lin.get("genus") or (c.get("name") if rank == "genus"
                                             else "") or ""
                self.cat[c["id"]] = (rank, c.get("name") or "", genus)
            ds = {d["id"]: d.get("name") for d in doc.get("datasets", [])}
            for im in doc["images"]:
                uid = os.path.splitext(im["file_name"])[0]
                src = uid_source(uid)
                if src is None:
                    self.problems["uid with no known prefix"].append(uid)
                    continue
                dname = ds.get(im.get("dataset_id"))
                if dname is not None and dname != src:
                    self.problems["dataset name differs from the uid's"] \
                        .append(f"{uid}: {dname}")
                if uid in self.img:
                    self.problems["duplicate uid"].append(uid)
                g = im.get("groups") or {}
                sm = im.get("source_meta") or {}
                self.img[uid] = {
                    "source": src,
                    "frame": im.get("crop_provenance") == "frame",
                    "deployment": str(g.get("deployment") or ""),
                    "survey": str(g.get("survey") or ""),
                    "site": str(g.get("site") or ""),
                    "institution": str(sm.get("owner_institution") or ""),
                    "ozfish_uid": sm.get("ozfish_uid"),
                    "video_name": sm.get("video_name"),
                    "box_uuid": sm.get("fathomnet_box_uuid"),
                    "image_uuid": sm.get("fathomnet_image_uuid"),
                }
            iid_uid = {im["id"]: os.path.splitext(im["file_name"])[0]
                       for im in doc["images"]}
            for an in doc["annotations"]:
                u = iid_uid.get(an["image_id"])
                if u is not None:
                    self.ann_of.setdefault(u, []).append(
                        (an["id"], an.get("category_id")))
            del doc, iid_uid
        self.fn_by_uid, self.fn_by_uuid = {}, {}
        log(f"  loading {fathomnet_groups}")
        with gzip.open(fathomnet_groups, "rt", newline="",
                       encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                grp = r.get("inferred_deployment") or ""
                self.fn_by_uid[r["uid"]] = grp
                if grp and r.get("fathomnet_image_uuid"):
                    self.fn_by_uuid[r["fathomnet_image_uuid"]] = grp
        # one stratum per group: the one most of its records name (ties
        # alphabetical); groups whose records disagree are kept for the spec
        votes = defaultdict(Counter)
        for uid, d in self.img.items():
            grp, st = self.raw_group_stratum(uid)
            if not grp:
                continue
            if not st and d["source"] != "yolo-bruv":
                self.problems["a grouped record with no stratum"].append(uid)
                continue
            votes[(d["source"], grp)][st] += 1
        self.stratum_of, self.conflicts = {}, {}
        for key, c in votes.items():
            best = sorted(c.items(), key=lambda x: (-x[1], x[0]))[0][0]
            self.stratum_of[key] = best
            if len(c) > 1:
                self.conflicts[key] = {"counts": dict(sorted(c.items())),
                                       "chosen": best}
        self.oz_dep_survey = {g: st for (s, g), st in self.stratum_of.items()
                              if s == "ozfish"}

    def raw_group_stratum(self, uid):
        """The group and stratum one record names, before any resolution."""
        d = self.img[uid]
        s = d["source"]
        if s == "fathomnet":
            return self.fn_by_uid.get(uid, ""), d["institution"]
        if s == "ozfish":
            return d["deployment"], d["survey"]
        if s == "fishwio":
            return d["deployment"], d["site"]
        return d["deployment"], ""

    def group_stratum(self, uid):
        """-> (group, the group's one stratum); ('', '') if ungrouped."""
        grp, _ = self.raw_group_stratum(uid)
        if not grp:
            return "", ""
        return grp, self.stratum_of.get((self.img[uid]["source"], grp), "")

    def taxon(self, uid, ann_id):
        """-> (species_id, species_name, genus); '' where there is none."""
        anns = self.ann_of.get(uid, [])
        if ann_id is not None:
            anns = [a for a in anns if a[0] == ann_id]
        if not anns:
            return "", "", ""
        rank, name, genus = self.cat.get(anns[0][1], ("", "", ""))
        if rank == "species":
            return str(anns[0][1]), name, genus
        return "", "", genus


# ------------------------------------------------------------ raw paths
def raw_paths(root, prefix, wanted):
    """{uid: path relative to root} for the wanted uids, by walking root and
    hashing every file's relative path as converters/common.py uid_for.
    -> (found, uids matched by more than one path)."""
    found, dup = {}, set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for fn in sorted(filenames):
            rel = os.path.relpath(os.path.join(dirpath, fn), root) \
                .replace("\\", "/")
            uid = f"{prefix}-{hashlib.sha256(rel.encode('utf-8')).hexdigest()[:10]}"
            if uid in wanted:
                if uid in found:
                    dup.add(uid)
                found[uid] = rel
    return found, dup


# ---------------------------------------------------------------- shards
def tars_by_source(set_dir, set_name):
    out = defaultdict(list)
    for f in sorted(os.listdir(set_dir)):
        m = TAR_RE.match(f)
        if not m:
            continue
        prefix = m["prefix"]
        if not prefix.startswith(set_name + "-"):
            raise RecordError(f"unexpected tar name {f} in {set_dir}")
        out[prefix[len(set_name) + 1:]].append(
            (int(m["idx"]), os.path.join(set_dir, f)))
    return {s: [p for _i, p in sorted(v)] for s, v in out.items()}


def iter_keys(tar_path, want_json):
    """(key, meta or None) per record, from each record's .json member."""
    with tarfile.open(tar_path, mode="r:") as tf:
        for info in tf:
            if not info.isfile():
                continue
            key, _, ext = info.name.partition(".")
            if ext == "json":
                yield key, (json.loads(tf.extractfile(info).read())
                            if want_json else None)


# --------------------------------------------------------------- the list
def record_rows(set_name, src, key, meta, col, raw, problems):
    """One record -> its row (as COLUMNS)."""
    if set_name == "background":
        if (meta or {}).get("source") != src:
            problems["background record source differs from its tar"] \
                .append(key)
        fk = (meta or {}).get("frame_key") or ""
        if src == "ozfish":
            m = OZ_BG.match(fk)
            grp = m["video"] if m else ""
            if grp not in col.oz_dep_survey:
                problems["background frame with unknown OzFish deployment"] \
                    .append(fk)
                grp = ""
            return [key, src, grp, col.oz_dep_survey.get(grp, ""), "", "",
                    "", fk]
        if src == "fathomnet":
            uu = fk[len(FN_BG):] if fk.startswith(FN_BG) else ""
            if not uu:
                problems["background frame key not fathomnet-{uuid}"].append(fk)
            grp = col.fn_by_uuid.get(uu, "")
            return [key, src, grp,
                    col.stratum_of.get(("fathomnet", grp), "") if grp else "",
                    "", "", "", fk]
        if fk not in col.img:
            problems["background frame not in the collation"].append(fk)
            return [key, src, "", "", "", "", "", fk]
        grp, st = col.group_stratum(fk)
        return [key, src, grp, st if grp else "", "", "", "", fk]
    # crops and square sets
    probe, _ = key_uid(key, True)
    frame = probe in col.img and col.img[probe]["frame"]
    uid, ann = key_uid(key, frame)
    d = col.img.get(uid)
    if d is None:
        problems["key not in the collation"].append(key)
        return [key, src, "", "", "", "", "", ""]
    if d["source"] != src:
        problems["tar source differs from the collation"].append(key)
    if not frame and len(col.ann_of.get(uid, [])) > 1:
        problems["a crop image with more than one annotation"].append(key)
    grp, st = col.group_stratum(uid)
    sp, spn, gen = col.taxon(uid, ann)
    if src == "ozfish":
        pub = d["ozfish_uid"]
    elif src == "fathomnet":
        pub = d["box_uuid"]
    else:
        pub = raw[src].get(uid)
    if pub is None or pub == "":
        problems[f"{src} record with no public id"].append(key)
        pub = ""
    return [key, src, grp, st if grp else "", sp, spn, gen, str(pub)]


def build(run, rules, out_dir, provenance=None, log=print):
    """Build, check and write the record list. -> manifest dict.
    provenance: what the entry script knows about the code that ran.
    Raises RecordError (writing records.failed.json) if any check fails."""
    t0 = time.time()
    final = os.path.join(out_dir, "records")
    if os.path.exists(final):
        raise RecordError(f"{final} exists: a complete record list is never "
                          "written into")
    os.makedirs(out_dir, exist_ok=True)
    part = final + ".part"
    if os.path.exists(part):
        shutil.rmtree(part)
    os.makedirs(part)
    log("1. inputs")
    hashes = verify_inputs(run, rules, log)
    log("2. collation")
    col = Collation([run["coco_main"], run["coco_fathomnet"]],
                    run["fathomnet_groups"], log)
    problems = defaultdict(list)
    for name, items in col.problems.items():
        problems[f"collation: {name}"].extend(items)
    conflicts = {f"{s}/{g}": v for (s, g), v in sorted(col.conflicts.items())}
    pinned = {f"{s}/{g}": st for s, cfg in rules["sources"].items()
              for g, st in (cfg.get("stratum_conflicts") or {}).items()}
    if {k: v["chosen"] for k, v in conflicts.items()} != pinned:
        problems["stratum conflicts differ from the spec"].append(
            f"data: { {k: v['chosen'] for k, v in conflicts.items()} }; "
            f"spec: {pinned}")
    log(f"  stratum conflicts: {len(conflicts)} "
        f"({'as pinned in the spec' if not problems.get('stratum conflicts differ from the spec') else 'NOT as in the spec'})")

    log("3. raw archives")
    raw = {}
    for src in RAW_SOURCES:
        wanted = {u for u, d in col.img.items() if d["source"] == src}
        found, dup = raw_paths(run["raw"][src], src, wanted)
        raw[src] = found
        if dup:
            problems[f"{src} uid matched by two raw paths"].extend(sorted(dup))
        log(f"  {src}: {len(found):,} of {len(wanted):,} images found")

    log("4. shards")
    counts = {s: Counter() for s in SETS}
    ungrouped = {s: Counter() for s in SETS}
    stratum_of = {}                              # (source, group) -> stratum
    oz_keys = {}
    key_group = {}                               # (source, key) -> group
    files = {}
    for set_name in SETS:
        set_dir = os.path.join(run["shards"], set_name)
        if not os.path.isdir(set_dir):
            raise RecordError(f"missing shard set {set_dir}")
        rows, seen = [], set()
        for src, tars in sorted(tars_by_source(set_dir, set_name).items()):
            for tp in tars:
                log(f"  {set_name:<11} {os.path.basename(tp)} "
                    f"[{time.time() - t0:,.0f}s]")
                for key, meta in iter_keys(tp, set_name == "background"):
                    if key in seen:
                        problems[f"{set_name}: duplicate key"].append(key)
                    seen.add(key)
                    row = record_rows(set_name, src, key, meta, col, raw,
                                      problems)
                    rows.append(row)
        rows.sort(key=lambda r: (r[1], r[0]))
        for key, src, grp, st, *_ in rows:
            counts[set_name][src] += 1
            if not grp:
                ungrouped[set_name][src] += 1
                continue
            if not st and src != "yolo-bruv":
                problems["a grouped record with no stratum"].append(
                    f"{set_name}/{key}")
            prev = stratum_of.setdefault((src, grp), st)
            if prev != st:
                problems["a group in two strata"].append(
                    f"{src}/{grp}: {prev!r} and {st!r}")
            if set_name != "background":
                g0 = key_group.setdefault((src, key), grp)
                if g0 != grp:
                    problems["a key with different groups in two sets"] \
                        .append(key)
        oz_keys[set_name] = {r[0] for r in rows if r[1] == "ozfish"}
        path = os.path.join(part, f"records_{set_name}.csv.gz")
        write_rows(path, rows)
        files[os.path.basename(path)] = sha256_file(path)
        log(f"  {set_name}: {len(rows):,} records")
        check14(run, set_name, rows, problems, log)
        del rows, seen

    checks = {}
    want = rules["expected_records"]
    checks["1_records_as_shard_builds"] = all(
        dict(counts[s]) == want[s] for s in SETS)
    wantu = rules["expected_ungrouped"]
    checks["10_ungrouped_as_expected"] = all(
        {k: v for k, v in ungrouped[s].items() if v} == wantu.get(s, {})
        for s in SETS)
    checks["ozfish_keys_same_in_crops_and_squares"] = (
        oz_keys["crops"] == oz_keys["square-m00"] == oz_keys["square-m10"])
    checks["14_agrees_with_dev_v1"] = not problems.get("14_dev_v1")
    checks["no_record_problems"] = not any(
        v for k, v in problems.items() if k != "14_dev_v1")
    groups = Counter((s, st) for (s, _g), st in stratum_of.items())
    manifest = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": provenance or {},
        "spec_rules_sha256": rules_hash({"rules": rules}),
        "inputs": {n: {"path": p, "sha256": hashes.get(n)}
                   for n, p in input_paths(run).items()},
        "raw_roots": run["raw"],
        "python": platform.python_version(),
        "counts": {s: dict(counts[s]) for s in SETS},
        "ungrouped": {s: {k: v for k, v in ungrouped[s].items() if v}
                      for s in SETS},
        "groups_per_stratum": {f"{s}/{st}": n for (s, st), n
                               in sorted(groups.items())},
        "stratum_conflicts": conflicts,
        "checks": checks,
        "problems": {k: {"n": len(v), "first": v[:20]}
                     for k, v in sorted(problems.items()) if v},
        "files_sha256": files,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if not all(checks.values()):
        shutil.rmtree(part)
        with open(final + ".failed.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        raise RecordError("checks failed: " + ", ".join(
            k for k, v in checks.items() if not v)
            + f" (details in {final}.failed.json)")
    with open(os.path.join(part, "records_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    os.replace(part, final)
    if os.path.exists(final + ".failed.json"):
        os.remove(final + ".failed.json")
    return manifest


def write_rows(path, rows):
    """Deterministic gzip CSV (mtime 0, LF line endings)."""
    with open(path, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as txt:
                w = csv.writer(txt, lineterminator="\n")
                w.writerow(COLUMNS)
                w.writerows(rows)


def read_rows(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        head = next(r)
        if head != COLUMNS:
            raise RecordError(f"{path}: columns {head} != {COLUMNS}")
        yield from r


def check14(run, set_name, rows, problems, log=print):
    """The record list agrees with dev_v1's split file on key, source and
    group (a cross-check; dev_v1 is never read for anything else)."""
    path = os.path.join(run["dev_v1"], f"split_{set_name}.csv.gz")
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        theirs = {(r["key"], r["source"], r["group"])
                  for r in csv.DictReader(fh)}
    ours = {(r[0], r[1], r[2]) for r in rows}
    only_ours, only_theirs = ours - theirs, theirs - ours
    if only_ours or only_theirs:
        problems["14_dev_v1"].append(
            f"{set_name}: {len(only_ours)} only here, {len(only_theirs)} only "
            f"in dev_v1, e.g. {sorted(only_ours)[:2]} / "
            f"{sorted(only_theirs)[:2]}")
    log(f"  check 14 {set_name}: "
        f"{'agrees' if not (only_ours or only_theirs) else 'DIFFERS'}")


# ------------------------------------------------- what a draw is built on
def load_draw_input(records_dir, rules, log=print):
    """The record list -> splits.draw.DrawInput (strata from every set;
    species from OzFish crops; eligible genera over all OzFish)."""
    from splits.allocate import eligible_genera
    from splits.draw import DrawInput
    with open(os.path.join(records_dir, "records_manifest.json"),
              encoding="utf-8") as fh:
        man = json.load(fh)
    if man["spec_rules_sha256"] != rules_hash({"rules": rules}):
        raise RecordError("the record list was built under different rules")
    for name, want in man["files_sha256"].items():
        got = sha256_file(os.path.join(records_dir, name))
        if got != want:
            raise RecordError(f"{name} changed since it was written")
    strata = defaultdict(lambda: defaultdict(set))
    species_groups = defaultdict(lambda: defaultdict(int))
    group_crops = defaultdict(int)
    genus_of, names = {}, {}
    for set_name in SETS:
        for key, src, grp, st, sp, spn, gen, _pub in read_rows(
                os.path.join(records_dir, f"records_{set_name}.csv.gz")):
            if grp:
                strata[src][st].add(grp)
                if set_name == "crops":
                    group_crops[(src, grp)] += 1
            if set_name == "crops" and src == "ozfish" and grp and sp:
                species_groups[sp][grp] += 1
                genus_of[sp] = gen
                names[sp] = spn
    h = rules["heldout_genera"]
    sg = {sp: dict(d) for sp, d in species_groups.items()}
    eligible = eligible_genera(sg, genus_of, k=h["eligible_k"],
                               min_species=h["eligible_min_species"],
                               q_min=rules["usable"]["q_min"])
    return DrawInput(
        strata={s: {st: sorted(gs) for st, gs in d.items()}
                for s, d in strata.items()},
        species_groups=sg, genus_of=genus_of, eligible=eligible,
        group_crops=dict(group_crops),
        meta={"species_names": names, "records_manifest": man})


if __name__ == "__main__":
    sys.exit("run experiments/v3_split/records.py")
