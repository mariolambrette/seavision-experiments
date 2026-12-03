"""The published split and check 13 (schedule WP22, part 2d-ii; decision 9).

Shard keys cannot rebuild the split from the public releases, so the split is
also written at the level it was drawn, keyed on each source's own
identifiers:

    ozfish_deployments.csv   video_id, survey, partition
                             (the video id is the first field of every OzFish
                             crop file name and of every background frame key)
    fishwio_videos.csv       video_name, shooting, site, partition
                             (one shooting per video; checked)
    fathomnet_images.csv.gz  image_uuid, partition (FathomNet image UUIDs: our
                             groups are inferred, not public, so images are
                             listed; ~470,000 rows, for the Zenodo deposit)
    heldout_genera.csv       genus, aphia_id (WoRMS; blank where the collation
                             has no genus-rank category for it)
    fixed_species.csv        the shared species set at the largest k (AphiaID,
                             name, genus, held-out flag, in the k = 100 set)
    README.md                how to rebuild every label from these files
    published_manifest.json  provenance, inputs, counts, check 13, hashes

    YOLO-BRUV has no file: every YOLO-BRUV record is test (the rule).
    partition is train, validation, test or ungrouped.

Rebuilding a record's label: find its unit (OzFish video id, FishWIO video
name, FathomNet image UUID; YOLO-BRUV: test), read the unit's partition; the
record's held-out flag is 1 if its WoRMS lineage genus is in
heldout_genera.csv; its label is `ungrouped` for an ungrouped unit, `heldout`
for a flagged record in a train unit, and otherwise the partition.

Check 13 does exactly that, from the published files read back from disk,
for every record of all four shard sets, and requires the working split
files' split, heldout_genus and partition columns exactly. Nothing is kept
unless it passes; a complete folder is never written into.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import platform
import shutil
import time
from collections import Counter, defaultdict

from splits import cut, records
from splits.records import OZ_BG, FN_BG, RecordError, SETS, read_rows, sha256_file
from splits.spec import require_limits, rules_hash

UNGROUPED = "ungrouped"
REPO_FILES = ["ozfish_deployments.csv", "fishwio_videos.csv",
              "heldout_genera.csv", "fixed_species.csv", "README.md",
              "published_manifest.json"]
FATHOMNET_FILE = "fathomnet_images.csv.gz"


# ------------------------------------------------------------- the units
def unit_of(set_name, src, key, public_id, col):
    """The public unit a record belongs to ('' if it has none).
    Crops and square sets: OzFish video id, FishWIO video name, FathomNet
    image UUID, from the collation by the record's uid (the key, but for
    YOLO-BRUV's frame keys). Background: from the frame key. YOLO-BRUV:
    no unit (the rule)."""
    if src == "yolo-bruv":
        return ""
    if set_name == "background":
        if src == "ozfish":
            m = OZ_BG.match(public_id)
            return m["video"] if m else ""
        if src == "fathomnet":
            return public_id[len(FN_BG):] if public_id.startswith(FN_BG) else ""
        return ""
    d = col.img.get(key)
    if d is None:
        return ""
    if src == "ozfish":
        return d["deployment"] or ""
    if src == "fishwio":
        return d["video_name"] or ""
    if src == "fathomnet":
        return d["image_uuid"] or ""
    return ""


def genus_aphia(col, genus):
    """AphiaID of a genus: the id of the collation's genus-rank category of
    that name ('' if there is none; refused if there are two)."""
    ids = sorted(str(i) for i, (rank, name, _g) in col.cat.items()
                 if rank == "genus" and name == genus)
    if len(ids) > 1:
        raise RecordError(f"genus {genus} has two genus-rank categories: {ids}")
    return ids[0] if ids else ""


# ---------------------------------------------------------------- inputs
def verify_split(split_dir, records_dir, spec):
    """The working split as the real draw left it, under the spec as it is
    now. -> its manifest."""
    path = os.path.join(split_dir, "split_manifest.json")
    if not os.path.isfile(path):
        raise RecordError(f"no complete split at {split_dir}")
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    if not man.get("checks") or not all(man["checks"].values()):
        raise RecordError("the split's own checks did not all pass")
    for name, want in man["files_sha256"].items():
        if sha256_file(os.path.join(split_dir, name)) != want:
            raise RecordError(f"split file {name} changed since it was written")
    if man["spec_rules_sha256"] != rules_hash(spec):
        raise RecordError("the split was drawn under other rules")
    if man["spec_limits"] != require_limits(spec):
        raise RecordError("the spec's limits changed since the split was drawn")
    with open(os.path.join(records_dir, "records_manifest.json"),
              encoding="utf-8") as fh:
        rman = json.load(fh)
    if rman["files_sha256"] != man["records_manifest_files"]:
        raise RecordError("the record list is not the one the split was drawn from")
    for name, want in rman["files_sha256"].items():
        if sha256_file(os.path.join(records_dir, name)) != want:
            raise RecordError(f"record file {name} changed since it was written")
    return man


# --------------------------------------------------------------- writing
def collect_units(split_dir, records_dir, col):
    """-> units {source: {unit: Counter(partition)}}, info {(source, unit):
    (stratum, group)}, problems."""
    units = defaultdict(lambda: defaultdict(Counter))
    info = {}
    prob = defaultdict(list)
    for s in SETS:
        recs = read_rows(os.path.join(records_dir, f"records_{s}.csv.gz"))
        spl = cut.read_split(os.path.join(split_dir, f"split_{s}.csv.gz"))
        for rec, row in cut._pairs(recs, spl):
            if rec is None or row is None or rec[:2] != row[:2]:
                prob["record list and split differ"].append(f"{s}: {rec and rec[:2]}"
                                                            f" / {row and row[:2]}")
                continue
            key, src, grp, st, *_x, pub = rec
            part = row[5] or UNGROUPED
            if src == "yolo-bruv":
                if part != "test":
                    prob["a YOLO-BRUV record not in test"].append(f"{s}/{key}")
                continue
            u = unit_of(s, src, key, pub, col)
            if not u:
                prob["a record with no public unit"].append(f"{s}/{src}/{key}")
                continue
            units[src][u][part] += 1
            i0 = info.setdefault((src, u), (st, grp))
            if i0 != (st, grp):
                prob[f"{src} unit in two groups"].append(
                    f"{u}: {i0} and {(st, grp)}")
    for src, us in units.items():
        for u, c in us.items():
            if len(c) > 1:
                prob[f"{src} unit in two partitions"].append(f"{u}: {dict(c)}")
    return units, info, prob


def write_published(folder, units, info, split_dir, col, d_genera):
    """The published files into `folder`. -> {name: sha256}."""
    def part_of(src, u):
        return next(iter(units[src][u]))
    cut._csv(os.path.join(folder, "ozfish_deployments.csv"),
             ["video_id", "survey", "partition"],
             [[u, info[("ozfish", u)][0], part_of("ozfish", u)]
              for u in sorted(units["ozfish"])])
    cut._csv(os.path.join(folder, "fishwio_videos.csv"),
             ["video_name", "shooting", "site", "partition"],
             [[u, info[("fishwio", u)][1], info[("fishwio", u)][0],
               part_of("fishwio", u)] for u in sorted(units["fishwio"])])
    cut._gz_csv(os.path.join(folder, FATHOMNET_FILE),
                ["image_uuid", "partition"],
                ([u, part_of("fathomnet", u)] for u in sorted(units["fathomnet"])))
    cut._csv(os.path.join(folder, "heldout_genera.csv"), ["genus", "aphia_id"],
             [[g, genus_aphia(col, g)] for g in sorted(d_genera)])
    shutil.copyfile(os.path.join(split_dir, "fixed_species.csv"),
                    os.path.join(folder, "fixed_species.csv"))
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write(readme(units))
    return {n: sha256_file(os.path.join(folder, n))
            for n in sorted(os.listdir(folder))}


def readme(units):
    def n(src):
        c = Counter(next(iter(v)) for v in units[src].values())
        return ", ".join(f"{p} {c[p]:,}" for p in
                         ("train", "validation", "test", UNGROUPED) if c[p])
    return f"""# SeaVision v3 split: published files

The split at the level it was drawn, keyed on each source's own public
identifiers, so every label can be rebuilt from the public releases. No
image is included: download each source from its own release.

| File | One row per | Key |
|---|---|---|
| `ozfish_deployments.csv` | OzFish deployment ({n("ozfish")}) | video id: the first field of every OzFish crop file name |
| `fishwio_videos.csv` | FishWIO video ({n("fishwio")}) | video name, as in FishWIO's metadata; one shooting per video |
| `{FATHOMNET_FILE}` (Zenodo) | FathomNet image ({n("fathomnet")}) | FathomNet image UUID |
| `heldout_genera.csv` | held-out genus | genus name (WoRMS lineage), AphiaID |
| `fixed_species.csv` | species in the fixed set | AphiaID |

YOLO-BRUV has no file: every YOLO-BRUV record is test.

**Rebuilding a label.** Find the record's unit (above) and read its
partition (`train`, `validation`, `test` or `ungrouped`). Its held-out flag
is 1 if its genus in the WoRMS lineage is in `heldout_genera.csv`, in every
partition. Its label is `ungrouped` if the unit is ungrouped, `heldout` if
the record is flagged and the unit is in `train` (never trained on), and
otherwise the unit's partition.

**The fixed species set** (`fixed_species.csv`): the species usable at the
largest k (50) in both validation and test, which the score averages over;
`in_k100_set` marks those also usable at k = 100 (the extra scoring of the
chosen backbones). A species is usable at k in a partition if its
deployments there can be divided so that some hold at least k crops and the
rest at least 10.

How the split was drawn: `experiments/v3_split/` (spec, README) and the
`splits/` module of the code deposit.
"""


# ---------------------------------------------------------------- check 13
def read_published(folder):
    """-> ({source: {unit: partition}}, held-out genera)."""
    out = {}
    with open(os.path.join(folder, "ozfish_deployments.csv"), encoding="utf-8") as fh:
        out["ozfish"] = {r["video_id"]: r["partition"] for r in csv.DictReader(fh)}
    with open(os.path.join(folder, "fishwio_videos.csv"), encoding="utf-8") as fh:
        out["fishwio"] = {r["video_name"]: r["partition"] for r in csv.DictReader(fh)}
    with gzip.open(os.path.join(folder, FATHOMNET_FILE), "rt", newline="",
                   encoding="utf-8") as fh:
        out["fathomnet"] = {r["image_uuid"]: r["partition"] for r in csv.DictReader(fh)}
    with open(os.path.join(folder, "heldout_genera.csv"), encoding="utf-8") as fh:
        held = {r["genus"] for r in csv.DictReader(fh)}
    return out, held


def rebuild(set_name, src, key, public_id, genus, pub, held, col):
    """A record's (split, heldout_genus, partition) from the published files
    alone (and the record's own public identity and genus)."""
    if src == "yolo-bruv":
        p = "test"
    else:
        p = pub.get(src, {}).get(unit_of(set_name, src, key, public_id, col))
        if p is None:
            return None
    flag = "1" if genus and genus in held else "0"
    if p == UNGROUPED:
        return ["ungrouped", flag, ""]
    return ["heldout" if (p == "train" and flag == "1") else p, flag, p]


def check13(folder, split_dir, records_dir, col):
    """-> (ok, problems, records compared)."""
    pub, held = read_published(folder)
    prob = defaultdict(list)
    n = 0
    for s in SETS:
        recs = read_rows(os.path.join(records_dir, f"records_{s}.csv.gz"))
        spl = cut.read_split(os.path.join(split_dir, f"split_{s}.csv.gz"))
        for rec, row in cut._pairs(recs, spl):
            if rec is None or row is None or rec[:2] != row[:2]:
                prob["record list and split differ"].append(s)
                continue
            n += 1
            key, src, _g, _st, _sp, _spn, gen, pubid = rec
            got = rebuild(s, src, key, pubid, gen, pub, held, col)
            want = [row[2], row[4], row[5]]
            if got is None:
                prob["unit not in the published files"].append(f"{s}/{src}/{key}")
            elif got != want:
                prob["label rebuilt differs"].append(
                    f"{s}/{key}: published gives {got}, split has {want}")
    return not prob, {k: v[:20] for k, v in prob.items()}, n


# ------------------------------------------------------------------- run
def publish(run, spec, provenance, log=print):
    """Write <out>/published/ and run check 13. -> the folder.
    Raises RecordError (writing <out>/published.failed.json) on refusal or
    failure."""
    t0 = time.time()
    rules = spec["rules"]
    out = os.path.join(run["out"], "published")
    failed = out + ".failed.json"
    if os.path.exists(out):
        raise RecordError(f"{out} exists: a complete folder is never written into")
    part = out + ".part"
    if os.path.exists(part):
        shutil.rmtree(part)
    split_dir = os.path.join(run["out"], "split")
    rec_dir = os.path.join(run["out"], "records")
    log("1. the split and the record list")
    sman = verify_split(split_dir, rec_dir, spec)
    log(f"  split drawn with seed {sman['seed_used']}; its checks passed; "
        "files unchanged")
    log("2. inputs")
    hashes = records.verify_inputs(run, rules, log)
    log("3. collation")
    col = records.Collation([run["coco_main"], run["coco_fathomnet"]],
                            run["fathomnet_groups"], log)
    log(f"4. units [{time.time() - t0:,.0f}s]")
    units, info, prob = collect_units(split_dir, rec_dir, col)
    base = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "provenance": provenance, "spec_rules_sha256": rules_hash(spec),
            "split_manifest_sha256": sha256_file(
                os.path.join(split_dir, "split_manifest.json")),
            "seed_used": sman["seed_used"], "inputs": hashes}
    if prob:
        _fail(failed, dict(base, problems={k: {"n": len(v), "first": v[:20]}
                                           for k, v in prob.items()}))
        raise RecordError("the split cannot be published per unit: "
                          + ", ".join(prob) + f" (details in {failed})")
    log(f"5. writing [{time.time() - t0:,.0f}s]")
    os.makedirs(part)
    files = write_published(part, units, info, split_dir, col,
                            sman["heldout_genera"])
    log(f"6. check 13: every label rebuilt from the published files "
        f"[{time.time() - t0:,.0f}s]")
    ok, det, n = check13(part, split_dir, rec_dir, col)
    log(f"  {'ok  ' if ok else 'FAIL'}  13_labels_rebuilt_from_published_files "
        f"({n:,} records)")
    counts = {src: dict(Counter(next(iter(v)) for v in us.values()))
              for src, us in sorted(units.items())}
    manifest = dict(base, counts=counts,
                    checks={"13_labels_rebuilt_from_published_files": ok},
                    records_compared=n, problems=det, files_sha256=files,
                    python=platform.python_version(),
                    elapsed_s=round(time.time() - t0, 1))
    if not ok:
        shutil.rmtree(part)
        _fail(failed, manifest)
        raise RecordError(f"check 13 failed (details in {failed})")
    with open(os.path.join(part, "published_manifest.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(cut._dumps(manifest))
    os.replace(part, out)
    if os.path.exists(failed):
        os.remove(failed)
    return out


def verify_and_copy(published_dir, repo_dir):
    """Copy only a complete published folder whose files are as written."""
    path = os.path.join(published_dir, "published_manifest.json")
    if not os.path.isfile(path):
        raise RecordError(f"no complete published folder at {published_dir}")
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    if not all(man["checks"].values()):
        raise RecordError("check 13 did not pass")
    for name, want in man["files_sha256"].items():
        if sha256_file(os.path.join(published_dir, name)) != want:
            raise RecordError(f"published file {name} changed since it was "
                              "written")
    return copy_to_repo(published_dir, repo_dir)


def copy_to_repo(published_dir, repo_dir):
    """The small published files into the repository folder (the FathomNet
    list stays on disk for the Zenodo deposit). -> {name: sha256}."""
    if os.path.exists(repo_dir) and os.listdir(repo_dir):
        raise RecordError(f"{repo_dir} is not empty: published files are "
                          "never overwritten")
    os.makedirs(repo_dir, exist_ok=True)
    out = {}
    for name in REPO_FILES:
        shutil.copyfile(os.path.join(published_dir, name),
                        os.path.join(repo_dir, name))
        out[name] = sha256_file(os.path.join(repo_dir, name))
    return out


def _fail(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(cut._dumps(obj))
