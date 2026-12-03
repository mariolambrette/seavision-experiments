"""The real draw, the working split files, and checks 1-12 (schedule WP22,
part 2d-i; decisions 6, 7a-7e, 8, 9).

The draw: seed 12345, then 12346, ... up to max_attempts; the first draw
meeting every limit is kept (splits.draw.real_draw); every attempt is logged.
Each record of the record list is then labelled and written, one file per
shard set, in lock_v1's format plus two columns (existing readers use `split`):

    split_<set>.csv.gz   key, source, split, group, heldout_genus, partition,
                         public_id
                         split: train, validation, test, heldout (held-out
                         genus in a training group), ungrouped;
                         partition: the group's partition ('' if ungrouped)
    groups.csv           source, stratum, group, partition: the units drawn
    heldout_genera.csv   genus
    fixed_species.csv    species usable at the largest k in both validation
                         and test (the fixed set the score averages over),
                         and whether each is also usable at k = 100 (the
                         extra scoring of the winners, decision 2)
    draw_attempts.json   every attempt: seed, genera, values, limits missed
    split_manifest.json  provenance, inputs, limits, values, counts, checks,
                         file hashes

Checks 1-12 run on the files as written (read back from disk); 12 draws and
writes everything a second time and compares. Only if all pass is the folder
renamed from split.part to split; otherwise nothing is kept and the reasons go
to split.failed.json. A complete split is never written into: a change of
rules or limits after it is a new version (v3.1).
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
import platform
import shutil
import time
from collections import Counter, defaultdict
from fractions import Fraction

from evaluate.draws import usable_at
from splits import allocate, draw, records, standards
from splits.label import LABELS, label_record
from splits.records import RecordError, SETS, read_rows, sha256_file
from splits.spec import require_limits, rules_hash

SPLIT_COLUMNS = ["key", "source", "split", "group", "heldout_genus",
                 "partition", "public_id"]
EXTRA_K = 100                       # the winners' extra scoring (decision 2)
CHECKS = ["1_one_label_per_record_totals_as_shard_builds",
          "2_no_group_in_two_partitions",
          "3_no_heldout_genus_record_labelled_train",
          "4_a_key_in_several_sets_has_one_label",
          "5_fishwio_yolobruv_never_train_yolobruv_all_test",
          "6_stratum_counts_as_the_rounding_rule",
          "7_background_in_its_deployments_partition",
          "8_every_input_sha256_recorded_and_as_pinned",
          "9_standards_recounted_equal_the_draws",
          "10_ungrouped_as_expected",
          "11_heldout_flag_matches_heldout_genera",
          "12_same_config_twice_identical_files"]


# ---------------------------------------------------------------- writing
def _gz_csv(path, header, rows):
    """Deterministic gzip CSV (mtime 0, LF line endings)."""
    with open(path, "wb") as raw_fh:
        with gzip.GzipFile(fileobj=raw_fh, mode="wb", mtime=0) as gz:
            with io.TextIOWrapper(gz, encoding="utf-8", newline="") as txt:
                w = csv.writer(txt, lineterminator="\n")
                w.writerow(header)
                w.writerows(rows)


def _csv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def read_split(path):
    with gzip.open(path, "rt", newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        head = next(r)
        if head != SPLIT_COLUMNS:
            raise RecordError(f"{path}: columns {head} != {SPLIT_COLUMNS}")
        yield from r


def _dumps(obj):
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def labelled_rows(records_dir, set_name, d):
    """The record list of one set, labelled by draw d, in the record list's
    order (source, key)."""
    held = set(d["genera"])
    for key, src, grp, _st, _sp, _spn, gen, pub in read_rows(
            os.path.join(records_dir, f"records_{set_name}.csv.gz")):
        label, flag = label_record(src, grp, gen, d["partition_of"], held)
        part = d["partition_of"][(src, grp)] if grp else ""
        yield [key, src, label, grp, str(flag), part, pub]


def write_split(folder, records_dir, d, inp, rules, attempts):
    """Every file of the working split into `folder`. -> {name: sha256}."""
    for s in SETS:
        _gz_csv(os.path.join(folder, f"split_{s}.csv.gz"), SPLIT_COLUMNS,
                labelled_rows(records_dir, s, d))
    _csv(os.path.join(folder, "groups.csv"),
         ["source", "stratum", "group", "partition"],
         [[src, st, g, d["partition_of"][(src, g)]]
          for src in sorted(inp.strata) for st in sorted(inp.strata[src])
          for g in sorted(inp.strata[src][st])])
    _csv(os.path.join(folder, "heldout_genera.csv"), ["genus"],
         [[g] for g in sorted(d["genera"])])
    fixed = d["values"]["fixed_species"][d["largest_k"]]
    extra = set(d["values"]["fixed_species"].get(EXTRA_K, []))
    names = inp.meta.get("species_names", {})
    held = set(d["genera"])
    _csv(os.path.join(folder, "fixed_species.csv"),
         ["species_id", "species_name", "genus", "heldout_genus",
          f"in_k{EXTRA_K}_set"],
         [[sp, names.get(sp, ""), inp.genus_of.get(sp, ""),
           int(inp.genus_of.get(sp) in held), int(sp in extra)]
          for sp in sorted(fixed, key=lambda x: (len(x), x))])
    with open(os.path.join(folder, "draw_attempts.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(_dumps(attempts))
    return {n: sha256_file(os.path.join(folder, n))
            for n in sorted(os.listdir(folder))}


# ----------------------------------------------------------------- checks
def _input_names(rules):
    out = []
    for a, v in rules["inputs"].items():
        if isinstance(v, dict):
            out += [f"{a}/{b}" for b in v]
        else:
            out.append(a)
    return out


def recount(oz, held_sp, parts, nominal, largest_k, unseen_k, q_min):
    """The standards from written rows, by a route of its own.
    oz: {species: {(partition, group): crops}}; held_sp: species of
    held-out genera. -> values in the keys standards.failed reads."""
    ks = sorted({largest_k, unseen_k, EXTRA_K})
    usable = {p: {k: set() for k in ks} for p in parts}
    crops = {p: 0 for p in parts}
    held_crops = {p: 0 for p in parts}
    for sp, cells in oz.items():
        by_p = defaultdict(list)
        for (p, _g), n in cells.items():
            by_p[p].append(n)
            crops[p] += n
            if sp in held_sp:
                held_crops[p] += n
        for p, counts in by_p.items():
            ok = usable_at(counts, ks, q_min=q_min)
            for k in ks:
                if ok[k]:
                    usable[p][k].add(sp)
    fixed = usable["validation"][largest_k] & usable["test"][largest_k]
    total = sum(crops.values())
    share = {p: Fraction(100 * crops[p], total) if total else Fraction(0)
             for p in parts}
    return {
        "fixed_set": {largest_k: len(fixed)},
        "fixed_set_no_heldout": {largest_k: len(fixed - held_sp)},
        "fixed_species": sorted(fixed),
        "extra_species": sorted(usable["validation"][EXTRA_K]
                                & usable["test"][EXTRA_K]),
        "unseen": {"test": len(usable["test"][unseen_k] & held_sp)},
        "share_dev": {p: share[p] - nominal[p] for p in parts},
        "heldout_cap": (Fraction(100 * held_crops["train"], crops["train"])
                        if crops["train"] else Fraction(0)),
    }


def run_checks(folder, records_dir, rules, limits, d, records_manifest):
    """Checks 1-11 on the files in `folder`, read back from disk.
    -> (checks {name: bool}, details {name: [first problems]}, counts)."""
    parts = rules["partitions"]
    det = defaultdict(list)
    with open(os.path.join(folder, "heldout_genera.csv"),
              encoding="utf-8") as fh:
        held = {r["genus"] for r in csv.DictReader(fh)}
    if held != set(d["genera"]):
        det["11"].append(f"heldout_genera.csv {sorted(held)} != the draw's "
                         f"{sorted(d['genera'])}")
    counts = {s: Counter() for s in SETS}
    labels = {s: Counter() for s in SETS}
    ungrouped = {s: Counter() for s in SETS}
    group_parts = defaultdict(set)
    group_stratum = {}
    key_label = {}
    crops_part = {}
    bg_no_crops = 0
    oz = defaultdict(lambda: defaultdict(int))
    held_sp = set()
    for s in SETS:
        recs = read_rows(os.path.join(records_dir, f"records_{s}.csv.gz"))
        spl = read_split(os.path.join(folder, f"split_{s}.csv.gz"))
        bg = []
        n_rec = n_spl = 0
        for rec, row in _pairs(recs, spl):
            n_rec += rec is not None
            n_spl += row is not None
            if rec is None or row is None or rec[:2] != row[:2]:
                det["1"].append(f"{s}: record list {rec[:2] if rec else None}"
                                f" against split {row[:2] if row else None}")
                continue
            key, src, label, grp, flag, part, pub = row
            r_grp, r_st, sp, gen, r_pub = rec[2], rec[3], rec[4], rec[6], rec[7]
            counts[s][src] += 1
            labels[s][(src, label)] += 1
            if label not in LABELS:
                det["1"].append(f"{s}/{key}: label {label!r}")
            if grp != r_grp or pub != r_pub:
                det["1"].append(f"{s}/{key}: group or public id differs from "
                                "the record list")
            # 2: labels agree with partitions, one partition per group
            if label == "ungrouped" or not grp:
                if label != "ungrouped" or grp or part:
                    det["2"].append(f"{s}/{key}: {label!r} with group {grp!r}"
                                    f" and partition {part!r}")
                if label == "ungrouped":
                    ungrouped[s][src] += 1
            else:
                if part not in parts or not (
                        label == part or (label == "heldout" and part == "train")):
                    det["2"].append(f"{s}/{key}: label {label!r} in partition "
                                    f"{part!r}")
                group_parts[(src, grp)].add(part)
                st0 = group_stratum.setdefault((src, grp), r_st)
                if st0 != r_st:
                    det["6"].append(f"{src}/{grp} in strata {st0!r}, {r_st!r}")
            # 3
            if flag == "1" and label == "train":
                det["3"].append(f"{s}/{key}")
            # 4
            if s != "background":
                prev = key_label.setdefault(key, (label, flag))
                if prev != (label, flag):
                    det["4"].append(f"{key}: {prev} in an earlier set, "
                                    f"{(label, flag)} in {s}")
            # 5
            if src in ("fishwio", "yolo-bruv") and (
                    label in ("train", "heldout") or part == "train"):
                det["5"].append(f"{s}/{key}: {src} {label}")
            if src == "yolo-bruv" and label != "test":
                det["5"].append(f"{s}/{key}: yolo-bruv {label}")
            # 7
            if grp and s == "crops":
                crops_part.setdefault((src, grp), part)
            if grp and s == "background":
                bg.append((src, grp, part, key))
            # 11
            want = "1" if gen and gen in held else "0"
            if flag != want:
                det["11"].append(f"{s}/{key}: flag {flag} for genus {gen!r}")
            # 9: OzFish species-level crops by species, partition, group
            if s == "crops" and src == "ozfish" and grp and sp:
                oz[sp][(part, grp)] += 1
                if flag == "1":
                    held_sp.add(sp)
        if n_rec != n_spl:
            det["1"].append(f"{s}: {n_rec} records in the record list, "
                            f"{n_spl} in the split")
        for src, grp, part, key in bg:
            cp = crops_part.get((src, grp))
            if cp is None:
                bg_no_crops += 1
            elif cp != part:
                det["7"].append(f"background/{key}: {part}, its deployment's "
                                f"crops {cp}")
    checks = {}
    want = rules["expected_records"]
    checks[CHECKS[0]] = not det["1"] and all(
        dict(counts[s]) == want[s] for s in SETS)
    if not checks[CHECKS[0]] and not det["1"]:
        det["1"].append(f"counts {({s: dict(counts[s]) for s in SETS})} != "
                        "expected_records")
    # 2, with groups.csv as written
    with open(os.path.join(folder, "groups.csv"), encoding="utf-8") as fh:
        gcsv = {(r["source"], r["group"]): (r["stratum"], r["partition"])
                for r in csv.DictReader(fh)}
    if set(gcsv) != set(group_parts):
        det["2"].append(f"groups.csv lists {len(set(gcsv) - set(group_parts))}"
                        f" groups not in the files and misses "
                        f"{len(set(group_parts) - set(gcsv))}")
    for g, ps in group_parts.items():
        if len(ps) != 1:
            det["2"].append(f"{g[0]}/{g[1]} in {sorted(ps)}")
        elif g not in gcsv or gcsv[g] != (group_stratum[g], next(iter(ps))):
            det["2"].append(f"{g[0]}/{g[1]}: groups.csv says {gcsv.get(g)}")
    checks[CHECKS[1]] = not det["2"]
    checks[CHECKS[2]] = not det["3"]
    checks[CHECKS[3]] = not det["4"]
    checks[CHECKS[4]] = not det["5"]
    # 6: every stratum's partition counts as largest remainder gives them
    by_stratum = defaultdict(Counter)
    for (src, grp), ps in group_parts.items():
        if len(ps) == 1:
            by_stratum[(src, group_stratum[(src, grp)])][next(iter(ps))] += 1
    for (src, st), c in sorted(by_stratum.items()):
        n = sum(c.values())
        want_n = allocate.largest_remainder(
            n, rules["sources"][src]["shares_percent"],
            allocate.tie_keys(d["seed"], src, st, parts))
        if [c.get(p, 0) for p in parts] != want_n:
            det["6"].append(f"{src}/{st}: {[c.get(p, 0) for p in parts]} "
                            f"groups, the rule gives {want_n}")
    checks[CHECKS[5]] = not det["6"]
    checks[CHECKS[6]] = not det["7"]
    # 8: every pinned input's sha256 recorded, as pinned
    rec_in = records_manifest.get("inputs", {})
    for name in _input_names(rules):
        got = (rec_in.get(name) or {}).get("sha256")
        if got is None or got.upper() != records.pinned(rules, name):
            det["8"].append(f"{name}: recorded {got}")
    if records_manifest.get("spec_rules_sha256") != rules_hash({"rules": rules}):
        det["8"].append("record list built under other rules")
    checks[CHECKS[7]] = not det["8"]
    # 9: the standards recounted from the files equal the draw's
    k, uk = d["largest_k"], rules["standards"]["unseen_k"]
    nominal = dict(zip(parts, rules["sources"]["ozfish"]["shares_percent"]))
    rc = recount(oz, held_sp, parts, nominal, k, uk, rules["usable"]["q_min"])
    v = d["values"]
    pairs = [("fixed_set", rc["fixed_set"][k], v["fixed_set"][k]),
             ("fixed_set_no_heldout", rc["fixed_set_no_heldout"][k],
              v["fixed_set_no_heldout"][k]),
             ("fixed_species", rc["fixed_species"], sorted(v["fixed_species"][k])),
             ("extra_species", rc["extra_species"],
              sorted(v["fixed_species"].get(EXTRA_K, []))),
             ("unseen_test", rc["unseen"]["test"], v["unseen"]["test"]),
             ("share_dev", rc["share_dev"], v["share_dev"]),
             ("heldout_cap", rc["heldout_cap"], v["heldout_cap"])]
    for name, a, b in pairs:
        if a != b:
            det["9"].append(f"{name}: recounted {_short(a)}, drawn {_short(b)}")
    missed = standards.failed(rc, limits)
    if missed:
        det["9"].append(f"recounted values miss {missed}")
    checks[CHECKS[8]] = not det["9"]
    # 10
    wantu = rules["expected_ungrouped"]
    got_u = {s: {k_: n for k_, n in ungrouped[s].items() if n} for s in SETS}
    if any(got_u[s] != wantu.get(s, {}) for s in SETS):
        det["10"].append(f"ungrouped {got_u} != expected_ungrouped")
    checks[CHECKS[9]] = not det["10"]
    checks[CHECKS[10]] = not det["11"]
    summary = {"records": {s: dict(counts[s]) for s in SETS},
               "labels": {s: {f"{a}/{b}": n for (a, b), n
                              in sorted(labels[s].items())} for s in SETS},
               "background_in_groups_without_crops": bg_no_crops,
               "groups_per_stratum": {
                   f"{src}/{st}": {p: c.get(p, 0) for p in parts}
                   for (src, st), c in sorted(by_stratum.items())}}
    return checks, {k_: v_[:20] for k_, v_ in det.items() if v_}, summary


def _pairs(a, b):
    """Pairs from two iterators, None where one runs out first."""
    a, b = iter(a), iter(b)
    while True:
        x, y = next(a, None), next(b, None)
        if x is None and y is None:
            return
        yield x, y


def _short(x):
    if isinstance(x, (list, tuple)) and len(x) > 6:
        return f"{len(x)} items"
    if isinstance(x, dict):
        return {k: (round(float(v), 4) if isinstance(v, Fraction) else v)
                for k, v in x.items()}
    if isinstance(x, Fraction):
        return round(float(x), 4)
    return x


# --------------------------------------------------------------- the cut
def the_draw(inp, rules, limits, log=print):
    """-> (chosen draw or None, attempt log for writing)."""
    d, attempts = draw.real_draw(inp, rules, limits)
    for a in attempts:
        log(f"  attempt {a['attempt']} (seed {a['seed']}): "
            + ("meets every limit" if not a["failed"]
               else "misses " + ", ".join(a["failed"])))
    if d is not None:
        d["largest_k"] = limits["largest_k"]
        d["attempt"] = len(attempts) - 1
    return d, attempts


def cut(run, spec, provenance, log=print):
    """Draw, write and check the split. -> the split folder.
    Raises RecordError (writing <out>/split.failed.json) on refusal or if
    no draw meets the limits or any check fails."""
    t0 = time.time()
    rules = spec["rules"]
    limits = require_limits(spec)
    out = os.path.join(run["out"], "split")
    failed = out + ".failed.json"
    if os.path.exists(out):
        raise RecordError(f"{out} exists: a complete split is never written "
                          "into (a change after the draw is a new version)")
    part, again = out + ".part", out + ".again"
    for p in (part, again):
        if os.path.exists(p):
            shutil.rmtree(p)
    rec_dir = os.path.join(run["out"], "records")
    log("1. record list")
    inp = records.load_draw_input(rec_dir, rules, log)
    log(f"  {len(inp.species_groups):,} OzFish species, "
        f"{len(inp.eligible)} eligible genera")
    log(f"2. the draw (seed {rules['seed']}, at most "
        f"{rules['max_attempts']} attempts)")
    d, attempts = the_draw(inp, rules, limits, log)
    base = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "provenance": provenance, "spec_rules_sha256": rules_hash(spec),
            "spec_limits": limits, "attempts": attempts}
    if d is None:
        _fail(failed, dict(base, reason=f"no draw met every limit in "
                                        f"{len(attempts)} attempts"))
        raise RecordError(f"no draw met every limit in {len(attempts)} "
                          f"attempts (details in {failed})")
    log(f"3. writing ({len(attempts)} attempt(s); kept seed {d['seed']}) "
        f"[{time.time() - t0:,.0f}s]")
    os.makedirs(part)
    files = write_split(part, rec_dir, d, inp, rules, attempts)
    log(f"4. checks 1-11 on the files as written [{time.time() - t0:,.0f}s]")
    checks, det, summ = run_checks(part, rec_dir, rules, limits, d,
                                   inp.meta["records_manifest"])
    log(f"5. check 12: the whole draw again [{time.time() - t0:,.0f}s]")
    d2, att2 = the_draw(inp, rules, limits, log=lambda *a: None)
    os.makedirs(again)
    files2 = (write_split(again, rec_dir, d2, inp, rules, att2)
              if d2 is not None else {})
    shutil.rmtree(again)
    checks[CHECKS[11]] = files2 == files
    if not checks[CHECKS[11]]:
        det["12"] = [f"{n}: {files.get(n, '')[:12]} then "
                     f"{files2.get(n, '')[:12]}" for n in sorted(set(files)
                     | set(files2)) if files.get(n) != files2.get(n)]
    for name in CHECKS:
        log(f"  {'ok  ' if checks[name] else 'FAIL'}  {name}")
    rec_man = inp.meta["records_manifest"]
    manifest = dict(
        base,
        records_manifest_files=rec_man["files_sha256"],
        inputs={n: v.get("sha256") for n, v in rec_man.get("inputs", {}).items()},
        seed_used=d["seed"], attempt=d["attempt"],
        heldout_genera=sorted(d["genera"]),
        values=standards.as_json({k: v for k, v in d["values"].items()
                                  if k != "fixed_species"}),
        fixed_set_size={str(d["largest_k"]):
                        len(d["values"]["fixed_species"][d["largest_k"]]),
                        str(EXTRA_K): len(d["values"]["fixed_species"]
                                          .get(EXTRA_K, []))},
        division=draw.source_division(d, inp, rules["partitions"]),
        summary=summ, checks=checks, problems=det, files_sha256=files,
        python=platform.python_version(),
        elapsed_s=round(time.time() - t0, 1))
    if not all(checks.values()):
        shutil.rmtree(part)
        _fail(failed, manifest)
        raise RecordError("checks failed: " + ", ".join(
            k for k, v in checks.items() if not v)
            + f" (details in {failed})")
    with open(os.path.join(part, "split_manifest.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(_dumps(manifest))
    os.replace(part, out)
    if os.path.exists(failed):
        os.remove(failed)
    return out


def _fail(path, obj):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(_dumps(obj))
