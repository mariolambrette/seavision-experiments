"""Checks D1-D12 on the v3 draws as written (schedule WP23, decision 6).

A separate route from the code that drew them: the files are read back from
disk with their own readers, and the deployment and reference orders are
rebuilt here from public identifiers by a second implementation of the
formulas in spec.yaml (D7). Nothing is imported from the draw code except
`usable_at`, the rule shared with the split (WP22 decision 1), which D2
uses to recount the species.

    D1  inputs as pinned; q_min and largest_k equal the split spec's; the
        split manifest's rules hash, limits, file hashes and checks agree
    D2  main jobs hold exactly the fixed set; the additional job exactly the
        species usable in test, each k_max its largest usable k
    D3  every row is an OzFish crops-set record at species rank, of the
        stated species, in the job's partition, with its public id and
        deployment
    D4  no deployment and no crop on both sides, per draw and species
    D5  queries are every crop of the species in its query deployments, and
        at least q_min
    D6  ranks 1 .. k_max without gaps or repeats; references only from
        reference deployments; the reference side (every deployment of the
        species not giving queries) is the shortest run of the order
        reaching k_max
    D7  the order rebuilt here gives the attempt accepted (the first leaving
        at least q_min queries) and every reference crop in rank order
    D8  species.csv and the manifest's counts agree with draws.csv.gz
    D9  every key drawn is in the keys.txt files of every option folder of
        the embeddings (key lists only; no embedding is read)
    D10 (in evaluate.draws.v3_build) everything drawn twice is identical
    D11 the k = 100 set lies within the additional species, each with
        references to k = 100 in every draw
    D12 species_by_k.csv agrees with fixed_species.csv and with the
        additional job's k_max counts
"""
from __future__ import annotations

import csv
import glob
import gzip
import hashlib
import json
import os
from collections import defaultdict

from evaluate.draws import usable_at

CHECKS = ["D1_inputs", "D2_species_sets", "D3_rows", "D4_separation",
          "D5_queries_complete", "D6_references", "D7_orders_rebuilt",
          "D8_counts", "D9_keys_in_embeddings", "D10_repeatable",
          "D11_k100_readout", "D12_species_by_k"]
JOBS = ("main-validation", "main-test", "additional-test")
K100 = 100
PINS = {"records_crops_sha256": ("records", "records_crops.csv.gz"),
        "split_crops_sha256": ("split", "split_crops.csv.gz"),
        "fixed_species_sha256": ("split", "fixed_species.csv"),
        "split_manifest_sha256": ("split", "split_manifest.json")}


# ------------------------------------------------------------- readers
def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest().upper()


def _stream(path):
    """Rows as dicts, one at a time (the record list and the split file hold
    1.5 million rows each: never all in memory)."""
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def _dicts(path):
    return list(_stream(path))


def _hex(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ordered(items, prefix):
    """The second implementation of the sha256 order (spec.yaml `order`)."""
    return sorted(items, key=lambda x: (_hex(prefix + x), x))


def _shortest_run(order, counts, k):
    """Deployments of `order` taken until they hold >= k crops."""
    run, n = [], 0
    for dep in order:
        if n >= k:
            break
        run.append(dep)
        n += counts[dep]
    return run, n


class _World:
    """The inputs, read independently of the draw code."""

    def __init__(self, run, spec):
        part = {r["key"]: r["partition"]
                for r in _stream(os.path.join(run["split"],
                                              "split_crops.csv.gz"))
                if r["source"] == spec["source"]}
        self.rec = {}                  # key -> (species, deployment, pub, part)
        self.by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        for r in _stream(os.path.join(run["records"], "records_crops.csv.gz")):
            if r["source"] != spec["source"] or not r["species_id"]:
                continue
            p = part.get(r["key"], "")
            self.rec[r["key"]] = (r["species_id"], r["group"], r["public_id"], p)
            self.by[p][r["species_id"]][r["group"]].append(r["key"])
        fx = _dicts(os.path.join(run["split"], "fixed_species.csv"))
        self.fixed = [r["species_id"] for r in fx]
        self.k100 = {r["species_id"] for r in fx if r["in_k100_set"] == "1"}

    def counts(self, partition, sp):
        return {g: len(v) for g, v in self.by[partition][sp].items()}


def _int(v):
    """An integer field, or -1 if it is not one: malformed values are
    reported by the checks (D2, D3, D6), never allowed to stop them."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return -1


def _read_job(folder, job, n_draws):
    rows = _dicts(os.path.join(folder, job, "draws.csv.gz"))
    species = _dicts(os.path.join(folder, job, "species.csv"))
    grouped = defaultdict(lambda: {"ref": [], "query": []})
    for r in rows:
        side = grouped[(_int(r["draw"]), r["species_id"])]
        side.setdefault(r["role"], []).append(r)
    return rows, species, grouped


# -------------------------------------------------------------- checks
def run_checks(folder, run, spec, root, counts, log=print):
    """-> ({check: passed}, {check: [problems]}). D10 is set by the caller
    (it needs the draw code); here it is left True."""
    prob = defaultdict(list)
    seed, n, q_min, kmain = (spec["seed"], spec["n_draws"], spec["q_min"],
                             spec["largest_k"])

    # D1 -------------------------------------------------------------
    import yaml
    with open(os.path.join(root, spec["inputs"]["split_spec"]),
              encoding="utf-8") as fh:
        sspec = yaml.safe_load(fh)
    got = {}
    for pin, (where, name) in PINS.items():
        got[pin] = _sha(os.path.join(run[where], name))
        if got[pin] != str(spec["inputs"][pin]).upper():
            prob["D1_inputs"].append(f"{name} is not as pinned")
    if q_min != sspec["rules"]["usable"]["q_min"]:
        prob["D1_inputs"].append("q_min differs from the split spec")
    if kmain != sspec["limits"]["largest_k"]:
        prob["D1_inputs"].append("largest_k differs from the split spec")
    with open(os.path.join(run["split"], "split_manifest.json"),
              encoding="utf-8") as fh:
        sman = json.load(fh)
    rules_hash = hashlib.sha256(json.dumps(
        sspec["rules"], sort_keys=True, separators=(",", ":"),
        ensure_ascii=True).encode("ascii")).hexdigest()
    if sman.get("spec_rules_sha256") != rules_hash:
        prob["D1_inputs"].append("the split manifest's rules hash is not the "
                                 "split spec's")
    if sman.get("spec_limits") != sspec["limits"]:
        prob["D1_inputs"].append("the split manifest's limits are not the "
                                 "split spec's")
    mfiles = {k: str(v).upper() for k, v in sman.get("files_sha256", {}).items()}
    for pin, name in (("split_crops_sha256", "split_crops.csv.gz"),
                      ("fixed_species_sha256", "fixed_species.csv")):
        if mfiles.get(name) != got[pin]:
            prob["D1_inputs"].append(f"the split manifest records another "
                                     f"{name}")
    rfiles = {k: str(v).upper()
              for k, v in sman.get("records_manifest_files", {}).items()}
    if rfiles.get("records_crops.csv.gz") != got["records_crops_sha256"]:
        prob["D1_inputs"].append("the split manifest records another "
                                 "records_crops.csv.gz")
    if not sman.get("checks") or not all(sman["checks"].values()):
        prob["D1_inputs"].append("the split manifest's checks did not all pass")

    w = _World(run, spec)
    kmax_of, species_of = {}, {}
    recount = {}
    for job in JOBS:
        j = spec["jobs"][job]
        p, ks = j["partition"], j["ks"]
        rows, sp_rows, grouped = _read_job(folder, job, n)
        listed = [r["species_id"] for r in sp_rows]
        kmax = {r["species_id"]: _int(r["k_max"]) for r in sp_rows}
        kmax_of[job], species_of[job] = kmax, listed

        # D2 ---------------------------------------------------------
        if j["species"] == "fixed_set":
            want = {sp: kmain for sp in w.fixed}
        else:
            want = {}
            for sp in w.by[p]:
                ok = usable_at(w.counts(p, sp).values(), ks, q_min=q_min)
                top = [k for k in ks if ok[k]]
                if top:
                    want[sp] = max(top)
        if set(listed) != set(want) or len(listed) != len(set(listed)):
            prob["D2_species_sets"].append(
                f"{job}: {len(set(listed) - set(want))} species too many, "
                f"{len(set(want) - set(listed))} missing")
        for sp in set(listed) & set(want):
            if kmax[sp] != want[sp]:
                prob["D2_species_sets"].append(f"{job} {sp}: k_max {kmax[sp]}"
                                               f", should be {want[sp]}")
        drawn = {sp for (_d, sp) in grouped}
        if drawn != set(listed):
            prob["D2_species_sets"].append(f"{job}: species in draws.csv.gz "
                                           "differ from species.csv")
        for d in range(n):
            if {sp for (dd, sp) in grouped if dd == d} != set(listed):
                prob["D2_species_sets"].append(f"{job}: draw {d} does not "
                                               "hold every species")
        if {_int(r["draw"]) for r in rows} - set(range(n)):
            prob["D2_species_sets"].append(f"{job}: a draw outside 0..{n - 1}")

        # D3 ---------------------------------------------------------
        for r in rows:
            rec = w.rec.get(r["key"])
            if rec is None:
                prob["D3_rows"].append(f"{job}: {r['key']} is not an OzFish "
                                       "species-level crop")
            elif rec != (r["species_id"], r["deployment"], r["public_id"], p):
                prob["D3_rows"].append(f"{job}: {r['key']} is "
                                       f"{rec}, row says {r['species_id']}, "
                                       f"{r['deployment']}, {r['public_id']}, "
                                       f"{p}")
            if r["role"] not in ("ref", "query"):
                prob["D3_rows"].append(f"{job}: role {r['role']!r}")

        sp_attempt = {r["species_id"]: [_int(r.get(f"attempt_{d}"))
                                        for d in range(n)] for r in sp_rows}
        for (d, sp), side in grouped.items():
            if not 0 <= d < n:                 # reported by D2
                continue
            tag = f"{job} draw {d} {sp}"
            refs, queries = side["ref"], side["query"]
            counts_sp = w.counts(p, sp)
            deps = sorted(counts_sp)
            kx = kmax.get(sp, 0)
            # D4 -----------------------------------------------------
            rd, qd = {r["deployment"] for r in refs}, {r["deployment"]
                                                        for r in queries}
            if rd & qd:
                prob["D4_separation"].append(f"{tag}: a deployment on both "
                                             "sides")
            if {r["key"] for r in refs} & {r["key"] for r in queries}:
                prob["D4_separation"].append(f"{tag}: a crop on both sides")
            # the division the order gives, at the attempt recorded
            att = sp_attempt.get(sp, [None] * n)[d]
            if att is None or att < 0 or kx < 1:
                prob["D7_orders_rebuilt"].append(f"{tag}: no attempt or k_max")
                continue
            order = _ordered(deps, f"{seed}|{job}|{d}|{sp}|{att}|")
            run_, nref = _shortest_run(order, counts_sp, kx)
            q_exp = [g for g in order if g not in set(run_)]
            # D5 -----------------------------------------------------
            want_q = sorted(k for g in q_exp for k in w.by[p][sp][g])
            if sorted(r["key"] for r in queries) != want_q:
                prob["D5_queries_complete"].append(
                    f"{tag}: queries are not every crop of the query "
                    "deployments")
            if len(queries) < q_min:
                prob["D5_queries_complete"].append(f"{tag}: {len(queries)} "
                                                   f"queries < {q_min}")
            # D6 -----------------------------------------------------
            ranks = sorted(_int(r["rank"]) for r in refs)
            if ranks != list(range(1, kx + 1)):
                prob["D6_references"].append(f"{tag}: ranks are not 1..{kx}")
            if not rd <= set(run_):
                prob["D6_references"].append(f"{tag}: a reference from "
                                             "outside the reference side")
            ref_side = set(deps) - qd
            if ref_side != set(run_) or nref < kx:
                prob["D6_references"].append(
                    f"{tag}: the reference side is not the shortest run of "
                    f"the order reaching {kx}")
            # D7 -----------------------------------------------------
            first = None
            for a in range(spec["max_attempts"]):
                o = _ordered(deps, f"{seed}|{job}|{d}|{sp}|{a}|")
                r_, nr = _shortest_run(o, counts_sp, kx)
                nq = sum(counts_sp[g] for g in o if g not in set(r_))
                if nr >= kx and nq >= q_min:
                    first = a
                    break
            if first != att:
                prob["D7_orders_rebuilt"].append(f"{tag}: attempt {att} "
                                                 f"recorded, {first} rebuilt")
            pubs = [w.rec[k][2] for g in run_ for k in w.by[p][sp][g]]
            want_refs = _ordered(pubs, f"{seed}|{job}|{d}|{sp}|refs|")[:kx]
            got_refs = [r["public_id"] for r in sorted(
                refs, key=lambda r: _int(r["rank"]))]
            if got_refs != want_refs:
                prob["D7_orders_rebuilt"].append(f"{tag}: reference order "
                                                 "differs")

        # D8 ---------------------------------------------------------
        for r in sp_rows:
            sp = r["species_id"]
            c = w.counts(p, sp)
            if (_int(r["deployments"]), _int(r["crops"])) != (len(c),
                                                              sum(c.values())):
                prob["D8_counts"].append(f"{job} {sp}: deployments or crops "
                                         "differ from the record list")
        recount[job] = {"species": len(sp_rows),
                        "ref_rows": sum(r["role"] == "ref" for r in rows),
                        "query_rows": sum(r["role"] == "query" for r in rows)}
        for k, v in recount[job].items():
            if counts.get(job, {}).get(k) != v:
                prob["D8_counts"].append(f"{job}: manifest {k} "
                                         f"{counts.get(job, {}).get(k)}, "
                                         f"files {v}")
        allatt = [a for v in sp_attempt.values() for a in v]
        if counts.get(job, {}).get("max_attempt") != max(allatt, default=0):
            prob["D8_counts"].append(f"{job}: manifest max_attempt differs")
        if counts.get(job, {}).get("attempts_over_0") != sum(a > 0
                                                            for a in allatt):
            prob["D8_counts"].append(f"{job}: manifest attempts_over_0 "
                                     "differs")

    # D9 ---------------------------------------------------------------
    keys = {r for job in JOBS
            for r in (x["key"] for x in _stream(os.path.join(folder, job,
                                                             "draws.csv.gz")))}
    files = glob.glob(os.path.join(run["embeddings"], "*", "*", "*", "*", "*",
                                   "*", "keys.txt"))
    option = defaultdict(list)       # backbone/size/geometry/option -> files
    for f in files:
        option[tuple(os.path.normpath(f).split(os.sep)[-7:-3])].append(f)
    if not option:
        prob["D9_keys_in_embeddings"].append("no option folders found")
    for opt in sorted(option):       # one folder's keys in memory at a time
        miss = set(keys)
        for f in option[opt]:
            with open(f, encoding="utf-8") as fh:
                miss.difference_update(ln.strip() for ln in fh)
        if miss:
            prob["D9_keys_in_embeddings"].append(
                f"{'/'.join(opt)}: {len(miss)} keys missing, e.g. "
                f"{sorted(miss)[:2]}")
    log(f"  D9: {len(keys):,} keys against {len(option)} option folders")

    # D11 --------------------------------------------------------------
    add = "additional-test"
    _rows, _sp, grouped = _read_job(folder, add, n)
    for sp in sorted(w.k100):
        if kmax_of[add].get(sp) != K100:
            prob["D11_k100_readout"].append(f"{sp}: not in the additional job "
                                            f"with k_max {K100}")
            continue
        for d in range(n):
            ranks = {_int(r["rank"]) for r in grouped[(d, sp)]["ref"]}
            if K100 not in ranks:
                prob["D11_k100_readout"].append(f"draw {d} {sp}: no reference "
                                                f"at rank {K100}")

    # D12 --------------------------------------------------------------
    sbk_path = os.path.join(folder, "species_by_k.csv")
    with open(sbk_path, newline="", encoding="utf-8") as fh:
        head = next(csv.reader(fh))
    sbk = {_int(r["k"]): r for r in _dicts(sbk_path)}
    if head != spec["species_by_k"]["columns"]:
        prob["D12_species_by_k"].append("columns are not the trial's")
    if sorted(sbk) != sorted(spec["species_by_k"]["ks"]):
        prob["D12_species_by_k"].append("ks are not the spec's grid")
    if any(r["seed"] != str(seed) for r in sbk.values()):
        prob["D12_species_by_k"].append("seed column is not the spec's seed")
    try:
        if _int(sbk[kmain]["fixed_set"]) != len(w.fixed):
            prob["D12_species_by_k"].append(f"fixed_set at {kmain} is not "
                                            f"{len(w.fixed)}")
        if _int(sbk[K100]["fixed_set"]) != len(w.k100):
            prob["D12_species_by_k"].append(f"fixed_set at {K100} is not "
                                            f"{len(w.k100)}")
        for k in spec["jobs"][add]["ks"]:
            m = sum(1 for v in kmax_of[add].values() if v >= k)
            if _int(sbk[k]["test"]) != m:
                prob["D12_species_by_k"].append(f"test at {k}: "
                                                f"{sbk[k]['test']}, additional "
                                                f"job {m}")
    except KeyError as e:
        prob["D12_species_by_k"].append(f"no row for k = {e}")

    checks = {c: not prob.get(c) for c in CHECKS}
    checks["D10_repeatable"] = True
    return checks, dict(prob)
