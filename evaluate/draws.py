"""Reference/query draws by deployment -- made once, saved, shared.

For each draw and each evaluable species, the species' deployments are
shuffled and taken in order into the reference side until it holds at least
`k_max` crops; every remaining deployment is the query side. If that leaves
fewer than `q_min` queries, the shuffle is redrawn (a recorded count). The
k = 1, 5, 20 references are nested: the first k of the reference crops in a
fixed shuffled order. So within a draw, comparing k compares more labels,
not different labels.

Draws depend only on the labels, a pool and a seed -- never on a backbone or
a readout -- and are written to a JSON file that every evaluation reads. All
readouts are therefore scored on exactly the same references and queries:
the comparison between them is paired, and later work packages can reuse the
very same draws.

Which species can take part at k is decided by `usable` / `usable_at` (WP22
decision 1, 2 December 2026): the one rule shared by the v3 split's checks
(WP22) and the v3 draws and fixed species set (WP23), so the two cannot
disagree. Units are crops; groups are deployments.

v3 (WP23, 3 December 2026; project doc "WP23 config decisions"): the same
fill rule, with three changes made through options so that WP8's draws keep
their meaning. `order="sha256"` puts deployments and reference crops in
sha256 order of public identifiers instead of a NumPy shuffle (decision 3);
`k_max` may differ per species (decision 1, the additional draws); and a
species that finds no division stops the run instead of being dropped
(decision 2). The v3 build (`v3_build`: three jobs, the files, the manifest)
is at the end; its checks D1-D12 are in `evaluate/check_draws.py`.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import shutil
import time
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


def _check_int(name, v, minimum):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {v!r}")
    return int(v)


def usable_at(counts, ks, *, q_min):
    """-> {k: bool} for each k in ks: whether a species can be scored at k.

    counts: the species' crops in each deployment (one positive integer per
    deployment; a deployment without the species is left out, not passed as
    0). Usable at k means the deployments can be divided so that some hold at
    least k crops (references) and the rest hold at least q_min (queries):
    references and queries never share a deployment.

    Exact: there must be a set of deployments whose crops sum to s with
    k <= s <= total - q_min. The reachable sums are found once as a bitset
    (bit s set <=> some set of deployments sums to exactly s), so every k is
    answered from one pass. This replaces the WP8 / lock_v1 approximation
    (total >= k + q_min and >= q_min outside the largest deployment), which
    passes deployments of 90, 9, 9 and 9 crops at k = 100 although no
    division exists: 90 + 9 = 99 is short, and 90 + 9 + 9 leaves 9 queries.
    """
    q_min = _check_int("q_min", q_min, 1)
    ks = [_check_int("k", k, 1) for k in ks]
    counts = [_check_int("count", c, 1) for c in counts]
    total = sum(counts)
    hi = total - q_min
    reach = 1
    for c in counts:
        reach |= reach << c
    out = {}
    for k in ks:
        out[k] = hi >= k and ((reach >> k) & ((1 << (hi - k + 1)) - 1)) != 0
    return out


def usable(counts, k, *, q_min):
    """True if a species with these crops per deployment is usable at k
    (see `usable_at`)."""
    return usable_at(counts, [k], q_min=q_min)[k]


def usable_species(species_deps, k, *, q_min):
    """species_deps: {species: {deployment: crops}} -> sorted list of the
    species usable at k."""
    return sorted(sp for sp, deps in species_deps.items()
                  if usable(deps.values(), k, q_min=q_min))


def _rng(seed, draw, species):
    h = int(hashlib.sha256(f"{seed}|{draw}|{species}".encode())
            .hexdigest()[:16], 16)
    return np.random.default_rng(h)


class DrawError(Exception):
    """A v3 draw refused or stopped: nothing is written."""


def sha256_hex(text):
    """Lowercase hex sha256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_order(items, prefix, ident=str):
    """`items` sorted by sha256(prefix + ident(item)) as lowercase hex; exact
    ties (never expected) by ident(item). Needs no random-number library, so
    the order is the same in any language or version (WP23 decision 3)."""
    return sorted(items, key=lambda x: (sha256_hex(prefix + ident(x)),
                                        ident(x)))


def _dep_id(dep):
    """A deployment's identifier in the sha256 order: the deployment itself,
    or the last element of a (source, deployment) pair (the OzFish video id
    in v3)."""
    return dep[-1] if isinstance(dep, tuple) else str(dep)


def _kmax(k_max, sp):
    return k_max[sp] if isinstance(k_max, dict) else k_max


def make_draws(labels, species_deps, n_draws, k_max, q_min, seed,
               max_tries=1000, *, order="numpy", job=None, crop_id=None):
    """-> {"draws": [ {species: {"ref": [keys], "query": [keys],
                                 "ref_deps": [...], "query_deps": [...]}} ],
           "redraws": int, "failed": [species...]}

    order="numpy" (default; WP8): deployments and reference crops shuffled by
    a NumPy generator seeded from sha256(seed|draw|species); a species with no
    division after `max_tries` shuffles is dropped and listed in "failed".

    order="sha256" (v3, WP23 decisions 2-3): attempt a orders the species'
    deployments by sha256("{seed}|{job}|{draw}|{species}|{a}|{deployment}")
    and the reference crops by sha256("{seed}|{job}|{draw}|{species}|refs|
    {crop}"), where deployment is `_dep_id` and crop is `crop_id[key]` (a
    public identifier). A species with no division after `max_tries`
    attempts raises DrawError: nothing is dropped. The result also holds
    "attempts": per draw, {species: the attempt accepted}.

    k_max: one integer, or {species: integer} (each species filled to its
    own k_max).
    """
    keys_by = defaultdict(list)                  # (species, dep) -> keys
    for r in labels:
        sp = r["species"]
        if sp in species_deps:
            keys_by[(sp, (r["source"], r["deployment"]))].append(r["key"])
    if order == "sha256":
        return _make_draws_sha256(keys_by, species_deps, n_draws, k_max,
                                  q_min, seed, max_tries, job, crop_id)
    if order != "numpy":
        raise ValueError(f"order must be 'numpy' or 'sha256', got {order!r}")
    draws, redraws, failed = [], 0, set()
    for d in range(n_draws):
        out = {}
        for sp in sorted(species_deps):
            deps = sorted(species_deps[sp])
            kx = _kmax(k_max, sp)
            rng = _rng(seed, d, sp)
            for _ in range(max_tries):
                order_ = [deps[i] for i in rng.permutation(len(deps))]
                ref_deps, n = [], 0
                for dep in order_:
                    if n >= kx:
                        break
                    ref_deps.append(dep)
                    n += species_deps[sp][dep]
                q_deps = [x for x in order_ if x not in ref_deps]
                nq = sum(species_deps[sp][x] for x in q_deps)
                if n >= kx and nq >= q_min:
                    break
                redraws += 1
            else:
                failed.add(sp)
                continue
            ref = sorted(k for dep in ref_deps for k in keys_by[(sp, dep)])
            ref = [ref[i] for i in rng.permutation(len(ref))]  # nested order
            query = sorted(k for dep in q_deps for k in keys_by[(sp, dep)])
            out[sp] = {"ref": ref, "query": query,
                       "ref_deps": ["|".join(x) for x in ref_deps],
                       "query_deps": ["|".join(x) for x in q_deps]}
        draws.append(out)
    return {"draws": draws, "redraws": redraws, "failed": sorted(failed)}


def _fill(order_, counts, kx):
    """Deployments taken in order until they hold >= kx crops.
    -> (reference deployments, query deployments, reference crops, queries)"""
    ref_deps, n = [], 0
    for dep in order_:
        if n >= kx:
            break
        ref_deps.append(dep)
        n += counts[dep]
    taken = set(ref_deps)
    q_deps = [x for x in order_ if x not in taken]
    return ref_deps, q_deps, n, sum(counts[x] for x in q_deps)


def _make_draws_sha256(keys_by, species_deps, n_draws, k_max, q_min, seed,
                       max_tries, job, crop_id):
    if not job or crop_id is None:
        raise ValueError("order='sha256' needs a job label and crop ids")
    q_min = _check_int("q_min", q_min, 1)
    draws, attempts, redraws = [], [], 0
    for d in range(n_draws):
        out, att = {}, {}
        for sp in sorted(species_deps):
            kx = _check_int("k_max", _kmax(k_max, sp), 1)
            counts = species_deps[sp]
            deps = sorted(counts)
            for a in range(max_tries):
                order_ = sha256_order(deps, f"{seed}|{job}|{d}|{sp}|{a}|",
                                      _dep_id)
                ref_deps, q_deps, n, nq = _fill(order_, counts, kx)
                if n >= kx and nq >= q_min:
                    break
                redraws += 1
            else:
                raise DrawError(f"{job}: draw {d}, species {sp}: no division "
                                f"in {max_tries} orders (k_max {kx}, "
                                f"q_min {q_min})")
            refs = [k for dep in ref_deps for k in keys_by[(sp, dep)]]
            ids = [crop_id[k] for k in refs]
            if len(set(ids)) != len(ids):
                raise DrawError(f"{job}: species {sp}: a crop id repeats")
            by_id = dict(zip(ids, refs))
            ref = [by_id[i] for i in sha256_order(
                ids, f"{seed}|{job}|{d}|{sp}|refs|")]
            query = sorted(k for dep in q_deps for k in keys_by[(sp, dep)])
            out[sp] = {"ref": ref, "query": query,
                       "ref_deps": ["|".join(x) for x in ref_deps],
                       "query_deps": ["|".join(x) for x in q_deps]}
            att[sp] = a
        draws.append(out)
        attempts.append(att)
    return {"draws": draws, "redraws": redraws, "failed": [],
            "attempts": attempts}


def check_draws(dr):
    """Deployment-disjointness, every draw and species. Raises on failure."""
    for d, draw in enumerate(dr["draws"]):
        for sp, s in draw.items():
            if set(s["ref_deps"]) & set(s["query_deps"]):
                raise AssertionError(f"draw {d} {sp}: a deployment is on "
                                     "both sides")
            if set(s["ref"]) & set(s["query"]):
                raise AssertionError(f"draw {d} {sp}: a key on both sides")
    return True


def save(dr, path, meta):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({**meta, **dr}, fh)


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# =========================================================================
# v3 (schedule WP23): the three jobs, their files and the manifest.
# Spec: experiments/v3_draws/spec.yaml; entry: experiments/v3_draws/make.py.
# =========================================================================

JOBS = ("main-validation", "main-test", "additional-test")
DRAW_COLUMNS = ["draw", "species_id", "role", "rank", "key", "public_id",
                "deployment"]
SPECIES_COLUMNS = ["species_id", "species_name", "genus", "heldout_genus",
                   "k_max", "in_k100_set", "deployments", "crops"]
RECORD_COLUMNS = ["key", "source", "group", "stratum", "species_id",
                  "species_name", "genus", "public_id"]
SPLIT_COLUMNS = ["key", "source", "split", "group", "heldout_genus",
                 "partition", "public_id"]
FIXED_COLUMNS = ["species_id", "species_name", "genus", "heldout_genus",
                 "in_k100_set"]
INPUTS = {                       # spec pin -> (run.yaml folder, file name)
    "records_crops_sha256": ("records", "records_crops.csv.gz"),
    "split_crops_sha256": ("split", "split_crops.csv.gz"),
    "fixed_species_sha256": ("split", "fixed_species.csv"),
    "split_manifest_sha256": ("split", "split_manifest.json"),
}
ORDER_DEPLOYMENTS = "sha256('{seed}|{job}|{draw}|{species}|{attempt}|{deployment}')"
ORDER_REFERENCES = "sha256('{seed}|{job}|{draw}|{species}|refs|{crop}')"
EXTRA_K = 100


def species_sort(ids):
    """Species ids (AphiaIDs as text) in numeric order, as the split's files."""
    return sorted(ids, key=lambda x: (len(x), x))


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest().upper()


def validate_v3_spec(spec):
    """The draws spec is internally consistent and asks only for what the
    code does. Raises DrawError."""
    def need(cond, msg):
        if not cond:
            raise DrawError(f"spec: {msg}")
    for top in ("spec_format", "version", "inputs", "source", "set",
                "species_from", "deployment_from", "crop_from",
                "partition_from", "q_min", "largest_k", "n_draws",
                "max_attempts", "seed", "order", "jobs", "species_by_k"):
        need(top in spec, f"no `{top}`")
    need(spec["spec_format"] == 1, "spec_format must be 1")
    for pin in INPUTS:
        v = str(spec["inputs"].get(pin, ""))
        need(len(v) == 64 and all(c in "0123456789ABCDEF" for c in v),
             f"inputs.{pin} must be 64 upper-case hex digits")
    need(bool(spec["inputs"].get("split_spec")), "no inputs.split_spec")
    need((spec["source"], spec["set"]) == ("ozfish", "crops"),
         "source and set must be ozfish, crops")
    need((spec["species_from"], spec["deployment_from"], spec["crop_from"],
          spec["partition_from"]) == ("species_id", "group", "public_id",
                                      "partition"),
         "the record fields must be species_id, group, public_id, partition")
    for name in ("q_min", "largest_k", "n_draws", "max_attempts", "seed"):
        _check_int(name, spec[name], 1)
    need(spec["order"] == {"deployments": ORDER_DEPLOYMENTS,
                           "references": ORDER_REFERENCES},
         "order must be the formulas the code implements")
    need(sorted(spec["jobs"]) == sorted(JOBS), f"jobs must be {JOBS}")
    for job in JOBS:
        j = spec["jobs"][job]
        ks = j.get("ks", [])
        need(ks and all(isinstance(k, int) and not isinstance(k, bool)
                        and k >= 1 for k in ks) and ks == sorted(set(ks)),
             f"{job}: ks must be increasing positive integers")
        need(j.get("partition") in ("validation", "test"),
             f"{job}: partition must be validation or test")
        if job.startswith("main-"):
            need(j.get("partition") == job.split("-", 1)[1],
                 f"{job}: partition must match the job name")
            need(j.get("species") == "fixed_set"
                 and j.get("k_max") == "largest_k",
                 f"{job}: species fixed_set, k_max largest_k")
            need(ks[-1] == spec["largest_k"],
                 f"{job}: the largest k must be largest_k")
        else:
            need(j.get("species") == "usable_in_partition"
                 and j.get("k_max") == "largest_usable",
                 f"{job}: species usable_in_partition, k_max largest_usable")
            need(EXTRA_K in ks, f"{job}: ks must include {EXTRA_K}")
    sbk = spec["species_by_k"]
    need(sbk.get("function") == "splits.standards.measure",
         "species_by_k.function must be splits.standards.measure")
    need(sbk.get("columns") == ["seed", "k", "validation", "test", "train",
                                "fixed_set", "fixed_set_no_heldout"],
         "species_by_k.columns must be the trial's")
    allks = {k for j in spec["jobs"].values() for k in j["ks"]}
    need(allks <= set(sbk.get("ks", [])),
         "species_by_k.ks must include every job's ks")
    return spec


@dataclass
class V3Input:
    """What the draws are built on, read once from the pinned inputs.

    recs:        {key: (species_id, deployment, public_id, partition)} for
                 OzFish crops-set records at species rank
    name_of, genus_of: {species_id: name / lineage genus}
    fixed:       the fixed species set, in fixed_species.csv's order
    k100:        the species with in_k100_set = 1
    heldout:     the held-out genera (the split manifest's)
    split_spec:  the split's spec (rules and limits)
    hashes:      {pin name: sha256 of the file read}
    """
    recs: dict
    name_of: dict
    genus_of: dict
    fixed: list
    k100: set
    heldout: set
    split_spec: dict
    hashes: dict = field(default_factory=dict)


def input_path(run, pin):
    folder, name = INPUTS[pin]
    return os.path.join(run[folder], name)


def _csv_rows(path, columns):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", newline="", encoding="utf-8") as fh:
        r = csv.reader(fh)
        head = next(r)
        if head != columns:
            raise DrawError(f"{path}: columns {head} != {columns}")
        yield from r


def v3_inputs(run, spec, root):
    """Read and check the pinned inputs. -> V3Input. Raises DrawError on a
    file whose sha256 differs from the spec, or a spec that disagrees with
    the split's (q_min, largest_k)."""
    from splits.spec import load_spec
    hashes = {}
    for pin in INPUTS:
        got = sha256_file(input_path(run, pin))
        if got != spec["inputs"][pin]:
            raise DrawError(f"{INPUTS[pin][1]}: sha256 {got[:12]}... is not "
                            f"the pinned {spec['inputs'][pin][:12]}...")
        hashes[pin] = got
    split_spec = load_spec(os.path.join(root, spec["inputs"]["split_spec"]))
    if spec["q_min"] != split_spec["rules"]["usable"]["q_min"]:
        raise DrawError("q_min differs from the split spec's")
    if spec["largest_k"] != split_spec["limits"]["largest_k"]:
        raise DrawError("largest_k differs from the split spec's")
    partition = {}
    for key, src, _split, _grp, _h, part, _pub in _csv_rows(
            input_path(run, "split_crops_sha256"), SPLIT_COLUMNS):
        if src == spec["source"]:
            partition[key] = part
    recs, name_of, genus_of = {}, {}, {}
    for key, src, grp, _st, sp, spn, gen, pub in _csv_rows(
            input_path(run, "records_crops_sha256"), RECORD_COLUMNS):
        if src != spec["source"] or not sp:
            continue
        if not grp or partition.get(key) not in ("train", "validation",
                                                  "test"):
            raise DrawError(f"{key}: no deployment or partition")
        recs[key] = (sp, grp, pub, partition[key])
        name_of[sp], genus_of[sp] = spn, gen
    fixed, k100 = [], set()
    for sp, _n, _g, _h, k in _csv_rows(input_path(run, "fixed_species_sha256"),
                                        FIXED_COLUMNS):
        fixed.append(sp)
        if k == "1":
            k100.add(sp)
    with open(input_path(run, "split_manifest_sha256"), encoding="utf-8") as fh:
        man = json.load(fh)
    return V3Input(recs=recs, name_of=name_of, genus_of=genus_of, fixed=fixed,
                   k100=k100, heldout=set(man["heldout_genera"]),
                   split_spec=split_spec, hashes=hashes)


def v3_pool(inp, partition, source="ozfish"):
    """-> (labels, species_deps, crop_id) for one partition, as make_draws
    takes them: deployments are (source, video id) pairs."""
    labels, deps, crop_id = [], defaultdict(lambda: defaultdict(int)), {}
    for key, (sp, grp, pub, part) in inp.recs.items():
        if part == partition:
            labels.append({"key": key, "species": sp, "source": source,
                           "deployment": grp})
            deps[sp][(source, grp)] += 1
            crop_id[key] = pub
    return labels, {sp: dict(d) for sp, d in deps.items()}, crop_id


def v3_jobs(inp, spec):
    """-> {job: {"species": [...], "k_max": {sp: k}, "deps": {...},
                 "result": make_draws output}} for the three jobs."""
    q_min = spec["q_min"]
    out = {}
    for job in JOBS:
        j = spec["jobs"][job]
        ks = j["ks"]
        labels, deps, crop_id = v3_pool(inp, j["partition"])
        if j["species"] == "fixed_set":
            species = list(inp.fixed)
            for sp in species:
                if sp not in deps or not usable(deps[sp].values(),
                                                spec["largest_k"], q_min=q_min):
                    raise DrawError(f"{job}: fixed species {sp} is not usable "
                                    f"at k = {spec['largest_k']} in "
                                    f"{j['partition']}")
            k_max = {sp: spec["largest_k"] for sp in species}
        else:
            k_max = {}
            for sp in deps:
                ok = usable_at(deps[sp].values(), ks, q_min=q_min)
                top = [k for k in ks if ok[k]]
                if top:
                    k_max[sp] = max(top)
            species = species_sort(k_max)
        sub = {sp: deps[sp] for sp in species}
        res = make_draws(labels, sub, spec["n_draws"], k_max, q_min,
                         spec["seed"], max_tries=spec["max_attempts"],
                         order="sha256", job=job, crop_id=crop_id)
        out[job] = {"species": species_sort(species), "k_max": k_max,
                    "deps": sub, "result": res, "crop_id": crop_id}
    return out


def v3_species_by_k(inp, spec):
    """The real split's species-by-k counts, by the trial's function and in
    its columns (decision 7). -> rows."""
    from splits import standards
    rules = inp.split_spec["rules"]
    groups = defaultdict(lambda: defaultdict(int))
    part_of = {}
    for _key, (sp, grp, _pub, part) in inp.recs.items():
        groups[sp][grp] += 1
        if part_of.setdefault(grp, part) != part:
            raise DrawError(f"deployment {grp} is in two partitions")
    ks = spec["species_by_k"]["ks"]
    v = standards.measure(
        {sp: dict(d) for sp, d in groups.items()}, inp.genus_of, part_of,
        inp.heldout, partitions=rules["partitions"],
        nominal_percent=rules["sources"]["ozfish"]["shares_percent"],
        ks=ks, q_min=rules["usable"]["q_min"],
        unseen_k=rules["standards"]["unseen_k"])
    return [[str(spec["seed"]), k, v["usable"]["validation"][k],
             v["usable"]["test"][k], v["usable"]["train"][k],
             v["fixed_set"][k], v["fixed_set_no_heldout"][k]] for k in ks]


def _csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _gz_bytes(data):
    raw = io.BytesIO()
    with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(data)
    return raw.getvalue()


def v3_tables(inp, spec, jobs, sbk_rows):
    """-> {relative path: bytes}: every output file but the manifest.
    Deterministic: the same draws give the same bytes."""
    files = {}
    n = spec["n_draws"]
    for job in JOBS:
        jb = jobs[job]
        res = jb["result"]
        rows = []
        for d in range(n):
            draw = res["draws"][d]
            for sp in jb["species"]:
                s = draw[sp]
                for r, key in enumerate(s["ref"][:jb["k_max"][sp]], 1):
                    rows.append([d, sp, "ref", r, key, jb["crop_id"][key],
                                 inp.recs[key][1]])
                for key in s["query"]:
                    rows.append([d, sp, "query", "", key, jb["crop_id"][key],
                                 inp.recs[key][1]])
        files[f"{job}/draws.csv.gz"] = _gz_bytes(_csv_bytes(DRAW_COLUMNS,
                                                            rows))
        srows = []
        for sp in jb["species"]:
            deps = jb["deps"][sp]
            srows.append([sp, inp.name_of.get(sp, ""), inp.genus_of.get(sp, ""),
                          int(inp.genus_of.get(sp) in inp.heldout),
                          jb["k_max"][sp], int(sp in inp.k100), len(deps),
                          sum(deps.values())]
                         + [res["attempts"][d][sp] for d in range(n)])
        files[f"{job}/species.csv"] = _csv_bytes(
            SPECIES_COLUMNS + [f"attempt_{d}" for d in range(n)], srows)
    files["species_by_k.csv"] = _csv_bytes(spec["species_by_k"]["columns"],
                                           sbk_rows)
    return files


def v3_counts(spec, jobs):
    """What the manifest says each job holds (D8 recounts it from the files)."""
    out = {}
    for job in JOBS:
        jb = jobs[job]
        draws = jb["result"]["draws"]
        out[job] = {
            "species": len(jb["species"]),
            "ref_rows": sum(min(len(dr[sp]["ref"]), jb["k_max"][sp])
                            for dr in draws for sp in jb["species"]),
            "query_rows": sum(len(dr[sp]["query"])
                              for dr in draws for sp in jb["species"]),
            "attempts_over_0": sum(1 for att in jb["result"]["attempts"]
                                   for a in att.values() if a > 0),
            "max_attempt": max((a for att in jb["result"]["attempts"]
                                for a in att.values()), default=0),
        }
    return out


def _write(folder, files):
    for rel, data in files.items():
        path = os.path.join(folder, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)


def _dumps(obj):
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def v3_build(run, spec, provenance, root, log=print):
    """Draw, write and check the v3 draws. -> the output folder.

    Written to <out>.part; checks D1-D9 and D11-D12 run on the files as
    written (evaluate.check_draws), D10 draws everything a second time and
    compares bytes. Only if all pass is the folder renamed to <out>;
    otherwise nothing is kept and the reasons go to <out>.failed.json.
    Raises DrawError on refusal or failure."""
    from evaluate import check_draws
    t0 = time.time()
    validate_v3_spec(spec)
    out = os.path.normpath(run["out"])
    part, failed = out + ".part", out + ".failed.json"
    if os.path.exists(out):
        raise DrawError(f"{out} exists: complete draws are never written into "
                        "(a change is a new version)")
    if os.path.exists(part):
        shutil.rmtree(part)
    log("1. inputs (pinned)")
    inp = v3_inputs(run, spec, root)
    log(f"  {len(inp.recs):,} OzFish species-level crops; fixed set "
        f"{len(inp.fixed)}, k = {EXTRA_K} set {len(inp.k100)}")
    log(f"2. draws ({spec['n_draws']} per job) [{time.time() - t0:,.0f}s]")
    jobs = v3_jobs(inp, spec)
    for job in JOBS:
        log(f"  {job}: {len(jobs[job]['species'])} species, "
            f"{jobs[job]['result']['redraws']} retried orders")
    sbk = v3_species_by_k(inp, spec)
    files = v3_tables(inp, spec, jobs, sbk)
    counts = v3_counts(spec, jobs)
    os.makedirs(part)
    _write(part, files)
    log(f"3. checks on the files as written [{time.time() - t0:,.0f}s]")
    checks, problems = check_draws.run_checks(part, run, spec, root, counts,
                                              log=log)
    log(f"4. D10: everything a second time [{time.time() - t0:,.0f}s]")
    files2 = v3_tables(inp, spec, v3_jobs(inp, spec), v3_species_by_k(inp, spec))
    on_disk = {}
    for rel in files:
        with open(os.path.join(part, *rel.split("/")), "rb") as fh:
            on_disk[rel] = fh.read()
    checks["D10_repeatable"] = files2 == on_disk == files
    if not checks["D10_repeatable"]:
        problems["D10_repeatable"] = sorted(
            rel for rel in set(files) | set(files2)
            if files.get(rel) != files2.get(rel)
            or files.get(rel) != on_disk.get(rel))
    checks = {name: checks[name] for name in check_draws.CHECKS}
    for name, ok in checks.items():
        log(f"  {'ok  ' if ok else 'FAIL'}  {name}")
    manifest = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": provenance,
        "spec_sha256": sha256_file(os.path.join(root, run["spec"])),
        "inputs_sha256": inp.hashes,
        "counts": counts,
        "fixed_set": len(inp.fixed), "k100_set": len(inp.k100),
        "checks": checks,
        "problems": {k: v[:20] for k, v in problems.items() if v},
        "files_sha256": {rel: hashlib.sha256(b).hexdigest().upper()
                         for rel, b in sorted(files.items())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    if not all(checks.values()):
        shutil.rmtree(part)
        with open(failed, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_dumps(manifest))
        raise DrawError("checks failed: " + ", ".join(
            k for k, v in checks.items() if not v) + f" (details in {failed})")
    with open(os.path.join(part, "draws_manifest.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(_dumps(manifest))
    os.replace(part, out)
    if os.path.exists(failed):
        os.remove(failed)
    return out
