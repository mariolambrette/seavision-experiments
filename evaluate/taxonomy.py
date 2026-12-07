"""The v3 taxonomy tree (schedule WP16; project doc "WP16 config decisions";
config experiments/v3_tree/).

One tree over every category of the collation, built from each category's
WoRMS `lineage`, never from its `name` (decisions 1-4):

  - its levels are the seven lineage ranks, under one root (Biota);
  - a lineage value ending "incertae sedis" is a container, not a taxon: it
    is removed and its rank counted as missing (Open Tree Taxonomy; Rees and
    Cranston, 2017, https://doi.org/10.3897/BDJ.5.e12581);
  - a rank missing above a category's finest present rank gets a node of
    its own for each child, named "[<rank> of <nearest present taxon
    below>]" and flagged as filled (Taxallnomy; Sakamoto and Ortega, 2021,
    https://doi.org/10.1186/s12859-021-04304-3);
  - a category sits at the node of its finest rank present: its own rank,
    or, for a category at another rank (subfamily, suborder ...), the finest
    rank its lineage holds;
  - a conflict (a node reached from two parents; a filled node reached with
    two reasons or removed placeholders; two categories of one rank at one
    node) stops the build, listed. Nothing is fixed silently.

  build()      the tree in memory, from the categories and the spec
  tables()     its files: nodes.csv, categories.csv, fault_a_report.csv
  v3_build()   inputs pinned -> build -> <out>.part -> checks T1-T8 on the
               files as written -> renamed to <out> only if all pass
  publish()    the published copy (experiments/v3_tree/published/)
  load()       a built tree read back (the search's tree route, WP25b; the
               winners' rank recall), checked against its manifest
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
import time
from collections import Counter, defaultdict

# What this code implements; the spec's `tree` section must equal it exactly
# (a value the code does not implement is refused, never ignored).
IMPLEMENTED = {
    "scope": "all_categories",
    "root": "Biota",
    "ranks": ["kingdom", "phylum", "class", "order", "family", "genus",
              "species"],
    "route_ranks": ["order", "family", "genus", "species"],
    "lineage_field": "lineage",
    "rank_field": "rank",
    "placeholder_suffix": "incertae sedis",
    "fill": "per_child",
    "node_id": "{rank}:{name}",
    "filled_name": "[{rank} of {below}]",
    "fill_reasons": ["placeholder", "gap"],
    "placement": "finest_rank_present",
    "on_conflict": "stop",
    "fault_a": "report",
}
CHECKS = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"]
NODE_COLUMNS = ["node_id", "rank", "name", "parent_id", "filled",
                "fill_reason", "removed_placeholder", "aphia_id"]
CATEGORY_COLUMNS = ["category_id", "name", "rank", "node_id", "node_rank"]
FAULT_A_COLUMNS = ["status", "lineage_rank", "name", "accepted_name",
                   "accepted_aphia", "n_categories", "n_crops", "node_id"]
AUDIT_COLUMNS = ["lineage_rank", "current_name", "accepted_name",
                 "accepted_aphia", "accepted_rank", "n_categories", "n_crops"]
GAP_COLUMNS = ["category_id", "name", "rank", "crops", "missing_ranks"]
ROOT_RANK = "root"
MANIFEST = "tree_manifest.json"
FILES = ["nodes.csv", "categories.csv", "fault_a_report.csv"]
EXPECTED_KEYS = ["categories", "nodes_by_rank", "filled_nodes",
                 "categories_by_node_rank", "categories_with_placeholder",
                 "gapped_categories", "placeholder_names", "fixed_species",
                 "ozfish_species", "fault_a_names"]
REPO_FILES = ["fixed_species", "audit_substitutions", "audit_unresolved",
              "audit_gaps"]
PINS = {"coco_main_sha256": "coco_main",
        "coco_fathomnet_sha256": "coco_fathomnet",
        "records_crops_sha256": "records_crops"}
HEX64 = re.compile(r"^[0-9A-F]{64}$")


class TreeError(Exception):
    pass


# ------------------------------------------------------------------- spec
def validate_spec(spec):
    """The spec against what this code implements. Raises TreeError."""
    if not isinstance(spec, dict):
        raise TreeError("spec is not a mapping")
    if spec.get("spec_format") != 1 or spec.get("version") != "v3":
        raise TreeError("spec_format must be 1 and version v3")
    want = {"spec_format", "version", "decided", "inputs", "tree",
            "expected", "checks", "outputs"}
    if set(spec) != want:
        raise TreeError(f"spec sections {sorted(spec)} != {sorted(want)}")
    if spec["tree"] != IMPLEMENTED:
        diff = sorted(k for k in set(spec["tree"]) | set(IMPLEMENTED)
                      if spec["tree"].get(k) != IMPLEMENTED.get(k))
        raise TreeError(f"tree rules not implemented as written: {diff}")
    if list(spec["checks"]) != CHECKS:
        raise TreeError(f"checks {list(spec['checks'])} != {CHECKS}")
    out = spec["outputs"]
    if (out.get("nodes", {}).get("columns") != NODE_COLUMNS
            or out.get("categories", {}).get("columns") != CATEGORY_COLUMNS
            or out.get("fault_a", {}).get("columns") != FAULT_A_COLUMNS
            or out.get("manifest") != MANIFEST
            or out.get("published") != ["nodes.csv", "categories.csv"]):
        raise TreeError("outputs differ from what this code writes")
    inp = spec["inputs"]
    for pin in PINS:
        if not HEX64.match(str(inp.get(pin, ""))):
            raise TreeError(f"inputs.{pin} is not a sha256")
    if sorted(inp.get("repo_files", {})) != sorted(REPO_FILES):
        raise TreeError(f"inputs.repo_files must be {REPO_FILES}")
    for k in REPO_FILES:
        f = inp["repo_files"][k]
        if (not isinstance(f.get("path"), str)
                or not HEX64.match(str(f.get("sha256_normalised", "")))):
            raise TreeError(f"inputs.repo_files.{k}: path and "
                            "sha256_normalised needed")
    exp = spec["expected"]
    if list(exp) != EXPECTED_KEYS:
        raise TreeError(f"expected keys {list(exp)} != {EXPECTED_KEYS}")
    if list(exp["nodes_by_rank"]) != [ROOT_RANK] + IMPLEMENTED["ranks"]:
        raise TreeError("expected.nodes_by_rank must list root and every rank")
    for r, reasons in exp["filled_nodes"].items():
        if r not in IMPLEMENTED["ranks"] or not set(reasons) <= set(
                IMPLEMENTED["fill_reasons"]):
            raise TreeError(f"expected.filled_nodes.{r} invalid")
    if sum(exp["categories_by_node_rank"].values()) != exp["categories"]:
        raise TreeError("expected.categories_by_node_rank must sum to "
                        "expected.categories")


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


def _csv(path, columns):
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames != columns:
            raise TreeError(f"{path}: columns {rd.fieldnames} != {columns}")
        return list(rd)


class Inputs:
    """Everything the tree reads, each file checked against its pin first."""

    def __init__(self, categories, ozfish_species, fixed_species, audit,
                 gaps, hashes):
        self.categories = categories        # id -> category dict
        self.ozfish_species = ozfish_species  # set of ids
        self.fixed_species = fixed_species  # list of ids
        self.audit = audit                  # {"substitution": rows, "unresolved": rows}
        self.gaps = gaps                    # set of ids (WP6a fault-B audit)
        self.hashes = hashes                # what was hashed, as read


def load_categories(paths):
    """id -> category, from the collation files' `categories` only. An id in
    two files must be the same category in both."""
    cats = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        for c in doc.get("categories", []):
            cid = int(c["id"])
            if cid in cats and cats[cid] != c:
                raise TreeError(f"category {cid} differs between the "
                                "collation files")
            cats.setdefault(cid, c)
        del doc
    return cats


def read_inputs(run, spec, root):
    """Pins first (T1), then the files. Raises TreeError on any mismatch."""
    inp = spec["inputs"]
    hashes = {}
    for pin, key in PINS.items():
        got = sha256_file(run[key])
        hashes[pin] = got
        if got != inp[pin]:
            raise TreeError(f"T1: {run[key]} sha256 {got} != pinned "
                            f"{inp[pin]}")
    for k in REPO_FILES:
        f = inp["repo_files"][k]
        got = sha256_normalised(os.path.join(root, f["path"]))
        hashes[f"repo_files.{k}"] = got
        if got != f["sha256_normalised"]:
            raise TreeError(f"T1: {f['path']} sha256 {got} != pinned "
                            f"{f['sha256_normalised']}")
    cats = load_categories([run["coco_main"], run["coco_fathomnet"]])
    oz = set()
    with gzip.open(run["records_crops"], "rt", encoding="utf-8",
                   newline="") as fh:
        for row in csv.DictReader(fh):
            if row["source"] == "ozfish" and row["species_id"]:
                oz.add(int(row["species_id"]))
    rf = inp["repo_files"]
    with open(os.path.join(root, rf["fixed_species"]["path"]),
              encoding="utf-8", newline="") as fh:
        fixed = [int(r["species_id"]) for r in csv.DictReader(fh)]
    audit = {"substitution": _csv(os.path.join(
                 root, rf["audit_substitutions"]["path"]), AUDIT_COLUMNS),
             "unresolved": _csv(os.path.join(
                 root, rf["audit_unresolved"]["path"]), AUDIT_COLUMNS)}
    gaps = {int(r["category_id"]) for r in _csv(
        os.path.join(root, rf["audit_gaps"]["path"]), GAP_COLUMNS)}
    return Inputs(cats, oz, fixed, audit, gaps, hashes)


# ------------------------------------------------------------------- tree
def clean_lineage(lineage, ranks):
    """rank -> trimmed value; empty values, missing keys and keys outside
    `ranks` are absent."""
    out = {}
    for r, v in (lineage or {}).items():
        if r in ranks and isinstance(v, str) and v.strip():
            out[r] = v.strip()
    return out


def is_placeholder(value, suffix):
    return value.strip().lower().endswith(suffix.lower())


class Tree:
    """nodes: node_id -> row dict (NODE_COLUMNS); placement: category id ->
    node_id; categories: category id -> (name, rank) as in the collation."""

    def __init__(self, nodes, placement, categories, ranks, root_id):
        self.nodes = nodes
        self.placement = placement
        self.categories = categories
        self.ranks = ranks
        self.root_id = root_id
        self.children = defaultdict(list)
        for nid, n in nodes.items():
            if n["parent_id"]:
                self.children[n["parent_id"]].append(nid)

    def path(self, node_id):
        """Root first, ending at node_id."""
        out, seen = [], set()
        while node_id:
            if node_id in seen or node_id not in self.nodes:
                raise TreeError(f"broken path at {node_id}")
            seen.add(node_id)
            out.append(node_id)
            node_id = self.nodes[node_id]["parent_id"]
        return out[::-1]

    def ancestor(self, node_id, rank):
        """The node at `rank` on node_id's path (itself included), or None."""
        for nid in self.path(node_id):
            if self.nodes[nid]["rank"] == rank:
                return nid
        return None

    def route(self, category_id, ranks=None):
        """rank -> node_id for a category, at each of `ranks` (default the
        whole lineage)."""
        node = self.placement[category_id]
        return {r: self.ancestor(node, r) for r in (ranks or self.ranks)}


def build(categories, spec):
    """-> Tree. Raises TreeError listing every conflict."""
    t = spec["tree"]
    ranks, suffix = t["ranks"], t["placeholder_suffix"]
    root_id = t["node_id"].format(rank=ROOT_RANK, name=t["root"])
    nodes = {root_id: {"node_id": root_id, "rank": ROOT_RANK,
                       "name": t["root"], "parent_id": "", "filled": 0,
                       "fill_reason": "", "removed_placeholder": "",
                       "aphia_id": ""}}
    placement, conflicts = {}, []
    for cid in sorted(categories):
        c = categories[cid]
        lin = clean_lineage(c.get(t["lineage_field"]), ranks)
        removed = {r: lin.pop(r) for r in list(lin)
                   if is_placeholder(lin[r], suffix)}
        present = [r for r in ranks if r in lin]
        if not present:
            conflicts.append(f"category {cid}: no rank in its lineage")
            continue
        finest = present[-1]
        parent = root_id
        for i, r in enumerate(ranks[:ranks.index(finest) + 1]):
            if r in lin:
                name, filled, reason, gone = lin[r], 0, "", ""
            else:
                below = next(lin[x] for x in ranks[i + 1:] if x in lin)
                name = t["filled_name"].format(rank=r, below=below)
                filled = 1
                reason = "placeholder" if r in removed else "gap"
                gone = removed.get(r, "")
            nid = t["node_id"].format(rank=r, name=name)
            node = nodes.get(nid)
            if node is None:
                nodes[nid] = {"node_id": nid, "rank": r, "name": name,
                              "parent_id": parent, "filled": filled,
                              "fill_reason": reason,
                              "removed_placeholder": gone, "aphia_id": ""}
            else:
                if node["parent_id"] != parent:
                    conflicts.append(f"{nid}: two parents, "
                                     f"{node['parent_id']} and {parent}")
                if (node["fill_reason"], node["removed_placeholder"]) != (
                        reason, gone):
                    conflicts.append(
                        f"{nid}: reached as ({node['fill_reason']!r}, "
                        f"{node['removed_placeholder']!r}) and ({reason!r}, "
                        f"{gone!r})")
            parent = nid
        placement[cid] = parent
        own = str(c.get(t["rank_field"]) or "").strip().lower()
        if own == finest:
            held = nodes[parent]["aphia_id"]
            if held not in ("", cid):
                conflicts.append(f"{parent}: categories {held} and {cid} "
                                 f"both at their own rank")
            else:
                nodes[parent]["aphia_id"] = cid
    if conflicts:
        raise TreeError(f"{len(conflicts)} conflict(s): "
                        + "; ".join(conflicts[:50]))
    cats = {cid: (str(c.get("name", "")), str(c.get(t["rank_field"], "")))
            for cid, c in categories.items()}
    return Tree(nodes, placement, cats, ranks, root_id)


# ------------------------------------------------------------------ files
def _csv_bytes(header, rows):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _rank_index(ranks, rank):
    return -1 if rank == ROOT_RANK else ranks.index(rank)


def tables(tree, audit):
    """-> {file name: bytes}. Deterministic: the same tree gives the same
    bytes."""
    ranks = tree.ranks
    nrows = [[n[c] for c in NODE_COLUMNS] for n in sorted(
        tree.nodes.values(),
        key=lambda n: (_rank_index(ranks, n["rank"]), n["node_id"]))]
    crows = []
    for cid in sorted(tree.placement):
        name, rank = tree.categories[cid]
        nid = tree.placement[cid]
        crows.append([cid, name, rank, nid, tree.nodes[nid]["rank"]])
    frows = []
    for status in ("substitution", "unresolved"):
        for a in audit[status]:
            nid = f"{a['lineage_rank']}:{a['current_name']}"
            frows.append([status, a["lineage_rank"], a["current_name"],
                          a["accepted_name"], a["accepted_aphia"],
                          a["n_categories"], a["n_crops"],
                          nid if nid in tree.nodes else ""])
    frows.sort(key=lambda r: (r[0], ranks.index(r[1]) if r[1] in ranks
                              else len(ranks), r[2]))
    return {"nodes.csv": _csv_bytes(NODE_COLUMNS, nrows),
            "categories.csv": _csv_bytes(CATEGORY_COLUMNS, crows),
            "fault_a_report.csv": _csv_bytes(FAULT_A_COLUMNS, frows)}


def _read_rows(folder, name, columns):
    return _csv(os.path.join(folder, name), columns)


# ----------------------------------------------------------------- checks
def run_checks(folder, inp, spec, root):
    """T1-T7 on the files as written in `folder` (T8 is v3_build's: a second
    build compared byte for byte). Each reads the files back by its own
    route, not the Tree object. -> (checks, problems, counts)."""
    t, exp = spec["tree"], spec["expected"]
    ranks, suffix = t["ranks"], t["placeholder_suffix"]
    nodes = {r["node_id"]: r for r in _read_rows(folder, "nodes.csv",
                                                 NODE_COLUMNS)}
    nrows = _read_rows(folder, "nodes.csv", NODE_COLUMNS)
    crows = _read_rows(folder, "categories.csv", CATEGORY_COLUMNS)
    frows = _read_rows(folder, "fault_a_report.csv", FAULT_A_COLUMNS)
    checks, problems = {}, defaultdict(list)

    # T1: inputs equal their pins (hashed again, as read now).
    t1 = []
    for pin, h in inp.hashes.items():
        want = (spec["inputs"][pin] if pin in PINS else
                spec["inputs"]["repo_files"][pin.split(".", 1)[1]]
                ["sha256_normalised"])
        if h != want:
            t1.append(pin)
    for k in REPO_FILES:
        f = spec["inputs"]["repo_files"][k]
        if sha256_normalised(os.path.join(root, f["path"])) != \
                f["sha256_normalised"]:
            t1.append(f"repo_files.{k} (now)")
    problems["T1"] = t1
    checks["T1"] = not t1

    # T3: one parent per node, the root none; every path runs through the
    # ranks in order, none missing.
    t3 = []
    if len(nrows) != len(nodes):
        t3.append("duplicate node ids")
    roots = [n for n in nodes.values() if n["rank"] == ROOT_RANK]
    if len(roots) != 1 or roots[0]["parent_id"] != "" or \
            roots[0]["name"] != t["root"]:
        t3.append("not exactly one root, without a parent, named as the spec")
    for nid, n in nodes.items():
        if n["rank"] == ROOT_RANK:
            continue
        if n["rank"] not in ranks:
            t3.append(f"{nid}: rank {n['rank']}")
            continue
        chain, cur, seen = [], nid, set()
        while cur and cur in nodes and cur not in seen:
            seen.add(cur)
            chain.append(nodes[cur]["rank"])
            cur = nodes[cur]["parent_id"]
        want = [ROOT_RANK] + ranks[:ranks.index(n["rank"]) + 1]
        if cur or chain[::-1] != want:
            t3.append(f"{nid}: path {chain[::-1]}")
        if nid != t["node_id"].format(rank=n["rank"], name=n["name"]):
            t3.append(f"{nid}: id is not rank:name")
    problems["T3"] = t3
    checks["T3"] = not t3

    # T2: every category placed exactly once, at its own rank where that is
    # a rank of the tree, else at its finest rank present; the node's name
    # is the lineage's value there.
    t2 = []
    ids = [int(r["category_id"]) for r in crows]
    if len(ids) != len(set(ids)) or set(ids) != set(inp.categories):
        t2.append("categories.csv ids != the collation's, once each")
    for r in crows:
        cid = int(r["category_id"])
        c = inp.categories.get(cid)
        n = nodes.get(r["node_id"])
        if c is None or n is None or n["rank"] != r["node_rank"]:
            t2.append(f"{cid}: unknown node or rank")
            continue
        lin = {k: v for k, v in clean_lineage(
            c.get(t["lineage_field"]), ranks).items()
            if not is_placeholder(v, suffix)}
        present = [k for k in ranks if k in lin]
        own = str(c.get(t["rank_field"]) or "").strip().lower()
        want = own if own in ranks else (present[-1] if present else None)
        if n["rank"] != want or lin.get(want) != n["name"] or n["filled"] \
                != "0":
            t2.append(f"{cid}: at {r['node_id']}, expected rank {want}")
        if own in ranks and n["aphia_id"] != str(cid):
            t2.append(f"{cid}: its node does not carry its AphiaID")
    problems["T2"] = t2
    checks["T2"] = not t2

    # T4: no name at two ranks among real nodes; no bracket in a real name;
    # filled names in the spec's form.
    t4, at = [], defaultdict(set)
    fill_re = re.compile(r"^\[(?P<rank>[a-z]+) of (?P<below>.+)\]$")
    for nid, n in nodes.items():
        if n["filled"] == "0":
            at[n["name"]].add(n["rank"])
            if "[" in n["name"] or "]" in n["name"]:
                t4.append(f"{nid}: bracket in a real name")
        else:
            m = fill_re.match(n["name"])
            if not m or m["rank"] != n["rank"]:
                t4.append(f"{nid}: filled name not in the spec's form")
    t4 += [f"{name}: at {sorted(r)}" for name, r in at.items() if len(r) > 1]
    problems["T4"] = t4
    checks["T4"] = not t4

    # T5: no placeholder left; every filled node has exactly one child, a
    # reason and, for a placeholder, the name removed.
    t5, kids = [], Counter(n["parent_id"] for n in nodes.values())
    for nid, n in nodes.items():
        if is_placeholder(n["name"], suffix):
            t5.append(f"{nid}: placeholder left")
        if n["filled"] == "1":
            if kids[nid] != 1:
                t5.append(f"{nid}: {kids[nid]} children")
            if n["fill_reason"] not in t["fill_reasons"]:
                t5.append(f"{nid}: reason {n['fill_reason']!r}")
            if (n["fill_reason"] == "placeholder") != bool(
                    n["removed_placeholder"]) or (
                    n["removed_placeholder"] and not is_placeholder(
                        n["removed_placeholder"], suffix)):
                t5.append(f"{nid}: removed placeholder "
                          f"{n['removed_placeholder']!r}")
        elif n["filled"] == "0":
            if n["fill_reason"] or n["removed_placeholder"]:
                t5.append(f"{nid}: real node with a fill reason")
        else:
            t5.append(f"{nid}: filled = {n['filled']!r}")
    problems["T5"] = t5
    checks["T5"] = not t5

    # Walking up the written files (T6, T7).
    placed = {int(r["category_id"]): r["node_id"] for r in crows}

    def up(nid, rank):
        seen = set()
        while nid in nodes and nid not in seen:
            seen.add(nid)
            if nodes[nid]["rank"] == rank:
                return nid
            nid = nodes[nid]["parent_id"]
        return None

    def under(nid, pred):
        seen = set()
        while nid in nodes and nid not in seen:
            seen.add(nid)
            if pred(nodes[nid]):
                return True
            nid = nodes[nid]["parent_id"]
        return False

    # T6: every OzFish and fixed species has an order, family and genus
    # node; counts as expected.
    t6 = []
    route = ("order", "family", "genus")
    for label, ids_ in (("OzFish", sorted(inp.ozfish_species)),
                        ("fixed", inp.fixed_species)):
        for cid in ids_:
            if cid not in placed or any(up(placed[cid], r) is None
                                        for r in route):
                t6.append(f"{label} species {cid}: no order, family or genus")
    fx = [c for c in inp.fixed_species if c in placed]
    fixed_counts = {"species": len(inp.fixed_species)}
    for r in route:
        fixed_counts[f"{r}_nodes"] = len({up(placed[c], r) for c in fx})
    on = {up(placed[c], "order") for c in inp.ozfish_species if c in placed}
    oz_counts = {"species": len(inp.ozfish_species), "order_nodes": len(on),
                 "filled_order_nodes": sum(1 for n in on
                                           if n and nodes[n]["filled"] == "1")}
    if fixed_counts != exp["fixed_species"]:
        t6.append(f"fixed species {fixed_counts}")
    if oz_counts != exp["ozfish_species"]:
        t6.append(f"OzFish species {oz_counts}")
    problems["T6"] = t6
    checks["T6"] = not t6

    # T7: counts recounted from the files; gapped categories equal the
    # WP6a audit's; categories with a placeholder recounted from the
    # collation as well.
    nbr = {ROOT_RANK: 0, **{r: 0 for r in ranks}}
    for n in nodes.values():
        nbr[n["rank"]] = nbr.get(n["rank"], 0) + 1
    filled = defaultdict(dict)
    for n in nodes.values():
        if n["filled"] == "1":
            d = filled[n["rank"]]
            d[n["fill_reason"]] = d.get(n["fill_reason"], 0) + 1
    cbr = dict(Counter(r["node_rank"] for r in crows))
    gapped = {cid for cid, nid in placed.items()
              if under(nid, lambda n: n["fill_reason"] == "gap")}
    with_ph_files = sum(1 for nid in placed.values()
                        if under(nid, lambda n: n["fill_reason"]
                                 == "placeholder"))
    with_ph_coco = sum(1 for c in inp.categories.values() if any(
        is_placeholder(v, suffix) for v in clean_lineage(
            c.get(t["lineage_field"]), ranks).values()))
    names = sorted({n["removed_placeholder"] for n in nodes.values()
                    if n["removed_placeholder"]})
    fa = dict(Counter(r["status"] for r in frows))
    counts = {
        "categories": len(crows), "nodes_by_rank": nbr,
        "filled_nodes": {r: dict(v) for r, v in filled.items()},
        "categories_by_node_rank": cbr,
        "categories_with_placeholder": with_ph_files,
        "gapped_categories": len(gapped), "placeholder_names": names,
        "fixed_species": fixed_counts, "ozfish_species": oz_counts,
        "fault_a_names": fa,
    }
    t7 = [k for k in EXPECTED_KEYS if counts[k] != exp[k]]
    if with_ph_coco != exp["categories_with_placeholder"]:
        t7.append(f"categories_with_placeholder in the collation "
                  f"{with_ph_coco}")
    if gapped != inp.gaps:
        t7.append(f"gapped categories != lineage_gaps.csv "
                  f"({sorted(gapped ^ inp.gaps)[:10]})")
    if any(not r["node_id"] or r["node_id"] not in nodes for r in frows):
        t7.append("a fault-A name with no node in the tree")
    problems["T7"] = t7
    checks["T7"] = not t7
    return checks, {k: v for k, v in problems.items() if v}, counts


# ------------------------------------------------------------------ build
def _dumps(obj):
    return json.dumps(obj, indent=2, sort_keys=True) + "\n"


def published_dir(root):
    return os.path.join(root, "experiments", "v3_tree", "published")


def v3_build(run, spec, provenance, root, log=print):
    """Build, write and check the v3 tree. -> the output folder.

    Written to <out>.part; T1-T7 on the files as written, T8 builds
    everything a second time and compares bytes. Only if all pass is the
    folder renamed to <out>; otherwise nothing is kept and the reasons go to
    <out>.failed.json. Raises TreeError on refusal or failure."""
    t0 = time.time()
    validate_spec(spec)
    out = os.path.normpath(run["out"])
    part, failed = out + ".part", out + ".failed.json"
    if os.path.exists(out):
        raise TreeError(f"{out} exists: a built tree is never written into "
                        "(a change is a new version)")
    pub = published_dir(root)
    if os.path.isdir(pub) and os.listdir(pub):
        raise TreeError(f"{pub} is not empty: published files are never "
                        "overwritten")
    if os.path.exists(part):
        shutil.rmtree(part)
    log("1. inputs (pinned)")
    inp = read_inputs(run, spec, root)
    log(f"  {len(inp.categories):,} categories; {len(inp.ozfish_species)} "
        f"OzFish species; {len(inp.fixed_species)} fixed species")
    log(f"2. tree [{time.time() - t0:,.0f}s]")
    tree = build(inp.categories, spec)
    files = tables(tree, inp.audit)
    os.makedirs(part)
    for name, data in files.items():
        with open(os.path.join(part, name), "wb") as fh:
            fh.write(data)
    log(f"3. checks on the files as written [{time.time() - t0:,.0f}s]")
    checks, problems, counts = run_checks(part, inp, spec, root)
    files2 = tables(build(inp.categories, spec), inp.audit)
    on_disk = {}
    for name in files:
        with open(os.path.join(part, name), "rb") as fh:
            on_disk[name] = fh.read()
    checks["T8"] = files2 == on_disk == files
    if not checks["T8"]:
        problems["T8"] = sorted(n for n in files if files2.get(n) !=
                                on_disk.get(n) or files[n] != on_disk.get(n))
    checks = {k: checks[k] for k in CHECKS}
    for k, ok in checks.items():
        log(f"  {'ok  ' if ok else 'FAIL'}  {k}  {spec['checks'][k]}")
    manifest = {
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "provenance": provenance,
        "spec_sha256": sha256_file(os.path.join(root, run["spec"])),
        "inputs_sha256": inp.hashes,
        "counts": counts,
        "checks": checks,
        "problems": {k: v[:20] for k, v in problems.items() if v},
        "files_sha256": {n: hashlib.sha256(b).hexdigest().upper()
                         for n, b in sorted(files.items())},
        "elapsed_s": round(time.time() - t0, 1),
    }
    if not all(checks.values()):
        shutil.rmtree(part)
        with open(failed, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(_dumps(manifest))
        raise TreeError("checks failed: " + ", ".join(
            k for k, v in checks.items() if not v) + f" (details in {failed})")
    with open(os.path.join(part, MANIFEST), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write(_dumps(manifest))
    os.replace(part, out)
    if os.path.exists(failed):
        os.remove(failed)
    return out


def _verified(folder):
    """The manifest, after checking every file against it and every check
    passed. Raises TreeError."""
    path = os.path.join(folder, MANIFEST)
    if not os.path.exists(path):
        raise TreeError(f"{folder}: no {MANIFEST} (not a complete tree)")
    with open(path, encoding="utf-8") as fh:
        man = json.load(fh)
    if set(man.get("checks", {})) != set(CHECKS) or not all(
            man["checks"].values()):
        raise TreeError(f"{folder}: its checks did not all pass")
    if sorted(man.get("files_sha256", {})) != sorted(FILES):
        raise TreeError(f"{folder}: manifest lists other files")
    for name, h in man["files_sha256"].items():
        if sha256_file(os.path.join(folder, name)) != h:
            raise TreeError(f"{folder}/{name} differs from its manifest")
    return man


def publish(out, root):
    """Copy nodes.csv and categories.csv from a complete tree into
    experiments/v3_tree/published/ (never onto a non-empty folder), then
    compare bytes. -> the published folder."""
    man = _verified(out)
    pub = published_dir(root)
    if os.path.isdir(pub) and os.listdir(pub):
        raise TreeError(f"{pub} is not empty: published files are never "
                        "overwritten")
    os.makedirs(pub, exist_ok=True)
    for name in ("nodes.csv", "categories.csv"):
        shutil.copyfile(os.path.join(out, name), os.path.join(pub, name))
        if sha256_file(os.path.join(pub, name)) != man["files_sha256"][name]:
            raise TreeError(f"published {name} differs from the built tree")
    return pub


def load(folder, spec):
    """A built tree read back -> Tree, after checking its files against its
    manifest. The search's tree route and the winners' rank recall read the
    tree through this, never by parsing the files themselves."""
    _verified(folder)
    t = spec["tree"]
    nodes = {}
    for r in _read_rows(folder, "nodes.csv", NODE_COLUMNS):
        r = dict(r)
        r["filled"] = int(r["filled"])
        r["aphia_id"] = int(r["aphia_id"]) if r["aphia_id"] else ""
        nodes[r["node_id"]] = r
    placement, cats = {}, {}
    for r in _read_rows(folder, "categories.csv", CATEGORY_COLUMNS):
        cid = int(r["category_id"])
        placement[cid] = r["node_id"]
        cats[cid] = (r["name"], r["rank"])
    root_id = t["node_id"].format(rank=ROOT_RANK, name=t["root"])
    return Tree(nodes, placement, cats, t["ranks"], root_id)
