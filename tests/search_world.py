"""The made-up world shared by the v3 search tests (schedule WP25; project
doc "WP25 config decisions", decisions 8 and 14): written in the real
layouts by the packages' own code, so the harness reads exactly what it
will read for real.

  records, split   69 species in four surveys, deployments of unequal
                   sizes, in WP22's columns; the fixed set by the split's
                   own counting function
  draws            made by WP23's own code (evaluate.draws.v3_build,
                   checks D1-D12)
  embeddings       one made-up backbone, `fake`, in WP24's layout. Planted:
                   species signal in one readout (cls@2) and one geometry
                   (square_m10) only; survey offsets that only centring
                   removes; noise along two directions that whitening
                   removes; the mirror view an independent look; CLAHE extra
                   noise. square_m00 is an exact copy of square_m10, and
                   distort of letterbox; built with copies=False (WP25b code
                   part 5, the end-to-end search) both are drawn on their
                   own instead, with no species signal, so no configuration
                   ties exactly with the planted one. The default world is
                   unchanged (its random draws come first).
  text             (the text part, 16 December 2026) `fake`'s text vectors, in
                   extract/text.py's layout, pinned in the world's search
                   spec. Planted: form `scientific` points along each
                   species' own direction in `final` (with the survey
                   offsets and the two noisy axes taken out), `common` is
                   half noise, `taxonomic_common` noise alone, so the best
                   zero-shot is `scientific` on square_m10 (or its copy).
                   The table is in descending AphiaID with five species the
                   world does not have, so rows must be matched by id.
  tree             (WP25b) a made-up collation shaped like the real one,
                   built into a tree by WP16's own code
                   (evaluate.taxonomy.v3_build, checks T1-T8), read by the
                   search only through evaluate.taxonomy.load(): two
                   placeholder orders (one written in mixed case with
                   spaces) dissolved into five filled order nodes; one-child
                   nodes at every level; genera of one and of several
                   species; a genus-rank and a subfamily category; a
                   FathomNet family with a genuine gap. TREE_SCHEME gives
                   each species' order, family and genus; HAND_TREE the
                   counts worked out from it by hand. The records' `genus`
                   column is the WP25a world's and plays no part: the tree
                   is built from the lineage (as WP16; 6 real OzFish species
                   differ the same way).

Moved here from tests/test_search_trial.py (WP25b code part 2) unchanged
but for the tree, so every search test shares one world.
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import json
import os

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys  # noqa: E402
sys.path.insert(0, ROOT)
from evaluate import draws as D  # noqa: E402
from evaluate import search as S  # noqa: E402
from evaluate import taxonomy as T  # noqa: E402
from splits import standards  # noqa: E402
from splits.spec import load_spec, load_yaml_strict, rules_hash  # noqa: E402


# ------------------------------------------------------------------ world
SURVEYS = ["A", "B", "E", "G"]
GEOS = {"letterbox": "crops", "distort": "crops", "square_m00": "square-m00",
        "square_m10": "square-m10"}
ARRAYS = ["cls@1", "patch_mean@1", "cls@2", "patch_mean@2", "final"]
OPTIONS = ["none-orig", "none-mirror", "clahe-orig", "clahe-mirror"]


def hx(s):
    return hashlib.sha256(s.encode()).hexdigest()


def _gz(path, header, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _plain(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _dump(obj, path):
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(obj, fh, sort_keys=False)


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _records(n_species, train_sizes=(20,)):
    """Records and split rows. Every tenth species is big enough for
    k = 100; deployments of unequal sizes; surveys in turn. train_sizes:
    each species' training deployments (WP25c's smoke tests give it enough
    to be usable at k = 50 there)."""
    recs, split, info, video = [], [], {}, 0
    for i in range(n_species):
        sp, genus = str(99_990 + i), f"Gen{i // 3}"   # 5 and 6 digits
        val = ([60, 50, 20, 12] if i % 10 == 0
               else [30 + i % 7, 22 + i % 5, 15, 12])
        for part, sizes in (("train", list(train_sizes)),
                            ("validation", val), ("test", list(val))):
            for n in sizes:
                video += 1
                vid, survey = f"V{video:06d}", SURVEYS[video % 4]
                for j in range(n):
                    key = f"ozfish-{hx(f'{vid}|{sp}|{j}')[:12]}"
                    pub = f"uid-{vid}-{j:03d}"
                    recs.append([key, "ozfish", vid, survey, sp, f"Sp {sp}",
                                 genus, pub])
                    split.append([key, "ozfish", part, vid, 0, part, pub])
                    info[key] = (i, survey)
    # a crop labelled only to genus: in the pool, never drawn
    recs.append(["ozfish-genusonly", "ozfish", "V000001", "A", "", "",
                 "Gen0", "uid-g"])
    split.append(["ozfish-genusonly", "ozfish", "validation", "V000001", 0,
                  "validation", "uid-g"])
    info["ozfish-genusonly"] = (None, "A")
    return recs, split, info


def _split_files(recs, split, rec_dir, split_dir):
    """The split's files as WP22 writes them; the fixed set from the split's
    own counting function. -> number of fixed species."""
    _gz(os.path.join(rec_dir, "records_crops.csv.gz"), D.RECORD_COLUMNS,
        recs)
    _gz(os.path.join(split_dir, "split_crops.csv.gz"), D.SPLIT_COLUMNS,
        split)
    split_spec = load_spec(os.path.join(ROOT, "experiments", "v3_split",
                                        "spec.yaml"))
    groups, part_of, genus_of = {}, {}, {}
    for _key, _src, vid, _s, sp, _n, gen, _p in recs:
        if sp:
            groups.setdefault(sp, {}).setdefault(vid, 0)
            groups[sp][vid] += 1
            genus_of[sp] = gen
    for row in split:
        part_of[row[3]] = row[5]
    r = split_spec["rules"]
    v = standards.measure(
        groups, genus_of, part_of, set(), partitions=r["partitions"],
        nominal_percent=r["sources"]["ozfish"]["shares_percent"],
        ks=[50, 100], q_min=10, unseen_k=20)
    fixed, k100 = v["fixed_species"][50], set(v["fixed_species"][100])
    _plain(os.path.join(split_dir, "fixed_species.csv"), D.FIXED_COLUMNS,
           [[sp, f"Sp {sp}", genus_of[sp], 0, int(sp in k100)]
            for sp in fixed])
    man = {"spec_rules_sha256": rules_hash(split_spec),
           "spec_limits": split_spec["limits"],
           "files_sha256": {n: D.sha256_file(os.path.join(split_dir, n))
                            for n in ("split_crops.csv.gz",
                                      "fixed_species.csv")},
           "records_manifest_files": {"records_crops.csv.gz": D.sha256_file(
               os.path.join(rec_dir, "records_crops.csv.gz"))},
           "checks": {"1": True, "13": True}, "heldout_genera": []}
    with open(os.path.join(split_dir, "split_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump(man, fh, indent=2, sort_keys=True)
    return len(fixed)


def _embeddings(keys, info, emb, n_species, d, rng, sig, off, big, own,
                view, clahe, copies=True):
    """One made-up backbone, `fake`, in WP24's layout (module docstring).
    copies=False: square_m00 and distort drawn on their own, no signal."""
    mu = rng.normal(size=(n_species, d))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)        # species centres
    offs = {s: off * rng.normal(size=d) for s in SURVEYS}
    u = np.linalg.qr(rng.normal(size=(d, 2)))[0].T         # two noisy axes
    n = len(keys)
    shared = (np.stack([offs[info[k][1]] for k in keys])
              + (big * rng.normal(size=(n, 2))) @ u
              + own * rng.normal(size=(n, d)))             # every view
    M = np.stack([mu[info[k][0]] if info[k][0] is not None
                  else np.zeros(d) for k in keys])
    strength = {"cls@2": sig, "final": 0.5 * sig, "cls@1": 0.0,
                "patch_mean@1": 0.0, "patch_mean@2": 0.0}
    arrays = {}
    for geo in ("square_m10", "letterbox", "distort", "square_m00"):
        for opt in OPTIONS:
            enh = opt.split("-")[0]
            for a in ARRAYS:
                if copies and geo == "square_m00":   # an exact copy
                    x = arrays[("square_m10", opt, a)]
                elif copies and geo == "distort":    # an exact copy
                    x = arrays[("letterbox", opt, a)]
                else:
                    s = strength[a] if geo == "square_m10" else 0.0
                    x = s * M + shared + view * rng.normal(size=(n, d))
                    if enh == "clahe":
                        x = x + clahe * rng.normal(size=(n, d))
                arrays[(geo, opt, a)] = x
            st = GEOS[geo]
            for t, sl in enumerate((slice(0, n // 2), slice(n // 2, n))):
                folder = os.path.join(emb, "fake", "16px", geo, opt, st,
                                      f"{st}-ozfish-{t:06d}")
                os.makedirs(folder)
                with open(os.path.join(folder, "keys.txt"), "w",
                          encoding="utf-8") as fh:
                    fh.write("\n".join(keys[sl]) + "\n")
                for a in ARRAYS:
                    np.save(os.path.join(folder, f"{a}.npy"),
                            arrays[(geo, opt, a)][sl].astype(np.float16))
                with open(os.path.join(folder, "done.json"), "w",
                          encoding="utf-8") as fh:
                    json.dump({"rows": len(keys[sl])}, fh)
    with open(os.path.join(emb, "verify_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"all_clean": True}, fh)
    return mu, np.stack(list(offs.values())), u


TEXT_FORMS = ["scientific", "common", "taxonomic_common"]
TEXT_SCALE = 20.0


def _text(folder, species, mu, offs, u, seed=1):
    """`fake`'s text vectors (module docstring). -> the manifest's sha256."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(np.concatenate([offs, u]).T)[0]
    own = mu - (mu @ basis) @ basis.T
    own /= np.linalg.norm(own, axis=1, keepdims=True)

    def unit(x):
        return x / np.linalg.norm(x, axis=-1, keepdims=True)
    n, d = mu.shape
    noise = [unit(rng.normal(size=(n, d))) for _ in range(2)]
    v = np.stack([own, unit(own + noise[0]), noise[1]], 1)
    ids = [int(s) for s in species] + [1000 + i for i in range(5)]
    v = np.concatenate([v, unit(rng.normal(size=(5, 3, d)))])
    order = np.argsort(ids)[::-1]
    os.makedirs(os.path.join(folder, "fake"))
    np.save(os.path.join(folder, "fake", "vectors.npy"),
            v[order].astype(np.float32))
    with open(os.path.join(folder, "fake", "done.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"backbone": "fake", "species_id": [ids[i] for i in order],
                   "text_forms": TEXT_FORMS, "shape": list(v.shape)}, fh)
    write_text_manifest(folder)
    return D.sha256_file(os.path.join(folder, "text_manifest.json"))


def write_text_manifest(folder, scale=TEXT_SCALE, passed=True):
    """text_manifest.json over the files as they are (extract/text.py's
    fields that the text step reads)."""
    f = os.path.join(folder, "fake")
    with open(os.path.join(folder, "text_manifest.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"version": "v3", "checks": {"V1": True, "V2": passed},
                   "text_forms": TEXT_FORMS, "backbones": {"fake": {
                       "vectors_sha256": D.sha256_file(os.path.join(
                           f, "vectors.npy")),
                       "done_sha256": D.sha256_file(os.path.join(
                           f, "done.json")),
                       "width": 16, "logit_scale": scale}}}, fh)


def build(tmp, n_species=69, d=16, seed=0, sig=1.0, off=1.5, big=3.0,
          own=0.25, view=0.45, clahe=0.45, copies=True, train_sizes=(20,)):
    """Write the world under tmp (the tree too). copies=False: no exact
    copies among the geometries (module docstring). train_sizes: each
    species' training deployments (_records). -> (run, repo root, fixed
    species)."""
    rng = np.random.default_rng(seed)
    rec_dir = os.path.join(tmp, "records")
    split_dir = os.path.join(tmp, "split")
    os.makedirs(rec_dir)
    os.makedirs(split_dir)
    recs, split, info = _records(n_species, train_sizes)
    n_fixed = _split_files(recs, split, rec_dir, split_dir)
    emb = os.path.join(tmp, "embeddings", "v3")
    planted = _embeddings([r[0] for r in recs], info, emb, n_species, d, rng,
                          sig, off, big, own, view, clahe, copies)
    text = os.path.join(tmp, "embeddings", "v3_text")
    text_sha = _text(text, [str(99_990 + i) for i in range(n_species)],
                     *planted)
    # the draws, by WP23's own code (checks D1-D12, or it stops)
    real = _load(os.path.join(ROOT, "experiments", "v3_draws", "spec.yaml"))
    run_d = {"spec": "experiments/v3_draws/spec.yaml", "records": rec_dir,
             "split": split_dir, "embeddings": emb,
             "out": os.path.join(tmp, "draws", "v3")}
    for p in D.INPUTS:
        real["inputs"][p] = D.sha256_file(D.input_path(run_d, p))
    D.v3_build(run_d, real, {"commit": "test"}, ROOT,
               log=lambda *a, **k: None)
    # a repository holding the three specs the search reads
    root = os.path.join(tmp, "repo")
    for name in ("v3_extract", "v3_draws", "v3_search"):
        os.makedirs(os.path.join(root, "experiments", name))
    _dump({"backbones": {"fake": {"size_label": "16px",
                                  "geometries": list(GEOS),
                                  "arrays": ARRAYS}}},
          os.path.join(root, "experiments", "v3_extract", "spec.yaml"))
    _dump(real, os.path.join(root, "experiments", "v3_draws", "spec.yaml"))
    taxa = _tree(tmp, root, rec_dir, split_dir)
    s = _load(os.path.join(ROOT, "experiments", "v3_search", "spec.yaml"))
    # the world's backbone is named a text backbone (16 December 2026), so
    # every search test also shows that text backbones are searched as any
    # other (the list must name extracted backbones)
    s["rules"]["text_backbones"] = ["fake"]
    run = {"spec": os.path.join(root, "experiments", "v3_search",
                                "spec.yaml"),
           "embeddings": emb, "draws": os.path.join(tmp, "draws", "v3"),
           "split": split_dir, "records": rec_dir, "text": text,
           "taxonomy": taxa,
           "out": os.path.join(tmp, "results", "v3_search"),
           "out_text": os.path.join(tmp, "results", "v3_search_text"),
           "device": "cpu"}
    for pin, (folder, name) in S.PINS.items():
        s["inputs"][pin] = D.sha256_file(os.path.join(run[folder], name))
    s["inputs"]["text_manifest_sha256"] = text_sha
    _dump(s, run["spec"])
    _dump(run, os.path.join(tmp, "run.yaml"))
    return run, root, n_fixed


def cfg_of(readout="cls@2", geometry="square_m10", enhancement="none",
           tta="mirror", centring="survey", scaling="whitening",
           rule=None, route="direct"):
    return {"backbone": "fake", "readout": readout, "geometry": geometry,
            "enhancement": enhancement, "tta": tta, "centring": centring,
            "scaling": scaling, "rule": rule or {"name": "prototype"},
            "route": route}


PLANTED = cfg_of()


# -------------------------------------------------------------------- tree
EP, OV = "Eupercaria incertae sedis", "  ovalentaria Incertae Sedis "
# (order value in the lineage, family, genus, species in it), in AphiaID
# order: species 99990 + i are dealt out in this order.
TREE_SCHEME = [
    (EP, "Fam01", "G01", 5), (EP, "Fam01", "G02", 4),
    (EP, "Fam01", "G03", 1), (EP, "Fam01", "G04", 1),
    (EP, "Fam02", "G05", 4),
    (EP, "Fam03", "G06", 1),
    (OV, "Fam04", "G07", 3), (OV, "Fam04", "G08", 2),
    ("Ord01", "Fam05", "G09", 3), ("Ord01", "Fam05", "G10", 1),
    ("Ord01", "Fam06", "G11", 2),
    ("Ord02", "Fam07", "G12", 6), ("Ord02", "Fam07", "G13", 4),
    ("Ord02", "Fam07", "G14", 1),
    ("Ord03", "Fam08", "G15", 2), ("Ord03", "Fam09", "G16", 1),
    ("Ord03", "Fam10", "G17", 3), ("Ord03", "Fam10", "G18", 2),
    ("Ord04", "Fam11", "G19", 1),
    ("Ord05", "Fam12", "G20", 4), ("Ord05", "Fam12", "G21", 4),
    ("Ord05", "Fam12", "G22", 3), ("Ord05", "Fam12", "G23", 1),
    ("Ord05", "Fam13", "G24", 2),
    (EP, "Fam14", "G25", 3), (EP, "Fam14", "G26", 2), (EP, "Fam14", "G27", 1),
    ("Ord06", "Fam15", "G28", 2),
]
FISH = {"kingdom": "Animalia", "phylum": "Chordata", "class": "Teleostei"}
# Worked out by hand from TREE_SCHEME and the three extra categories:
# 69 species + a genus (G01) + a subfamily (at Fam01) + a FathomNet family
# (Psammfam, no order: a genuine gap). Order-level nodes: 6 real orders and
# [order of Fam01], [order of Fam02], [order of Fam03], [order of Fam04],
# [order of Fam14] (placeholders dissolved): 11, plus [order of Psammfam].
# Species in placeholder orders: 11 + 4 + 1 + 5 + 6 = 27, with the genus
# and subfamily categories 29.
HAND_TREE = {
    "categories": 72,
    "nodes_by_rank": {"root": 1, "kingdom": 2, "phylum": 2, "class": 2,
                      "order": 12, "family": 16, "genus": 28,
                      "species": 69},
    "filled_nodes": {"order": {"placeholder": 5, "gap": 1}},
    "categories_by_node_rank": {"species": 69, "genus": 1, "family": 2},
    "categories_with_placeholder": 29,
    "gapped_categories": 1,
    "placeholder_names": ["Eupercaria incertae sedis",
                          "ovalentaria Incertae Sedis"],
    "fixed_species": {"species": 69, "order_nodes": 11, "family_nodes": 15,
                      "genus_nodes": 28},
    "ozfish_species": {"species": 69, "order_nodes": 11,
                       "filled_order_nodes": 5},
    "fault_a_names": {"unresolved": 1},
}


def scheme_paths():
    """Each species' route nodes by hand from TREE_SCHEME: (order-level
    node, family, genus, species) ids, in AphiaID order."""
    out = []
    i = 0
    for order, fam, gen, n in TREE_SCHEME:
        o = (f"order:[order of {fam}]" if "incertae" in order.lower()
             else f"order:{order}")
        for _ in range(n):
            out.append((o, f"family:{fam}", f"genus:{gen}",
                        f"species:{gen} s{i}"))
            i += 1
    return out


def _category(cid, name, rank, **lin):
    return {"id": cid, "name": name, "rank": rank, "aphia_id": cid,
            "lineage": lin}


def _tree(tmp, root, rec_dir, split_dir):
    """The made-up collation and WP16's files, then the tree built by WP16's
    own code. -> the built folder."""
    main, i = [], 0
    for order, fam, gen, n in TREE_SCHEME:
        for _ in range(n):
            main.append(_category(99_990 + i, f"{gen} s{i}", "Species",
                                  **FISH, order=order, family=fam,
                                  genus=gen, species=f"{gen} s{i}"))
            i += 1
    main.append(_category(200_001, "G01", "Genus", **FISH, order=EP,
                          family="Fam01", genus="G01"))
    main.append(_category(200_002, "Subfam01", "Subfamily", **FISH,
                          order=EP, family="Fam01"))
    fn = [_category(300_001, "Psammfam", "Family", kingdom="Chromista",
                    phylum="Foraminifera", **{"class": "Monothalamea"},
                    family="Psammfam")]
    coco = {"coco_main": os.path.join(tmp, "seavision.json"),
            "coco_fathomnet": os.path.join(tmp, "seavision_fathomnet.json")}
    for key, cats in (("coco_main", main), ("coco_fathomnet", fn)):
        with open(coco[key], "w", encoding="utf-8") as fh:
            json.dump({"categories": cats, "annotations": []}, fh)
    spec = copy.deepcopy(load_yaml_strict(os.path.join(
        ROOT, "experiments", "v3_tree", "spec.yaml")))
    rf = spec["inputs"]["repo_files"]
    os.makedirs(os.path.join(root, os.path.dirname(rf["fixed_species"]
                                                   ["path"])))
    with open(os.path.join(split_dir, "fixed_species.csv"), "rb") as fh:
        fixed = fh.read()
    texts = {"fixed_species": fixed,
             "audit_substitutions": _csv_bytes(T.AUDIT_COLUMNS, []),
             "audit_unresolved": _csv_bytes(T.AUDIT_COLUMNS, [
                 ["class", "Monothalamea", "", "", "", "1", "1054"]]),
             "audit_gaps": _csv_bytes(T.GAP_COLUMNS, [
                 [300_001, "Psammfam", "Family", 1054, "order"]])}
    for k, data in texts.items():
        with open(os.path.join(root, rf[k]["path"]), "wb") as fh:
            fh.write(data)
        rf[k]["sha256_normalised"] = T.sha256_normalised(
            os.path.join(root, rf[k]["path"]))
    run = {"spec": "experiments/v3_tree/spec.yaml", **coco,
           "records_crops": os.path.join(rec_dir, "records_crops.csv.gz"),
           "out": os.path.join(tmp, "taxonomy", "v3")}
    for pin, key in T.PINS.items():
        spec["inputs"][pin] = T.sha256_file(run[key])
    spec["expected"] = copy.deepcopy(HAND_TREE)
    os.makedirs(os.path.join(root, "experiments", "v3_tree"))
    _dump(spec, os.path.join(root, run["spec"]))
    spec = load_yaml_strict(os.path.join(root, run["spec"]))
    return T.v3_build(run, spec, {"commit": "test"}, root,
                      log=lambda *a, **k: None)


def _csv_bytes(header, rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows([header] + rows)
    return buf.getvalue().encode("utf-8")
