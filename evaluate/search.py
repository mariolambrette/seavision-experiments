"""The v3 search harness core (schedule WP25, code part 5; project doc
"WP25 config decisions"; experiments/v3_search/spec.yaml).

  spec           the search spec, checked against what this code implements
                 and against the extraction and draws specs it names
  configuration  one configuration checked, written as canonical JSON, and
                 identified by the sha256 of that JSON (decision 7b)
  inputs         the pinned files checked; one job's draws and the pool of
                 its partition (every OzFish crop, for centring, whitening
                 and label propagation)
  trial          one configuration scored on every draw and k, direct route
                 (decisions 1, 3, 4, 5)
  record         one JSON file per trial, <backbone>/trials/<trial>_<config
                 id>.json, written as .part then renamed; trials_index.csv;
                 the winner and its ties, computed from the JSON files
                 (decisions 6, 7c; layout in experiments/v3_search/README.md)

Refused for now (project doc, 7 December 2026): configurations that need
text (zero-shot, the blend) until the text extraction exists and the spec's
text_manifest_sha256 is set; the tree route until WP25b (spec: PENDING).

A configuration (decision 7b):

  {"backbone": "clip_laion2b", "readout": "final", "geometry": "square_m10",
   "enhancement": "none", "tta": "none", "centring": "none",
   "scaling": "none", "rule": {"name": "prototype"}, "route": "direct"}

with the rule's own settings in "rule": probe {"C"}, mlp {"width_fraction",
"alpha"}, knn {"T"}, labelprop {"K"} (floats, except K). Exactly these
fields, each value from the spec, each of its type: 1 and 1.0 cannot both
name a setting, so one configuration has one id.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import time
from collections import defaultdict

import numpy as np

from evaluate import classify, metrics, processing
from evaluate.draws import DRAW_COLUMNS, SPECIES_COLUMNS, _csv_rows, \
    sha256_file, species_sort
from evaluate.wp9_store import Store


class SearchError(Exception):
    pass


# ------------------------------------------------- what this code implements
# The spec's sections must equal these exactly: a value the code does not
# implement stops the run (as WP23's spec check). Lists of choices (C, T,
# alpha, ...) are read from the spec; the rest is how the code works.
IMPLEMENTED = {
    "rules": {
        "prototype": {"distance": "squared_euclidean_to_class_mean"},
        "lda": {"implementation": "sklearn_LinearDiscriminantAnalysis",
                "solver": "lsqr", "shrinkage": "auto", "priors": "equal",
                "at_k1": "prototype"},
        "probe": {"form": "sklearn_l2", "C": [0.1, 1.0, 10.0],
                  "solver": "lbfgs", "max_iter": 1000, "tol": 0.0001},
        "mlp": {"base_probe_C": 1.0, "width_fraction": [0.25, 1.0],
                "activation": "relu", "output_layer_start": "zero",
                "alpha": [1e-05, 0.0001, 0.001], "optimiser": "adam",
                "learning_rate": 0.001, "batch": "min_200_n",
                "max_passes": 200, "tol": 0.0001, "n_iter_no_change": 10,
                "first_layer_init": "glorot_uniform"},
        "knn": {"neighbours": 20, "vote_weight": "exp_cos_over_T",
                "T": [0.007, 0.07, 0.7]},
        "labelprop": {"nodes": "partition_crops", "K": [10, 30, 100],
                      "gamma": 3, "alpha": 0.99,
                      "solver": "conjugate_gradient", "iterations": 20,
                      "normalisation": "symmetric"},
        "zeroshot": {"forms": ["scientific", "common", "taxonomic_common"],
                     "scale": "model_logit_scale", "processing": "none"},
        "ties": ["prototype", "lowest_aphia_id"],
    },
    "processing": {
        "order": ["l2", "average_views", "centre", "whiten", "l2"],
        "average_views": "equal_weights",
        "centring": {"options": ["none", "survey"], "pool": "partition_crops"},
        "scaling": {"options": ["none", "whitening"],
                    "estimator": "ledoit_wolf", "form": "zca",
                    "pool": "partition_crops"},
        "text_side": "final_views_averaged_l2_only"},
    "ties": {"score": "balanced_area", "n_draws": 10, "sd_ddof": 1,
             "threshold_se": 2.0, "identical_is_tied": True,
             "winner": "highest_mean_area", "equal_means": "earliest_trial",
             "compared": "all_distinct_configurations_of_the_backbone"},
    "seeds": {"seed": 12345, "mlp": "sha256('{seed}|mlp|{job}|{draw}|{k}')",
              "tpe": 12345},
    "determinism": {"torch_deterministic_algorithms": True, "tf32": False,
                    "dtype_classifiers": "float32",
                    "dtype_statistics": "float64",
                    "stored_dtype": "float16", "rerun": "exact"},
}
SCORE_FIXED = {"area": "trapezoid_on_ln_k",
               "recall_within_species": "deployment_balanced",
               "recall_also_stored": "per_crop", "macro_over": "species",
               "top_n_also_stored": 3}
BASE_FIELDS = ("backbone", "readout", "geometry", "enhancement", "tta",
               "centring", "scaling", "rule", "route")
RULE_SETTINGS = {"prototype": {}, "lda": {}, "probe": {"C": float},
                 "mlp": {"width_fraction": float, "alpha": float},
                 "knn": {"T": float}, "labelprop": {"K": int}}
SPEC_LISTS = {("probe", "C"): ("probe", "C"),
              ("mlp", "width_fraction"): ("mlp", "width_fraction"),
              ("mlp", "alpha"): ("mlp", "alpha"),
              ("knn", "T"): ("knn", "T"),
              ("labelprop", "K"): ("labelprop", "K")}
# spec input pin -> (run.yaml folder, file)
PINS = {"embeddings_verify_report_sha256": ("embeddings",
                                            "verify_report.json"),
        "draws_manifest_sha256": ("draws", "draws_manifest.json"),
        "split_manifest_sha256": ("split", "split_manifest.json"),
        "records_crops_sha256": ("records", "records_crops.csv.gz"),
        "split_crops_sha256": ("split", "split_crops.csv.gz")}
INDEX_COLUMNS = ["trial", "step", "config_id", "mean_balanced",
                 "sd_balanced", "mean_crop", "sd_crop"]
STEPS = ("step1", "step2", "search", "blend", "rerun")


# -------------------------------------------------------------------- spec
class Spec:
    """The search spec, read strictly and checked. `root` is the repository,
    against which the spec's own paths (extraction and draws specs) are
    read."""

    def __init__(self, path, root):
        from splits.spec import load_yaml_strict
        s = load_yaml_strict(path)
        self.raw, self.path = s, path
        self.sha256 = sha256_file(path)
        for sec, want in IMPLEMENTED.items():
            got = s.get(sec)
            if sec == "rules" and isinstance(got, dict):
                got = {k: v for k, v in got.items() if k != "text_backbones"}
            if got != want:
                raise SearchError(f"spec {sec!r} is not what this code "
                                  "implements")
        sc = s.get("score", {})
        got = {"area": sc.get("area", {}).get("rule"),
               **{k: sc.get(k) for k in SCORE_FIXED if k != "area"}}
        if got != SCORE_FIXED:
            raise SearchError("spec 'score' is not what this code implements")
        ext = load_yaml_strict(os.path.join(root, s["inputs"]["extract_spec"]))
        drw = load_yaml_strict(os.path.join(root, s["inputs"]["draws_spec"]))
        self.backbones = ext["backbones"]
        self.jobs, self.n_draws = drw["jobs"], drw["n_draws"]
        self.ks = list(sc["ks"])
        for job in (sc["job"], sc["test_job"]):
            if self.jobs[job]["ks"] != self.ks:
                raise SearchError(f"ks differ from the draws spec's {job}")
        if np.round(metrics.area_weights(self.ks), 4).tolist() != \
                sc["area"]["weights"]:
            raise SearchError("area weights differ from those recomputed")
        if self.n_draws != s["ties"]["n_draws"]:
            raise SearchError("n_draws differs from the draws spec's")
        tb = s["rules"]["text_backbones"]
        if not set(tb) <= set(self.backbones):
            raise SearchError("text backbones not in the extraction spec")
        self.job = sc["job"]
        self.seed = s["seeds"]["seed"]
        self.rules = s["rules"]
        self.space = s["search_space"]
        self.text_ready = s["inputs"].get("text_manifest_sha256") is not None
        if not set(self.space["geometry_average"]) <= {
                g for b in self.backbones.values() for g in b["geometries"]}:
            raise SearchError("geometry_average names unknown geometries")

    def default(self, backbone):
        """The step-1 configuration of a backbone (spec procedure)."""
        d = dict(self.raw["procedure"]["step1_default"])
        cfg = {"backbone": backbone, **d, "rule": {"name": d["rule"]}}
        check_config(cfg, self)
        return cfg


# ----------------------------------------------------------- configuration
def check_config(cfg, spec):
    """Refuse a configuration with a missing, extra, mistyped or
    out-of-range field (decision 7b). Text rules and the tree route are
    refused for now (module docstring)."""
    if not isinstance(cfg, dict):
        raise SearchError("a configuration is a JSON object")
    rule = cfg.get("rule")
    if "blend" in cfg or (isinstance(rule, dict)
                          and rule.get("name") == "zeroshot"):
        raise SearchError("text rules (zero-shot, blend) wait for the text "
                          "extraction" + ("" if not spec.text_ready else
                                          " to be wired into the search"))
    if set(cfg) != set(BASE_FIELDS):
        raise SearchError(f"fields {sorted(set(cfg) ^ set(BASE_FIELDS))} "
                          "missing or extra")
    for f in BASE_FIELDS:
        if f != "rule" and type(cfg[f]) is not str:
            raise SearchError(f"{f} must be text")
    bb = spec.backbones.get(cfg["backbone"])
    if bb is None:
        raise SearchError(f"backbone {cfg['backbone']!r}")
    if cfg["readout"] not in bb["arrays"]:
        raise SearchError(f"readout {cfg['readout']!r} not stored for "
                          f"{cfg['backbone']}")
    geo = cfg["geometry"]
    if geo == "average":
        if not set(spec.space["geometry_average"]) <= set(bb["geometries"]):
            raise SearchError("average needs the four geometries")
    elif geo not in bb["geometries"]:
        raise SearchError(f"geometry {geo!r} not extracted for "
                          f"{cfg['backbone']}")
    for f, allowed in (("enhancement", spec.space["enhancement"]),
                       ("tta", spec.space["tta"]),
                       ("centring", spec.raw["processing"]["centring"]
                        ["options"]),
                       ("scaling", spec.raw["processing"]["scaling"]
                        ["options"]),
                       ("route", spec.space["routes"])):
        if cfg[f] not in allowed:
            raise SearchError(f"{f} {cfg[f]!r} not in {allowed}")
    if cfg["route"] == "tree":
        raise SearchError("the tree route waits for WP25b (spec: PENDING)")
    if not isinstance(rule, dict) or type(rule.get("name")) is not str or \
            rule["name"] not in RULE_SETTINGS:
        raise SearchError(f"rule {rule!r}")
    want = RULE_SETTINGS[rule["name"]]
    if set(rule) != {"name"} | set(want):
        raise SearchError(f"rule {rule['name']} takes exactly "
                          f"{sorted(want)}")
    for k, typ in want.items():
        v = rule[k]
        if type(v) is not typ:
            raise SearchError(f"{rule['name']} {k} must be {typ.__name__}")
        sec, key = SPEC_LISTS[(rule["name"], k)]
        if v not in spec.rules[sec][key]:
            raise SearchError(f"{rule['name']} {k} = {v!r} not in the spec")
    return cfg


def canonical(cfg):
    """The configuration as canonical JSON: keys sorted, no spaces, ASCII."""
    return json.dumps(cfg, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def config_id(cfg):
    return hashlib.sha256(canonical(cfg).encode("ascii")).hexdigest()


# ------------------------------------------------------------------ inputs
def check_pins(spec, run):
    """Every pinned input file against the spec's sha256 (as Get-FileHash).
    -> {pin: sha256}."""
    out = {}
    for pin, (folder, name) in PINS.items():
        path = os.path.join(run[folder], name)
        got = sha256_file(path)
        if got != spec.raw["inputs"][pin]:
            raise SearchError(f"{name}: sha256 {got[:12]}... is not the "
                              f"pinned {str(spec.raw['inputs'][pin])[:12]}...")
        out[pin] = got
    return out


class Job:
    """One job's draws, and the pool of its partition.

    Classes are the job's species in ascending AphiaID. For each draw:
    the queries (pool rows, classes, deployments) and, for each k, the
    references (pool rows and classes; rank <= k, in class order)."""

    def __init__(self, spec, run, job):
        self.name, self.ks, self.n_draws = job, spec.ks, spec.n_draws
        folder = os.path.join(run["draws"], job)
        ids = [r[0] for r in _csv_rows(os.path.join(folder, "species.csv"),
                                       SPECIES_COLUMNS + _attempts(folder))]
        self.species = species_sort(ids)
        if len(set(self.species)) != len(self.species):
            raise SearchError(f"{job}: repeated species")
        cls = {s: i for i, s in enumerate(self.species)}
        self.C = len(self.species)
        partition = spec.jobs[job]["partition"]
        self.pool_keys, self.pool_surveys = processing.partition_pool(
            os.path.join(run["records"], "records_crops.csv.gz"),
            os.path.join(run["split"], "split_crops.csv.gz"), partition)
        pos = {k: i for i, k in enumerate(self.pool_keys)}
        refs = defaultdict(lambda: defaultdict(list))
        qs = defaultdict(list)
        for d, sp, role, rank, key, _pub, dep in _csv_rows(
                os.path.join(folder, "draws.csv.gz"), DRAW_COLUMNS):
            if sp not in cls:
                raise SearchError(f"{job}: species {sp} not in species.csv")
            if key not in pos:
                raise SearchError(f"{job}: {key} is not a {partition} crop")
            d = int(d)
            if role == "ref":
                refs[d][sp].append((int(rank), pos[key]))
            elif role == "query":
                qs[d].append((pos[key], cls[sp], dep))
            else:
                raise SearchError(f"{job}: role {role!r}")
        if sorted(qs) != list(range(self.n_draws)) or \
                sorted(refs) != list(range(self.n_draws)):
            raise SearchError(f"{job}: draws are not 0..{self.n_draws - 1}")
        kmax = max(self.ks)
        self.draws = []
        for d in range(self.n_draws):
            q = sorted(qs[d])
            got = {sp for _, c, _ in q for sp in [self.species[c]]}
            if got != set(self.species) or set(refs[d]) != set(self.species):
                raise SearchError(f"{job} draw {d}: a species without "
                                  "references or queries")
            entry = {"q_rows": np.array([r for r, _, _ in q]),
                     "q_true": np.array([c for _, c, _ in q]),
                     "q_dep": np.array([dep for _, _, dep in q]),
                     "refs": {}}
            for sp in self.species:
                ranks = sorted(refs[d][sp])
                if [r for r, _ in ranks[:kmax]] != list(range(1, kmax + 1)):
                    raise SearchError(f"{job} draw {d} species {sp}: "
                                      f"references not ranked 1..{kmax}")
                refs[d][sp] = ranks
            for k in self.ks:
                rows, true = [], []
                for sp in self.species:
                    for _, r in refs[d][sp][:k]:
                        rows.append(r)
                        true.append(cls[sp])
                entry["refs"][k] = (np.array(rows), np.array(true))
            if set(entry["refs"][kmax][0]) & set(entry["q_rows"]):
                raise SearchError(f"{job} draw {d}: a crop is both "
                                  "reference and query")
            self.draws.append(entry)


def _attempts(folder):
    """species.csv's attempt columns (attempt_0 ...), read from its header."""
    with open(os.path.join(folder, "species.csv"), encoding="utf-8",
              newline="") as fh:
        head = next(csv.reader(fh))
    extra = head[len(SPECIES_COLUMNS):]
    if head[:len(SPECIES_COLUMNS)] != SPECIES_COLUMNS or \
            any(not h.startswith("attempt_") for h in extra):
        raise SearchError(f"{folder}/species.csv: columns {head}")
    return extra


# ------------------------------------------------------------------- trial
class Vectors:
    """Reads a configuration's image vectors for the whole pool (stores kept
    open between trials) and processes them (decision 3)."""

    def __init__(self, spec, run):
        self.spec, self.root = spec, run["embeddings"]
        self.stores = {}

    def _store(self, backbone, geometry, option):
        key = (backbone, geometry, option)
        if key not in self.stores:
            size = self.spec.backbones[backbone]["size_label"]
            self.stores[key] = Store(self.root, backbone, size, geometry,
                                     option=option)
        return self.stores[key]

    def __call__(self, cfg, job):
        """-> processed pool vectors [n_pool, d] float32, L2-normalised."""
        bb = self.spec.backbones[cfg["backbone"]]
        folders = processing.option_folders(cfg["geometry"],
                                            cfg["enhancement"], cfg["tta"],
                                            bb["geometries"])
        views = [self._store(cfg["backbone"], g, o).array(job.pool_keys,
                                                          cfg["readout"])
                 for g, o in folders]
        x = processing.average_views(views)
        surveys = np.asarray(job.pool_surveys)
        p = processing.Processor(cfg["centring"], cfg["scaling"]).fit(
            x, surveys)
        return p.transform(x, surveys)


def score_trial(cfg, spec, job, X, device="cpu"):
    """Every draw and k of one configuration (direct route). -> (decision 5's
    numbers, as metrics.score_configuration; seconds fitting and scoring per
    k)."""
    rule = cfg["rule"]
    name = rule["name"]
    R = spec.rules
    graph = None
    if name == "labelprop":
        graph = classify.LabelGraph(X, rule["K"], R["labelprop"]["gamma"],
                                    device)
    results, secs = {}, {k: 0.0 for k in job.ks}
    for d, dr in enumerate(job.draws):
        Q = X[dr["q_rows"]]
        for k in job.ks:
            t0 = time.time()
            rows, y = dr["refs"][k]
            Rk = X[rows]
            P = classify.nearest_prototype(Rk, y, Q, job.C, device)
            if name == "prototype":
                S = P
            elif name == "lda":
                S = classify.shrinkage_lda(Rk, y, Q, job.C, device)
            elif name == "probe":
                S = classify.linear_probe(Rk, y, Q, job.C, rule["C"], device)
            elif name == "mlp":
                probe = classify.probe_fit(Rk, y, job.C,
                                           R["mlp"]["base_probe_C"], device)
                S = classify.mlp_on_probe(
                    Rk, y, Q, job.C, probe, rule["width_fraction"],
                    rule["alpha"],
                    classify.mlp_seed(spec.seed, job.name, d, k), device)
            elif name == "knn":
                S = classify.soft_knn(Rk, y, Q, job.C, rule["T"],
                                      R["knn"]["neighbours"], device)
            elif name == "labelprop":
                S = graph.propagate(rows, y, dr["q_rows"], job.C,
                                    R["labelprop"]["alpha"],
                                    R["labelprop"]["iterations"])
            else:
                raise SearchError(f"rule {name!r}")
            ranked = classify.ranked(S, P, top=3)
            results[(d, k)] = (ranked, dr["q_true"], dr["q_dep"])
            secs[k] += time.time() - t0
    return (metrics.score_configuration(results, job.ks, job.n_draws, job.C),
            secs)


# ------------------------------------------------------------------ record
def _lists(scores):
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in scores.items()}


def trial_path(folder, trial, cid):
    """<folder>/trials/<trial, 5 digits>_<config id>.json"""
    return os.path.join(folder, "trials", f"{trial:05d}_{cid}.json")


def read_records(folder):
    """Every trial record of a backbone, in trial order. Each file checked:
    its name is its trial and its id, and its id is its configuration's; a
    trial number used twice is refused."""
    out = []
    tdir = os.path.join(folder, "trials")
    if not os.path.isdir(tdir):
        return out
    for name in sorted(os.listdir(tdir)):
        if name.endswith(".part"):
            continue                     # a trial interrupted while written
        with open(os.path.join(tdir, name), encoding="utf-8") as fh:
            rec = json.load(fh)
        if name != os.path.basename(trial_path(folder, rec["trial"],
                                               rec["config_id"])):
            raise SearchError(f"{name}: holds trial {rec['trial']}, "
                              f"configuration {rec['config_id'][:12]}...")
        if config_id(rec["config"]) != rec["config_id"]:
            raise SearchError(f"{name}: config_id does not match its "
                              "configuration")
        out.append(rec)
    nums = [r["trial"] for r in out]
    if len(set(nums)) != len(nums):
        raise SearchError(f"{tdir}: a trial number used twice")
    return out


def write_record(folder, rec):
    """One trial's JSON, written to .part and renamed; never over an
    existing trial, nor with a trial number already used."""
    path = trial_path(folder, rec["trial"], rec["config_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if any(r["trial"] == rec["trial"] for r in read_records(folder)):
        raise SearchError(f"trial {rec['trial']} exists in {folder}: a "
                          "trial is never overwritten")
    text = json.dumps(rec, sort_keys=True, indent=1, ensure_ascii=True,
                      allow_nan=False)
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    os.replace(path + ".part", path)
    return path


def run_trial(cfg, step, spec, job, vectors, folder, provenance,
              device="cpu"):
    """Score one configuration and record it as the backbone's next trial,
    unless it has been scored already: then its record is returned and
    nothing is written. -> (record, reused)."""
    check_config(cfg, spec)
    if step not in STEPS:
        raise SearchError(f"step {step!r}")
    if os.path.exists(os.path.join(folder, "search_manifest.json")):
        raise SearchError(f"{folder}: this backbone's search is complete")
    cid = config_id(cfg)
    done = read_records(folder)
    for rec in done:
        if rec["config_id"] == cid and rec["job"] == job.name:
            return rec, True
    t0 = time.time()
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    X = vectors(cfg, job)
    t1 = time.time()
    scores, secs = score_trial(cfg, spec, job, X, device)
    t2 = time.time()
    rec = {"trial": (max(r["trial"] for r in done) + 1) if done else 0,
           "step": step, "job": job.name, "config": cfg, "config_id": cid,
           "scores": _lists(scores),
           "timings": {"vectors_s": t1 - t0, "rule_and_score_s": t2 - t1,
                       "per_k_s": {str(k): v for k, v in secs.items()},
                       "start": start,
                       "end": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                            time.gmtime())},
           "provenance": provenance}
    write_record(folder, rec)
    return rec, False


def write_index(folder):
    """trials_index.csv from the JSON files (.part, then renamed)."""
    recs = read_records(folder)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(INDEX_COLUMNS)
    for r in recs:
        s = r["scores"]
        w.writerow([r["trial"], r["step"], r["config_id"],
                    repr(s["mean_balanced"]), repr(s["sd_balanced"]),
                    repr(s["mean_crop"]), repr(s["sd_crop"])])
    path = os.path.join(folder, "trials_index.csv")
    with open(path + ".part", "w", encoding="utf-8", newline="") as fh:
        fh.write(buf.getvalue())
    os.replace(path + ".part", path)
    return path


def winner_and_ties(folder, job, threshold_se=2.0, n_draws=10):
    """Decision 6 over the backbone's trials on `job`, from the JSON files:
    -> (winner record, records tied with it)."""
    recs = [r for r in read_records(folder) if r["job"] == job]
    by_trial = {r["trial"]: r for r in recs}
    win, tied = metrics.select(
        [{"id": r["config_id"], "order": r["trial"],
          "areas": r["scores"]["areas_balanced"]} for r in recs],
        n_draws, threshold_se)
    return by_trial[win["order"]], [by_trial[t["order"]] for t in tied]
