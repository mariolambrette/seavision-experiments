"""The v3 search harness core (schedule WP25, code parts 5 and, for WP25b,
2; project doc "WP25 config decisions"; experiments/v3_search/spec.yaml).

  spec           the search spec, checked against what this code implements
                 and against the extraction, draws and tree specs it names
  configuration  one configuration checked, written as canonical JSON, and
                 identified by the sha256 of that JSON (decision 7b)
  inputs         the pinned files checked; one job's draws and the pool of
                 its partition (every OzFish crop, for centring, whitening
                 and label propagation); the tree route over the job's
                 classes, from WP16's tree (job_route)
  trial          one configuration scored on every draw and k, on the direct
                 or the tree route (decisions 1, 3, 4, 5, 9, 10)
  rank recall    genus, family and order recall on both routes, read two
                 ways (decision 9d; for the winners)
  record         one JSON file per trial, <backbone>/trials/<trial>_<config
                 id>.json, written as .part then renamed; trials_index.csv;
                 the winner and its ties, computed from the JSON files
                 (decisions 6, 7c; layout in experiments/v3_search/README.md);
                 a repeat's record names the step-1 or step-2 trial whose
                 result it reuses and holds no numbers (11b amended)
  search         (WP25b code part 3) the Optuna driver: the search space
                 encoded conditionally over the spec's lists (11a); a new
                 seeded TPE sampler before every ask, on a study rebuilt
                 from the JSON records (11c); exactly 500 asks; a suggestion
                 already in the search's history replaced by seeded random
                 draws, a step-1 or step-2 configuration reusing its stored
                 result (11b, amended 14 December 2026); resume by the same
                 call
  close          (WP25b code part 4) step 2 (decision 12a: every readout
                 under the four processing options, its best of four, the
                 best three); the reruns, kept in <backbone>/reruns/, the
                 winner and then each trial adding a setting value not yet
                 covered; the winner's record, <backbone>/winner/; checks
                 M1-M6 and search_manifest.json, or
                 search_manifest.failed.json (decision 12b)

Refused for now (project doc, 7 December 2026): configurations that need
text (zero-shot, the blend) until the text extraction exists and the spec's
text_manifest_sha256 is set; and (9 December 2026) every step for the text
backbones, until the text part adds zero-shot and the blend.

A configuration (decision 7b):

  {"backbone": "clip_laion2b", "readout": "final", "geometry": "square_m10",
   "enhancement": "none", "tta": "none", "centring": "none",
   "scaling": "none", "rule": {"name": "prototype"}, "route": "direct"}

with the rule's own settings in "rule": probe {"C"}, mlp {"width_fraction",
"alpha"}, knn {"T"}, labelprop {"K"} (floats, except K); prototype {"T"} on
the tree route only (decision 10a). Exactly these fields, each value from
the spec, each of its type: 1 and 1.0 cannot both name a setting, so one
configuration has one id. Label propagation and zero-shot have no tree
route (decision 9c).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import os
import time
import warnings
from collections import Counter, defaultdict

import numpy as np

from evaluate import classify, metrics, processing, taxonomy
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
# WP25b, code part 2 (decisions 9, 10 and 9d's rank recall): the fields this
# part implements, checked exactly as WP25a's sections are. The five WP25a
# sections above are unchanged. procedure.search, procedure.step2_readouts
# and the rest of `record` are checked by the parts that implement them
# (3 and 4).
IMPLEMENTED_SPACE = {
    "routes": ["direct", "tree"],
    "tree_route": {
        "levels": "from_tree_spec",
        "combine": "product_of_conditionals",
        "scored": "every_candidate_species",
        "node_classes": "children_holding_candidates",
        "node_references": "all_references_beneath_each_child",
        "node_priors": "proportional_to_candidate_species",
        "prototype_prior": "log_prior_added_to_logit",
        "lda_priors": "passed_explicitly",
        "rule_at_nodes": "configuration_rule",
        "knn_neighbours": "min_20_n",
        "lda_at_k1": "prototype_at_T_0.07",
        "mlp_seed": "sha256('{seed}|mlp|{job}|{draw}|{k}|{node}')",
        "not_for_rules": ["labelprop", "zeroshot"],
        "one_child_nodes": "probability_one_no_classifier",
        "ties": ["direct_prototype", "lowest_aphia_id"]},
    "prototype_T": [0.007, 0.07, 0.7],
}
IMPLEMENTED_PROBABILITIES = {
    "prototype": "softmax_of_minus_squared_distance_over_2T",
    "prototype_T_tree": "searched", "prototype_T_reporting": 0.07,
    "lda": "posterior", "probe": "softmax", "mlp": "softmax",
    "knn": "normalised_votes", "labelprop": "row_normalised"}
IMPLEMENTED_RECORD = {"rank_recall": ["summed_probability",
                                      "predicted_species_ancestors"],
                      "rank_recall_averaged": "over_species"}
# WP25b, code part 3 (decisions 11a-11c, 13): procedure.search, checked
# exactly. The seed's {trial} is the search's ask number, 0 .. trials - 1,
# which is Optuna's trial number in the rebuilt study (agreed with Mario,
# 8 December 2026). procedure.step2_readouts is checked by part 4; part 3
# reads only its `keep`.
# Decision 11b amended (14 December 2026; four points agreed with Mario): a
# suggestion already in the search's history is replaced by draws from
# Optuna's RandomSampler, one new sampler per draw, seeded as
# replacement_seed, until a configuration not in the history comes; at most
# replacement_max_draws draws per ask.
IMPLEMENTED_SEARCH = {
    "sampler": "tpe", "trials": 500, "random_trials": 100, "seed": 12345,
    "sequential": True, "duplicates": "replace_with_random_draw",
    "replacement_seed": "first 4 bytes, big-endian, of "
                        "sha256('{seed}|replace|{backbone}|{ask}|{draw}')",
    "replacement_max_draws": 100, "optuna": "5.1.0",
    "tpe_settings": {"multivariate": True, "group": True,
                     "constant_liar": False},
    "encoding": "conditional_categorical",
    "ask_order": ["readout", "geometry", "enhancement", "tta", "rule",
                  "rule_settings", "route", "prototype_T", "centring",
                  "scaling"],
    "objective": "maximise_mean_balanced_area",
    "trial_seed": "first 4 bytes, big-endian, of "
                  "sha256('{seed}|tpe|{backbone}|{trial}')",
    "history": "search_trials_only", "storage": "none",
    "resume": "same_command"}
# WP25b, code part 4 (decisions 12a, 12b; five points agreed with Mario on
# 9 December 2026): procedure.step2_readouts and the rest of `record`, checked
# exactly; with IMPLEMENTED_RECORD, `record` holds these fields and no other.
IMPLEMENTED_STEP2 = {"keep": 3, "processing": "every_option",
                     "readout_score": "best_of_the_four",
                     "tied_with_third": "reported"}
IMPLEMENTED_RECORD_PART4 = {
    "per_trial": "json",
    "config_id": "sha256 of the canonical JSON of the configuration "
                 "(sorted keys)",
    "stores": ["config", "config_id", "areas_balanced", "areas_per_crop",
               "macro_recall_by_k", "species_recall_by_k", "top3_recall_by_k",
               "timings", "provenance"],
    "index": "trials_index.csv",
    "manifest": "search_manifest.json",
    "manifest_checks": ["M1_records", "M2_numbering", "M3_replay",
                        "M4_repeats", "M5_reruns", "M6_index"],
    "repeat_record": "repeat_of_step1_or_step2_trial",
    "winner_record": ["top5_species_with_probabilities", "recall_by_rank"],
    "rerun_check": ["winner", "every_setting_value_once"]}
T_REPORT = 0.07         # probabilities.prototype_T_reporting (decision 10b)
LDA_K1_T = 0.07         # tree_route.lda_at_k1 (decisions 9c, 10a)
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
        "split_crops_sha256": ("split", "split_crops.csv.gz"),
        "tree_manifest_sha256": ("taxonomy", taxonomy.MANIFEST)}
INDEX_COLUMNS = ["trial", "step", "config_id", "repeat_of", "mean_balanced",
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
        # WP25b, code part 2: the tree route and probabilities.
        for key, want in IMPLEMENTED_SPACE.items():
            if self.space.get(key) != want:
                raise SearchError(f"spec 'search_space.{key}' is not what "
                                  "this code implements")
        if s.get("probabilities") != IMPLEMENTED_PROBABILITIES:
            raise SearchError("spec 'probabilities' is not what this code "
                              "implements")
        for key, want in IMPLEMENTED_RECORD.items():
            if (s.get("record") or {}).get(key) != want:
                raise SearchError(f"spec 'record.{key}' is not what this "
                                  "code implements")
        tree = load_yaml_strict(os.path.join(root, s["inputs"]["tree_spec"]))
        try:
            taxonomy.validate_spec(tree)
        except taxonomy.TreeError as e:
            raise SearchError(f"tree spec: {e}") from e
        self.tree_spec = tree
        # order, family, genus, species: fixed by validate_spec
        self.route_ranks = list(tree["tree"]["route_ranks"])
        # WP25b, code part 3: the Optuna driver.
        proc = s.get("procedure") or {}
        if proc.get("search") != IMPLEMENTED_SEARCH:
            raise SearchError("spec 'procedure.search' is not what this "
                              "code implements")
        self.search = proc["search"]
        self.keep = (proc.get("step2_readouts") or {}).get("keep")
        if type(self.keep) is not int or self.keep < 1:
            raise SearchError("spec 'procedure.step2_readouts.keep' must be "
                              "a whole number of readouts")
        # WP25b, code part 4: step 2 and the rest of `record`, exactly.
        if proc.get("step2_readouts") != IMPLEMENTED_STEP2:
            raise SearchError("spec 'procedure.step2_readouts' is not what "
                              "this code implements")
        if s.get("record") != {**IMPLEMENTED_RECORD,
                               **IMPLEMENTED_RECORD_PART4}:
            raise SearchError("spec 'record' is not what this code "
                              "implements")

    def default(self, backbone):
        """The step-1 configuration of a backbone (spec procedure)."""
        d = dict(self.raw["procedure"]["step1_default"])
        cfg = {"backbone": backbone, **d, "rule": {"name": d["rule"]}}
        check_config(cfg, self)
        return cfg


# ----------------------------------------------------------- configuration
def check_config(cfg, spec):
    """Refuse a configuration with a missing, extra, mistyped or
    out-of-range field (decision 7b): on the tree route, nearest prototype
    needs its T (decision 10a), and label propagation and zero-shot are
    refused (9c); on the direct route prototype takes no T. Text rules are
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
    if not isinstance(rule, dict) or type(rule.get("name")) is not str or \
            rule["name"] not in RULE_SETTINGS:
        raise SearchError(f"rule {rule!r}")
    want = dict(RULE_SETTINGS[rule["name"]])
    if cfg["route"] == "tree":
        if rule["name"] in spec.space["tree_route"]["not_for_rules"]:
            raise SearchError(f"{rule['name']} has no tree route (decision "
                              "9c): its route is direct")
        if rule["name"] == "prototype":
            want["T"] = float              # decision 10a: tree route only
    if set(rule) != {"name"} | set(want):
        raise SearchError(f"rule {rule['name']} takes exactly "
                          f"{sorted(want)} on the {cfg['route']} route")
    for k, typ in want.items():
        v = rule[k]
        if type(v) is not typ:
            raise SearchError(f"{rule['name']} {k} must be {typ.__name__}")
        if (rule["name"], k) == ("prototype", "T"):
            allowed = spec.space["prototype_T"]
        else:
            sec, key = SPEC_LISTS[(rule["name"], k)]
            allowed = spec.rules[sec][key]
        if v not in allowed:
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


def job_route(spec, run, job):
    """The tree route over the job's classes (decision 9), from WP16's tree
    read only through evaluate.taxonomy.load(), which checks its files
    against their manifest; the manifest is checked against the spec's pin
    first. Each class's path: its nodes at the tree spec's route ranks
    (order-level node, family, genus, species), below the tree's root.
    -> classify.RouteTree."""
    path = os.path.join(run["taxonomy"], taxonomy.MANIFEST)
    got = sha256_file(path)
    if got != spec.raw["inputs"]["tree_manifest_sha256"]:
        raise SearchError(f"{taxonomy.MANIFEST}: sha256 {got[:12]}... is "
                          "not the pinned "
                          f"{spec.raw['inputs']['tree_manifest_sha256'][:12]}"
                          "...")
    try:
        tree = taxonomy.load(run["taxonomy"], spec.tree_spec)
    except taxonomy.TreeError as e:
        raise SearchError(f"tree: {e}") from e
    paths = []
    for sp in job.species:
        node = tree.placement.get(int(sp))
        if node is None or tree.nodes[node]["rank"] != "species":
            raise SearchError(f"species {sp} is not a species node of the "
                              "tree")
        r = tree.route(int(sp), spec.route_ranks)
        if any(r[x] is None for x in spec.route_ranks):
            raise SearchError(f"species {sp}: no node at every route rank")
        paths.append(tuple(r[x] for x in spec.route_ranks))
    try:
        return classify.RouteTree(paths, tree.root_id)
    except classify.ClassifyError as e:
        raise SearchError(f"tree route: {e}") from e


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


def _scores(cfg, spec, job, X, d, k, graph=None, route=None,
            device="cpu"):
    """One draw and k -> (S, P, refs and labels). S: the rule's scores on
    the direct route, or every class's summed log-probability on the tree
    route (decisions 9a-9d); P: the direct route's nearest-prototype scores,
    which break exact ties on both routes (4d, 9d)."""
    rule = cfg["rule"]
    name = rule["name"]
    R = spec.rules
    dr = job.draws[d]
    Q = X[dr["q_rows"]]
    rows, y = dr["refs"][k]
    Rk = X[rows]
    P = classify.nearest_prototype(Rk, y, Q, job.C, device)
    if cfg["route"] == "tree":
        if route is None:
            raise SearchError("the tree route needs the tree (job_route)")

        def node_fn(node, ref, lab, query, n, prior):
            return classify.node_log_probabilities(
                name, rule, ref, lab, query, n, prior, k,
                classify.mlp_seed(spec.seed, job.name, d, k, node), device,
                knn_neighbours=R["knn"]["neighbours"],
                mlp_probe_C=R["mlp"]["base_probe_C"], lda_k1_T=LDA_K1_T)
        return classify.tree_log_scores(route, node_fn, Rk, y, Q), P
    if name == "prototype":
        S = P
    elif name == "lda":
        S = classify.shrinkage_lda(Rk, y, Q, job.C, device)
    elif name == "probe":
        S = classify.linear_probe(Rk, y, Q, job.C, rule["C"], device)
    elif name == "mlp":
        probe = classify.probe_fit(Rk, y, job.C, R["mlp"]["base_probe_C"],
                                   device)
        S = classify.mlp_on_probe(
            Rk, y, Q, job.C, probe, rule["width_fraction"], rule["alpha"],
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
    return S, P


def _graph(cfg, spec, X, device):
    """Label propagation's graph, built once per configuration."""
    if cfg["rule"]["name"] != "labelprop":
        return None
    return classify.LabelGraph(X, cfg["rule"]["K"],
                               spec.rules["labelprop"]["gamma"], device)


def score_trial(cfg, spec, job, X, device="cpu", route=None):
    """Every draw and k of one configuration, on its route (`route`: the
    job's tree route, job_route, needed on the tree route). -> (decision 5's
    numbers, as metrics.score_configuration; seconds fitting and scoring per
    k)."""
    graph = _graph(cfg, spec, X, device)
    tree = cfg["route"] == "tree"
    results, secs = {}, {k: 0.0 for k in job.ks}
    for d, dr in enumerate(job.draws):
        for k in job.ks:
            t0 = time.time()
            S, P = _scores(cfg, spec, job, X, d, k, graph, route, device)
            ranked = classify.ranked(S, P, top=3, neg_inf=tree)
            results[(d, k)] = (ranked, dr["q_true"], dr["q_dep"])
            secs[k] += time.time() - t0
    return (metrics.score_configuration(results, job.ks, job.n_draws, job.C),
            secs)


def species_log_probabilities(cfg, S, k):
    """Species log-probabilities of one draw and k (decision 10; spec
    `probabilities`). The tree route's scores are already log-probabilities
    (9d). Direct route, from the rule's scores: nearest prototype
    softmax(-d^2 / 2T) at T = 0.07 (10b); LDA its posterior, and at k = 1,
    where it is nearest prototype (4a), the prototype's at T = 0.07 (as its
    tree-route fallback, 10a); probe and MLP softmax; soft k-NN the
    normalised votes; label propagation the row-normalised scores, negatives
    clipped, an all-zero row uniform."""
    if cfg["route"] == "tree":
        return np.asarray(S, np.float64)
    name = cfg["rule"]["name"]
    if name == "prototype" or (name == "lda" and k == 1):
        return classify.prototype_log_probabilities(S, T_REPORT)
    if name in ("lda", "probe", "mlp"):
        return classify.log_softmax(S)
    if name == "knn":
        return classify.vote_log_probabilities(S)
    if name == "labelprop":
        with np.errstate(divide="ignore"):
            return np.log(classify.probabilities("labelprop", S))
    raise SearchError(f"rule {name!r}: no probabilities")


def rank_scores(cfg, spec, job, X, route, device="cpu"):
    """Genus, family and order recall of one configuration on its route
    (decision 9d; computed for the winners, decision 5): at each rank above
    species (the route ranks: order-level node, family, genus), each query's
    taxon read as the taxon with the most probability in total (`summed`,
    reported) and as the predicted species' taxon (`ancestors`, the
    supplement), scored as the species score is: balanced by deployment
    within each species, then the mean over species; per crop stored too.
    `route` (job_route) gives the taxa on both routes.
    -> {rank: {reading: metrics.score_hits(...)}}"""
    graph = _graph(cfg, spec, X, device)
    tree = cfg["route"] == "tree"
    ranks = spec.route_ranks[:-1]
    taxa = [route.taxa(i)[0] for i in range(len(ranks))]
    res = {r: {"summed": {}, "ancestors": {}} for r in ranks}
    for d, dr in enumerate(job.draws):
        for k in job.ks:
            S, P = _scores(cfg, spec, job, X, d, k, graph, route, device)
            order = classify.ranked(S, P, neg_inf=tree)
            lp = species_log_probabilities(cfg, S, k)
            true = dr["q_true"]
            for r, tx in zip(ranks, taxa):
                summed, anc = metrics.rank_predictions(lp, order, tx)
                for reading, pred in (("summed", summed),
                                      ("ancestors", anc)):
                    res[r][reading][(d, k)] = (
                        (pred == tx[true]).astype(np.int64), true,
                        dr["q_dep"])
    return {r: {reading: metrics.score_hits(v, job.ks, job.n_draws, job.C)
                for reading, v in by.items()} for r, by in res.items()}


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
    trial number used twice is refused. A repeat (decision 11b) holds no
    numbers and names an earlier, scored trial of the same configuration on
    the same job (since 11b's amendment, a step-1 or step-2 trial: M4);
    every other record holds its numbers."""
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
    by_trial = {}                        # names sort in trial order
    for rec in out:
        if "repeat_of" in rec:
            o = by_trial.get(rec["repeat_of"])
            if o is None or "repeat_of" in o or \
                    o["config_id"] != rec["config_id"] or \
                    o["job"] != rec["job"]:
                raise SearchError(f"trial {rec['trial']}: repeat_of names "
                                  "no earlier scored trial of its "
                                  "configuration")
            if "scores" in rec:
                raise SearchError(f"trial {rec['trial']}: a repeat holds no "
                                  "numbers")
        elif "scores" not in rec:
            raise SearchError(f"trial {rec['trial']}: no scores, and not a "
                              "repeat")
        by_trial[rec["trial"]] = rec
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
              device="cpu", route=None, search=None):
    """Score one configuration and record it as the backbone's next trial,
    unless it has been scored already: then its record is returned and
    nothing is written. `route`: the job's tree route (job_route), needed
    for a tree-route configuration. `search`: the driver's fields for a
    search trial (its ask, seed, Optuna parameters and readouts), kept in
    the record. -> (record, reused)."""
    check_config(cfg, spec)
    refuse_text_backbone(spec, cfg["backbone"])        # code part 4
    if step not in STEPS:
        raise SearchError(f"step {step!r}")
    if cfg["route"] == "tree" and route is None:
        raise SearchError("the tree route needs the tree (job_route)")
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
    scores, secs = score_trial(cfg, spec, job, X, device, route)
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
    if search is not None:
        rec["search"] = search
    write_record(folder, rec)
    return rec, False


def write_index(folder):
    """trials_index.csv from the JSON files (.part, then renamed): one row
    per trial; a repeat's row names the trial whose result it reuses and
    leaves the numbers empty, so no configuration's numbers appear twice."""
    path = os.path.join(folder, "trials_index.csv")
    with open(path + ".part", "w", encoding="utf-8", newline="") as fh:
        fh.write(index_text(read_records(folder)))
    os.replace(path + ".part", path)
    return path


def index_text(recs):
    """trials_index.csv's text for these records (write_index; the
    manifest's M6 compares the file with it)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(INDEX_COLUMNS)
    for r in recs:
        if "repeat_of" in r:
            w.writerow([r["trial"], r["step"], r["config_id"],
                        r["repeat_of"], "", "", "", ""])
            continue
        s = r["scores"]
        w.writerow([r["trial"], r["step"], r["config_id"], "",
                    repr(s["mean_balanced"]), repr(s["sd_balanced"]),
                    repr(s["mean_crop"]), repr(s["sd_crop"])])
    return buf.getvalue()


def winner_and_ties(folder, job, threshold_se=2.0, n_draws=10):
    """Decision 6 over the backbone's trials on `job`, from the JSON files:
    -> (winner record, records tied with it). Repeats (11b) hold no numbers
    and are left out, so each configuration counts once."""
    recs = [r for r in read_records(folder)
            if r["job"] == job and "repeat_of" not in r]
    by_trial = {r["trial"]: r for r in recs}
    win, tied = metrics.select(
        [{"id": r["config_id"], "order": r["trial"],
          "areas": r["scores"]["areas_balanced"]} for r in recs],
        n_draws, threshold_se)
    return by_trial[win["order"]], [by_trial[t["order"]] for t in tied]


# ======================================================== the Optuna driver
# WP25b code part 3; project doc "WP25 config decisions", decisions 11a-11c
# and 13, and two points agreed with Mario on 8 December 2026: the readouts
# are an argument (step 2's choice; code part 4 supplies it), stored in every
# search record and checked on resume; the seed's {trial} is the search's ask
# number (0 .. 499), Optuna's trial number in the rebuilt study.
#
# One code path for a fresh, a resumed and an uninterrupted search: before
# every ask the study is rebuilt from the JSON records (search trials only,
# steps 1-2 not) and given a new TPE sampler seeded for that ask, so ask n
# depends only on the records before it and on n.
#
# Decision 11b amended (14 December 2026): a suggestion already in the
# search's history is replaced by random draws (replace_suggestion), so the
# history holds each configuration once; a replaced ask's record holds
# search.replaced.

SEARCH_FIELDS = ("ask", "params", "readouts", "seed")
REPLACED_FIELDS = ("draws", "params", "repeat_of")
FIRST_PARAMS = ("readout", "geometry", "enhancement", "tta", "rule")
LAST_PARAMS = ("centring", "scaling")


def search_space(spec, backbone, readouts):
    """One backbone's search space (decision 11a): each parameter's choices,
    in the order Optuna is given them. readout: the given readouts (step
    2's choice) in the extraction spec's order, so the space depends only on
    which were kept; geometry: the extraction spec's, then `average` where
    its four geometries exist; rule: the spec's rules this code runs, in the
    spec's order (zero-shot waits for the text part); <rule>_<setting>: the
    spec's list; route, prototype_T, enhancement, tta, centring, scaling:
    the spec's lists. -> {parameter: [choices]}"""
    bb = spec.backbones.get(backbone)
    if bb is None:
        raise SearchError(f"backbone {backbone!r}")
    if not isinstance(readouts, (list, tuple)) or \
            len(set(readouts)) != len(readouts) or \
            len(readouts) != spec.keep:
        raise SearchError(f"the search needs step 2's {spec.keep} distinct "
                          f"readouts, not {readouts!r}")
    if not set(readouts) <= set(bb["arrays"]):
        raise SearchError(f"readouts {sorted(set(readouts) - set(bb['arrays']))}"
                          f" not stored for {backbone}")
    geos = list(bb["geometries"])
    if set(spec.space["geometry_average"]) <= set(geos):
        geos.append("average")
    space = {"readout": [a for a in bb["arrays"] if a in readouts],
             "geometry": geos,
             "enhancement": list(spec.space["enhancement"]),
             "tta": list(spec.space["tta"]),
             "rule": [r for r in spec.rules if r in RULE_SETTINGS]}
    for (rule, key), (sec, lst) in SPEC_LISTS.items():
        space[f"{rule}_{key}"] = list(spec.rules[sec][lst])
    space["route"] = list(spec.space["routes"])
    space["prototype_T"] = list(spec.space["prototype_T"])
    for p in LAST_PARAMS:
        space[p] = list(spec.raw["processing"][p]["options"])
    return space


def _walk(get, no_tree):
    """The encoding (decision 11a; spec ask_order): get(name) for each
    parameter that applies, in ask order -> {parameter: value}. A rule's
    settings only for that rule; the route not for rules without a tree
    route (9c); prototype's T only on the tree route (10a)."""
    p = {}
    for name in FIRST_PARAMS:
        p[name] = get(name)
    rule = p["rule"]
    for key in RULE_SETTINGS[rule]:
        p[f"{rule}_{key}"] = get(f"{rule}_{key}")
    if rule not in no_tree:
        p["route"] = get("route")
    if rule == "prototype" and p.get("route") == "tree":
        p["prototype_T"] = get("prototype_T")
    for name in LAST_PARAMS:
        p[name] = get(name)
    return p


def decode(params, backbone):
    """Optuna's parameters -> the configuration (decision 7b)."""
    name = params["rule"]
    rule = {"name": name}
    for key in RULE_SETTINGS[name]:
        rule[key] = params[f"{name}_{key}"]
    if "prototype_T" in params:
        rule["T"] = params["prototype_T"]
    return {"backbone": backbone, "readout": params["readout"],
            "geometry": params["geometry"],
            "enhancement": params["enhancement"], "tta": params["tta"],
            "centring": params["centring"], "scaling": params["scaling"],
            "rule": rule, "route": params.get("route", "direct")}


def encode(cfg, space, no_tree):
    """A configuration -> Optuna's parameters, in ask order. Refused: a
    value not among its parameter's choices, or a field the encoding does
    not ask (so decode(encode(cfg)) is cfg)."""
    rule = cfg["rule"]

    def get(name):
        try:
            if name == "rule":
                v = rule["name"]
            elif name.startswith(rule["name"] + "_"):
                v = rule[name[len(rule["name"]) + 1:]]
            else:
                v = cfg[name]
        except KeyError as e:
            raise SearchError(f"configuration lacks {e}") from e
        if v not in space[name]:
            raise SearchError(f"{name} = {v!r} not in the search space")
        return v
    params = _walk(get, no_tree)
    if decode(params, cfg["backbone"]) != cfg:
        raise SearchError("the configuration holds a field the search "
                          "does not ask")
    return params


def tpe_seed(seed, backbone, ask):
    """Decision 11c: the first 4 bytes, big-endian, of
    sha256('{seed}|tpe|{backbone}|{ask}'), ask the search's ask number."""
    h = hashlib.sha256(f"{seed}|tpe|{backbone}|{ask}".encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "big")


def tpe_sampler(spec, backbone, ask):
    """A new TPESampler for one ask (decisions 11a, 11c): the spec's
    settings, all else Optuna's defaults, seeded for that ask."""
    import optuna
    s = spec.search
    with warnings.catch_warnings():      # `group` is experimental: pinned, 13
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        return optuna.samplers.TPESampler(
            n_startup_trials=s["random_trials"],
            seed=tpe_seed(s["seed"], backbone, ask), **s["tpe_settings"])


def replacement_seed(seed, backbone, ask, draw):
    """Decision 11b amended: the first 4 bytes, big-endian, of
    sha256('{seed}|replace|{backbone}|{ask}|{draw}'), draws 1, 2, ..."""
    h = hashlib.sha256(f"{seed}|replace|{backbone}|{ask}|{draw}"
                       .encode("utf-8"))
    return int.from_bytes(h.digest()[:4], "big")


def replacement_draw(spec, backbone, ask, draw, space, no_tree):
    """One replacement draw (11b amended, point 2): Optuna's RandomSampler,
    new for this draw and seeded for it, through the same walk as every ask,
    so the random phase's distribution (each setting uniform given those
    before it). The sampler ignores the history, so an empty study serves.
    -> {parameter: value}"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.RandomSampler(
            seed=replacement_seed(spec.search["seed"], backbone, ask, draw)))
    return ask_params(study, space, no_tree)


def replace_suggestion(spec, backbone, ask, space, no_tree, taken):
    """Draws 1, 2, ... until one gives a configuration whose id is not in
    `taken` (the search's history). -> (parameters, draws taken). Stops
    with an error after the spec's replacement_max_draws: a guard against a
    bug, never reached in practice (no configuration's chance per draw
    exceeds 1/2,880 on the real spec)."""
    for draw in range(1, spec.search["replacement_max_draws"] + 1):
        params = replacement_draw(spec, backbone, ask, draw, space, no_tree)
        if config_id(decode(params, backbone)) not in taken:
            return params, draw
    raise SearchError(f"ask {ask}: {spec.search['replacement_max_draws']} "
                      "replacement draws, every one already in the search's "
                      "history")


def rebuild_study(history, space):
    """An in-memory study holding the search's history (decision 11c; no
    storage): each (parameters, value) added as a finished trial, in ask
    order, its parameters' distributions over the space's choices."""
    import optuna
    from optuna.distributions import CategoricalDistribution
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize")
    for params, value in history:
        study.add_trial(optuna.trial.create_trial(
            params=params,
            distributions={k: CategoricalDistribution(space[k])
                           for k in params},
            value=value))
    return study


def ask_params(study, space, no_tree):
    """One ask: the study's sampler suggests each parameter that applies,
    in ask order (11a). -> {parameter: value}"""
    trial = study.ask()
    return _walk(lambda name: trial.suggest_categorical(name, space[name]),
                 no_tree)


def search_history(records, spec, backbone, space):
    """The search's history from the backbone's records (decisions 11b,
    11c): its search trials in trial order, each checked: made by the
    driver, on the spec's job and this backbone, asks numbered 0, 1, ...,
    asked over these readouts, its seed and parameters those its ask and
    configuration give; a replaced ask's `replaced` well formed (its
    meaning is M3's). A repeat's value is its original's.
    -> [(record, parameters, value)]"""
    no_tree = spec.space["tree_route"]["not_for_rules"]
    by_trial = {r["trial"]: r for r in records}
    out = []
    for rec in records:
        if rec["step"] != "search":
            continue
        s = rec.get("search")
        if not isinstance(s, dict) or not (
                set(s) == set(SEARCH_FIELDS) or
                set(s) == set(SEARCH_FIELDS) | {"replaced"}):
            raise SearchError(f"trial {rec['trial']}: a search trial not "
                              "made by the driver")
        if "replaced" in s:
            r = s["replaced"]
            if not isinstance(r, dict) or set(r) != set(REPLACED_FIELDS) \
                    or not isinstance(r["params"], dict) \
                    or type(r["draws"]) is not int \
                    or not 1 <= r["draws"] <= \
                    spec.search["replacement_max_draws"] \
                    or type(r["repeat_of"]) is not int:
                raise SearchError(f"trial {rec['trial']}: its `replaced` is "
                                  "not as the driver writes it")
        if rec["job"] != spec.job or rec["config"]["backbone"] != backbone:
            raise SearchError(f"trial {rec['trial']}: not this backbone's "
                              f"search on {spec.job}")
        n = len(out)
        if s["ask"] != n:
            raise SearchError(f"trial {rec['trial']}: ask {s['ask']}, "
                              f"expected {n} (asks numbered in trial order)")
        if s["readouts"] != space["readout"]:
            raise SearchError(f"trial {rec['trial']}: the search was asked "
                              f"over readouts {s['readouts']}, not "
                              f"{space['readout']}")
        if s["seed"] != tpe_seed(spec.search["seed"], backbone, n):
            raise SearchError(f"trial {rec['trial']}: seed is not ask {n}'s")
        check_config(rec["config"], spec)
        params = encode(rec["config"], space, no_tree)
        if s["params"] != params:
            raise SearchError(f"trial {rec['trial']}: parameters differ "
                              "from its configuration")
        orig = by_trial[rec["repeat_of"]] if "repeat_of" in rec else rec
        out.append((rec, params, orig["scores"]["mean_balanced"]))
    if len(out) > spec.search["trials"]:
        raise SearchError(f"{len(out)} search asks recorded, more than "
                          f"{spec.search['trials']}")
    return out


def check_resume(records, provenance, optuna_version):
    """Decision 11c: a search resumes only on the commit and the Optuna
    version of every record already in the backbone's folder."""
    if (provenance.get("versions") or {}).get("optuna") != optuna_version:
        raise SearchError("the provenance does not record this Optuna "
                          f"version, {optuna_version}")
    for r in records:
        p = r.get("provenance") or {}
        if p.get("commit") != provenance.get("commit"):
            raise SearchError(f"trial {r['trial']} was made at commit "
                              f"{p.get('commit')}, not this one "
                              f"({provenance.get('commit')}): refused")
        if (p.get("versions") or {}).get("optuna") != optuna_version:
            raise SearchError(f"trial {r['trial']} was made with Optuna "
                              f"{(p.get('versions') or {}).get('optuna')},"
                              f" not {optuna_version}: refused")


def discard_parts(folder):
    """Remove .part files (a trial or index killed while being written; its
    trial number was never used; since code part 4 also a rerun or the
    winner's record). -> their names."""
    out = []
    for d in (folder, os.path.join(folder, "trials"),
              os.path.join(folder, "reruns"), os.path.join(folder, "winner")):
        if os.path.isdir(d):
            for name in sorted(os.listdir(d)):
                if name.endswith(".part"):
                    os.remove(os.path.join(d, name))
                    out.append(name)
    return out


def run_search(spec, backbone, readouts, folder, provenance, score,
               log=None):
    """The TPE search of one backbone (decisions 11a-11c), up to the spec's
    500 asks, resuming where its records stop (the same call again).

    Before every ask: the records read and checked, the study rebuilt from
    the search's history, a new sampler seeded for this ask. A suggestion
    already in the search's history is replaced by random draws
    (replace_suggestion; decision 11b amended), the record holding
    `replaced`. The configuration then used, if a step-1 or step-2 one, is
    recorded as a repeat of that trial, with no numbers and nothing
    recomputed; any other is scored by score(cfg, fields), which records it
    (trial_scorer). Every ask counts. trials_index.csv is rewritten after
    every ask.

    Refused: an Optuna version other than the spec's; records made at
    another commit or with another Optuna version; readouts other than
    those the search was asked over; a complete backbone. .part files are
    discarded first. -> this call's {"asks", "scored", "step_reuses",
    "replaced", "discarded"}"""
    import optuna
    if optuna.__version__ != spec.search["optuna"]:
        raise SearchError(f"Optuna {optuna.__version__}, not the spec's "
                          f"{spec.search['optuna']} (decision 13)")
    if os.path.exists(os.path.join(folder, "search_manifest.json")):
        raise SearchError(f"{folder}: this backbone's search is complete")
    refuse_text_backbone(spec, backbone)               # code part 4
    space = search_space(spec, backbone, readouts)
    no_tree = spec.space["tree_route"]["not_for_rules"]
    done = {"asks": 0, "scored": 0, "step_reuses": 0, "replaced": 0,
            "discarded": discard_parts(folder)}
    while True:
        records = read_records(folder)
        check_resume(records, provenance, optuna.__version__)
        hist = search_history(records, spec, backbone, space)
        n = len(hist)
        if n == spec.search["trials"]:
            # code part 4: a kill between the last record and its index
            # would leave the index one ask behind; the manifest's M6
            # compares the file with the records
            write_index(folder)
            return done
        study = rebuild_study([(p, v) for _, p, v in hist], space)
        study.sampler = tpe_sampler(spec, backbone, n)
        params = ask_params(study, space, no_tree)
        # valid by construction: decode is shown to give a valid
        # configuration for every one in the space, run_trial checks every
        # configuration it scores, and a repeat's is an earlier record's
        fields = {"ask": n, "params": params, "readouts": space["readout"],
                  "seed": tpe_seed(spec.search["seed"], backbone, n)}
        taken = {r["config_id"]: r["trial"] for r, _, _ in hist}
        cid = config_id(decode(params, backbone))
        note = ""
        if cid in taken:                               # 11b amended
            new, draws = replace_suggestion(spec, backbone, n, space,
                                            no_tree, taken)
            fields["params"] = new
            fields["replaced"] = {"params": params, "repeat_of": taken[cid],
                                  "draws": draws}
            done["replaced"] += 1
            note = (f" (replacing a suggestion of trial {taken[cid]}'s "
                    f"configuration, {draws} draw{'s' * (draws > 1)})")
            params = new
        cfg = decode(params, backbone)
        cid = config_id(cfg)
        orig = next((r for r in records if r["config_id"] == cid
                     and r["job"] == spec.job), None)
        if orig is not None:                 # a step-1 or step-2 result
            rec = {"trial": max(r["trial"] for r in records) + 1,
                   "step": "search", "job": spec.job, "config": cfg,
                   "config_id": cid, "repeat_of": orig["trial"],
                   "search": fields, "provenance": provenance}
            write_record(folder, rec)
            done["step_reuses"] += 1
            what = f"reuses trial {orig['trial']}"
        else:
            rec = score(cfg, fields)
            done["scored"] += 1
            what = f"balanced area {rec['scores']['mean_balanced']:.4f}"
        what += note
        done["asks"] += 1
        write_index(folder)
        if log:
            log(f"ask {n}: trial {rec['trial']}, {what}")


def trial_scorer(spec, job, vectors, folder, provenance, device="cpu",
                 route=None):
    """The driver's scorer: one configuration scored on the search step and
    recorded with the driver's fields (run_trial). `route`: the job's tree
    route (job_route), used by tree-route configurations."""
    def score(cfg, fields):
        rec, reused = run_trial(cfg, "search", spec, job, vectors, folder,
                                provenance, device, route, search=fields)
        if reused:
            raise SearchError(f"trial {rec['trial']}: already scored, so the "
                              "driver should have recorded a repeat")
        return rec
    return score


# ===================================== step 2, reruns, winner and manifest
# WP25b code part 4; project doc "WP25 config decisions", decisions 12a and
# 12b, and five points agreed with Mario on 9 December 2026:
#   1  run.py scores only the procedure's own steps (--config removed)
#   2  reruns are kept in <backbone>/reruns/, outside everything that reads
#      trials/ (ties, repeats, index, Optuna's history, counts)
#   3  the winner's full record, <backbone>/winner/, is written here, before
#      the manifest that holds its hash
#   4  text backbones are refused in every step until the text part exists
#   5  the reruns: the winner, then the scored trials in trial order, each
#      only if it brings a value not yet covered, until every value the
#      scored trials hold is covered; values never scored are listed

MANIFEST = "search_manifest.json"
FAILED = "search_manifest.failed.json"
SCORE_SHAPES = {"species_balanced": 3, "species_crop": 3,
                "macro_balanced": 2, "macro_crop": 2, "top3_balanced": 2,
                "areas_balanced": 1, "areas_crop": 1}
# M1: every record and rerun shares these with the run writing the manifest
# (one commit, one set of library versions, the same spec and inputs);
# run.yaml (paths only) and the device may differ: neither changes a number
# (the inputs are pinned, and M5 shows reruns exact).
PROV_SAME = ("commit", "versions", "spec_sha256", "inputs_sha256")
# The budget the manifest's timings are set against (schedule v3, Budget:
# the 23 November timed sample with stand-in code, +/- 2x).
BUDGET = {"mean_s_per_configuration": 100.0,
          "search_gpu_hours_eight_backbones": 110.0,
          "source": "schedule v3, Budget (timed sample, 23 November 2026, "
                    "stand-in code, +/- 2x)"}


def refuse_text_backbone(spec, backbone):
    """Point 4 (9 December 2026): a text backbone's search needs zero-shot
    in its space and the blend after it (decision 4c), and its folder must
    hold one commit (M1), so nothing is scored for it until the text part
    exists."""
    if backbone in spec.rules["text_backbones"]:
        raise SearchError(f"{backbone} is a text backbone: refused until the "
                          "text part (zero-shot in the search space, the "
                          "blend step) exists")


# ------------------------------------------------------------------ step 2
def step2_configs(spec, backbone):
    """Step 2's configurations (decision 12a): every readout stored for the
    backbone, in the extraction spec's order, at step 1's defaults under
    each processing option (centring, then scaling, in the spec's orders):
    36 for nine readouts, 20 for five. Step 1's configuration is one."""
    if backbone not in spec.backbones:
        raise SearchError(f"backbone {backbone!r}")
    base = spec.default(backbone)
    out = []
    for r in spec.backbones[backbone]["arrays"]:
        for c in spec.raw["processing"]["centring"]["options"]:
            for s in spec.raw["processing"]["scaling"]["options"]:
                out.append(check_config(dict(base, readout=r, centring=c,
                                             scaling=s,
                                             rule=dict(base["rule"])), spec))
    return out


def step2_result(records, spec, backbone):
    """Step 2's outcome, read from the backbone's records (decisions 12a,
    6). Refused unless step 2 is complete: step 1's record (step1, the
    default configuration) and one step2 record of every other step-2
    configuration, all on the spec's job, and no other step-1 or step-2
    record. A readout's step-2 score is its best of four (decision 6's
    order: highest mean balanced area, equal means the earliest trial); the
    readouts are ranked by metrics.best_n on their best configurations'
    per-draw areas, the spec's `keep` kept, those tied with the last kept
    reported. -> {"configurations", "readouts": {readout: {"trials":
    {"<centring>/<scaling>": trial}, "best_trial", "best_processing",
    "mean_balanced"}}, "kept" (ranked), "tied_with_third", "choice" (the
    kept readouts in the extraction spec's order)}"""
    cfgs = step2_configs(spec, backbone)
    want = {config_id(c): c for c in cfgs}
    default = config_id(spec.default(backbone))
    got = {}
    for r in records:
        if r["step"] not in ("step1", "step2"):
            continue
        cid = r["config_id"]
        if r["job"] != spec.job or cid not in want:
            raise SearchError(f"trial {r['trial']}: a {r['step']} record that "
                              f"is not one of step 2's configurations on "
                              f"{spec.job}")
        if (r["step"] == "step1") != (cid == default):
            raise SearchError(f"trial {r['trial']}: step 1 is the default "
                              "configuration, and only it")
        if cid in got:
            raise SearchError(f"trial {r['trial']}: trial {got[cid]['trial']}"
                              "'s configuration recorded again in steps 1-2")
        got[cid] = r
    if len(got) != len(want):
        raise SearchError(f"step 2 is not complete: {len(got)} of "
                          f"{len(want)} configurations scored")
    readouts, best = {}, []
    for ro in spec.backbones[backbone]["arrays"]:
        four = [got[config_id(c)] for c in cfgs if c["readout"] == ro]
        (b,), _ = metrics.best_n(
            [{"id": r["config_id"], "order": r["trial"],
              "areas": r["scores"]["areas_balanced"]} for r in four], 1,
            spec.n_draws, spec.raw["ties"]["threshold_se"])
        br = next(r for r in four if r["trial"] == b["order"])
        readouts[ro] = {
            "trials": {f"{r['config']['centring']}/{r['config']['scaling']}":
                       r["trial"] for r in four},
            "best_trial": br["trial"],
            "best_processing": f"{br['config']['centring']}/"
                               f"{br['config']['scaling']}",
            "mean_balanced": br["scores"]["mean_balanced"]}
        best.append({"id": ro, "order": br["trial"],
                     "areas": br["scores"]["areas_balanced"]})
    kept, tied = metrics.best_n(best, spec.keep, spec.n_draws,
                                spec.raw["ties"]["threshold_se"])
    k = [t["id"] for t in kept]
    return {"configurations": len(want), "readouts": readouts, "kept": k,
            "tied_with_third": [t["id"] for t in tied],
            "choice": [a for a in spec.backbones[backbone]["arrays"]
                       if a in k]}


def step2_choice(folder, spec, backbone):
    """Step 2's readouts, in the extraction spec's order (decision 12a),
    read from the records; refused until step 2 is complete (step2_result)
    and for a text backbone."""
    refuse_text_backbone(spec, backbone)
    return step2_result(read_records(folder), spec, backbone)["choice"]


def step2_scorer(spec, job, vectors, folder, provenance, device="cpu"):
    """score(cfg) -> (record, reused): run_trial on the step2 step (step 2's
    configurations are all on the direct route)."""
    def score(cfg):
        return run_trial(cfg, "step2", spec, job, vectors, folder,
                         provenance, device)
    return score


def run_step2(spec, backbone, folder, score, log=None):
    """Step 2 (decision 12a): every step-2 configuration not yet scored on
    the job, in step2_configs order, recorded as the backbone's next trial
    by score(cfg) (step2_scorer); step 1's configuration returns its
    record. Resumes by the same call. Refused: a text backbone, a complete
    backbone, and step 1 not yet recorded (the procedure's order).
    -> {"scored", "reused"}"""
    refuse_text_backbone(spec, backbone)
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise SearchError(f"{folder}: this backbone's search is complete")
    default = spec.default(backbone)
    if not any(r["step"] == "step1" and r["job"] == spec.job
               and r["config"] == default for r in read_records(folder)):
        raise SearchError("step 1 first: its record is not in the folder")
    done = {"scored": 0, "reused": 0}
    for cfg in step2_configs(spec, backbone):
        rec, reused = score(cfg)
        done["reused" if reused else "scored"] += 1
        if log:
            log(f"{'reused' if reused else 'scored'} trial {rec['trial']}: "
                f"{cfg['readout']}, {cfg['centring']}/{cfg['scaling']}, "
                f"balanced area {rec['scores']['mean_balanced']:.4f}")
    return done


# ------------------------------------------------------------------ reruns
def rerun_path(folder, trial, cid):
    """<folder>/reruns/<trial, 5 digits>_<config id>.json (point 2)."""
    return os.path.join(folder, "reruns", f"{trial:05d}_{cid}.json")


def read_reruns(folder):
    """Every rerun of a backbone, in the order of the trials rerun. Each
    file checked: its name is its trial and its id, its id its
    configuration's; a trial rerun twice is refused."""
    out = []
    rdir = os.path.join(folder, "reruns")
    if not os.path.isdir(rdir):
        return out
    for name in sorted(os.listdir(rdir)):
        if name.endswith(".part"):
            continue
        with open(os.path.join(rdir, name), encoding="utf-8") as fh:
            rec = json.load(fh)
        if name != os.path.basename(rerun_path(folder, rec["rerun_of"],
                                               rec["config_id"])):
            raise SearchError(f"reruns/{name}: holds a rerun of trial "
                              f"{rec['rerun_of']}, configuration "
                              f"{rec['config_id'][:12]}...")
        if config_id(rec["config"]) != rec["config_id"]:
            raise SearchError(f"reruns/{name}: config_id does not match its "
                              "configuration")
        out.append(rec)
    nums = [r["rerun_of"] for r in out]
    if len(set(nums)) != len(nums):
        raise SearchError(f"{rdir}: a trial rerun twice")
    return out


def trial_rescorer(spec, job, vectors, device="cpu", route=None):
    """rescore(cfg) -> (decision 5's numbers, timings): the configuration
    scored from scratch (vectors read and processed, every draw and k),
    never through run_trial's lookup of a configuration already scored.
    `route`: the job's tree route (job_route), for tree configurations."""
    def rescore(cfg):
        check_config(cfg, spec)
        refuse_text_backbone(spec, cfg["backbone"])
        t0 = time.time()
        start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        X = vectors(cfg, job)
        t1 = time.time()
        scores, secs = score_trial(cfg, spec, job, X, device, route)
        t2 = time.time()
        return scores, {"vectors_s": t1 - t0, "rule_and_score_s": t2 - t1,
                        "per_k_s": {str(k): v for k, v in secs.items()},
                        "start": start,
                        "end": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime())}
    return rescore


def rerun_trial(rec, folder, provenance, rescore):
    """Rerun one recorded, scored trial (decision 12b, M5; point 2): its
    configuration rescored by rescore(cfg) (trial_rescorer) and written to
    reruns/<trial>_<config id>.json via .part, never into trials/. A trial
    already rerun returns that rerun. Refused: a repeat (it holds no
    numbers), a complete backbone. -> (rerun record, reused)"""
    if "repeat_of" in rec:
        raise SearchError(f"trial {rec['trial']} is a repeat (no numbers): "
                          f"rerun trial {rec['repeat_of']}")
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise SearchError(f"{folder}: this backbone's search is complete")
    for r in read_reruns(folder):
        if r["rerun_of"] == rec["trial"]:
            return r, True
    scores, timings = rescore(rec["config"])
    out = {"rerun_of": rec["trial"], "step": rec["step"], "job": rec["job"],
           "config": rec["config"], "config_id": rec["config_id"],
           "scores": _lists(scores), "timings": timings,
           "provenance": provenance}
    path = rerun_path(folder, rec["trial"], rec["config_id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = json.dumps(out, sort_keys=True, indent=1, ensure_ascii=True,
                      allow_nan=False)
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text + "\n")
    os.replace(path + ".part", path)
    return out, False


def rerun_differs(orig, rerun):
    """M5 for one trial: the draws whose balanced or per-crop area differs
    from the original's (exact equality, decision 4d). -> [(area, draw)]"""
    out = []
    for key in ("areas_balanced", "areas_crop"):
        a, b = orig["scores"][key], rerun["scores"][key]
        if len(a) != len(b):
            out.append((key, "length"))
            continue
        out += [(key, i) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return out


def setting_values(cfg, space, no_tree):
    """A configuration's (parameter, value) pairs under the search's
    encoding (decision 11a), keeping the values in the space: a step-1 or
    step-2 readout not among the three kept adds none."""
    rule = cfg["rule"]

    def get(name):
        if name == "rule":
            return rule["name"]
        if name.startswith(rule["name"] + "_"):
            return rule[name[len(rule["name"]) + 1:]]
        return cfg[name]
    return {(k, v) for k, v in _walk(get, no_tree).items()
            if v in space[k]}


def rerun_set(records, winner_trial, space, no_tree):
    """Decision 12b's reruns as agreed on 9 December (point 5): the winner,
    then the scored trials in trial order (repeats passed over), each taken
    only if it brings a value not yet covered, until every value the scored
    trials hold is covered. -> (trials to rerun, in that order; number of
    values covered; the space's values no scored trial holds, sorted)"""
    scored = [r for r in records if "repeat_of" not in r]
    vals = {r["trial"]: setting_values(r["config"], space, no_tree)
            for r in scored}
    target = set().union(*vals.values())
    chosen, cov = [winner_trial], set(vals[winner_trial])
    for r in scored:
        if cov >= target:
            break
        if vals[r["trial"]] - cov:
            chosen.append(r["trial"])
            cov |= vals[r["trial"]]
    every = {(k, v) for k, lst in space.items() for v in lst}
    never = sorted(every - target, key=lambda kv: (kv[0], str(kv[1])))
    return chosen, len(target), never


# ------------------------------------------------------------------ winner
def winner_predictions(cfg, spec, job, X, route, device="cpu"):
    """The winner's per-query record (decision 5; point 3): for every draw,
    k and query, the top-5 species with their probabilities (decision 10,
    species_log_probabilities) and, at each route rank above species, the
    taxon with the most probability in total (9d's summed reading).
    `route` (job_route) gives the taxa on both routes. -> (columns, rows),
    rows in draw, k, query order."""
    graph = _graph(cfg, spec, X, device)
    tree = cfg["route"] == "tree"
    ranks = spec.route_ranks[:-1]
    taxa = [route.taxa(i) for i in range(len(ranks))]
    cols = (["draw", "k", "key", "species", "deployment"]
            + [f"top{i}" for i in range(1, 6)]
            + [f"p{i}" for i in range(1, 6)]
            + [f"{r}_summed" for r in ranks])
    rows = []
    for d, dr in enumerate(job.draws):
        for k in job.ks:
            S, P = _scores(cfg, spec, job, X, d, k, graph, route, device)
            order = classify.ranked(S, P, neg_inf=tree)
            lp = species_log_probabilities(cfg, S, k)
            top = order[:, :5]
            p = np.exp(np.take_along_axis(lp, top, 1))
            summed = [metrics.rank_predictions(lp, order, tx)[0]
                      for tx, _ in taxa]
            for i in range(len(top)):
                rows.append(
                    [d, k, job.pool_keys[dr["q_rows"][i]],
                     job.species[dr["q_true"][i]], dr["q_dep"][i]]
                    + [job.species[c] for c in top[i]]
                    + [repr(float(x)) for x in p[i]]
                    + [names[s[i]] for s, (_, names) in zip(summed, taxa)])
    return cols, rows


def trial_predictor(spec, job, vectors, device="cpu", route=None):
    """predict(cfg) -> (rank recall, (columns, rows)): rank_scores (part 2)
    and winner_predictions, on the configuration's vectors."""
    def predict(cfg):
        X = vectors(cfg, job)
        return (rank_scores(cfg, spec, job, X, route, device),
                winner_predictions(cfg, spec, job, X, route, device))
    return predict


def _probability_note(cfg, spec):
    """How the winner's probabilities were made (decision 10; part 2)."""
    name, tree = cfg["rule"]["name"], cfg["route"] == "tree"
    if name == "prototype":
        T, when = (cfg["rule"]["T"] if tree else T_REPORT), "every k"
    elif name == "lda":
        T, when = LDA_K1_T, "k = 1 only (nearest prototype there)"
    else:
        T, when = None, None
    return {"rule": name, "route": cfg["route"],
            "form": spec.raw["probabilities"][name],
            "tree": "summed log-probabilities along each path" if tree
            else None, "prototype_T": T, "T_applies": when}


def _write_part(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".part", "wb") as fh:
        fh.write(data)
    os.replace(path + ".part", path)


def predictions_bytes(cols, rows):
    """predictions.csv.gz's bytes: gzip with no name and time 0, so the same
    rows always give the same bytes (and sha256)."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    w.writerows(rows)
    out = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    return out.getvalue()


def write_winner(folder, spec, win, ties, rank, cols, rows, provenance):
    """<folder>/winner/ (point 3): predictions.csv.gz, then winner.json
    holding its sha256, each via .part. -> winner.json's sha256."""
    wdir = os.path.join(folder, "winner")
    pred = predictions_bytes(cols, rows)
    _write_part(os.path.join(wdir, "predictions.csv.gz"), pred)
    s = win["scores"]
    doc = {"trial": win["trial"], "step": win["step"], "job": win["job"],
           "config": win["config"], "config_id": win["config_id"],
           "scores": {k: s[k] for k in ("mean_balanced", "sd_balanced",
                                        "mean_crop", "sd_crop",
                                        "areas_balanced", "areas_crop")},
           "ties": [{"trial": t["trial"], "config_id": t["config_id"],
                     "mean_balanced": t["scores"]["mean_balanced"]}
                    for t in ties],
           "probabilities": _probability_note(win["config"], spec),
           "rank_recall": {r: {reading: _lists(v)
                               for reading, v in by.items()}
                           for r, by in rank.items()},
           "rank_recall_averaged": spec.raw["record"]["rank_recall_averaged"],
           "predictions": {"file": "predictions.csv.gz",
                           "sha256": hashlib.sha256(pred).hexdigest(),
                           "rows": len(rows), "columns": cols},
           "provenance": provenance}
    text = (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")
    _write_part(os.path.join(wdir, "winner.json"), text)
    return hashlib.sha256(text).hexdigest()


# ---------------------------------------------------------- checks M1-M6
def m1_problems(records, reruns, spec, provenance):
    """M1: every record valid as 7c reads it (read_records has read it; a
    scored record holds decision 5's numbers in their shapes, its means and
    SDs those of its areas), and every record and rerun made with a clean
    tree, at this commit, with this set of library versions, spec and
    inputs."""
    out = []
    n, nk = spec.n_draws, len(spec.ks)
    for r in records + reruns:
        what = (f"rerun of trial {r['rerun_of']}" if "rerun_of" in r
                else f"trial {r['trial']}")
        p = r.get("provenance") or {}
        if p.get("dirty") is not False:
            out.append(f"{what}: made with uncommitted changes")
        for key in PROV_SAME:
            if p.get(key) != provenance.get(key):
                out.append(f"{what}: {key} differs from this run's")
        if "repeat_of" in r:
            continue
        s = r.get("scores") or {}
        for key, nd in SCORE_SHAPES.items():
            try:
                a = np.asarray(s[key], dtype=float)
            except (KeyError, TypeError, ValueError):
                a = None
            if a is None or a.ndim != nd or a.shape[:2] != (n, nk)[:nd] \
                    or not np.isfinite(a).all():
                out.append(f"{what}: {key} missing or not {nd}-d over "
                           f"{n} draws")
                break
        else:
            for key, area in (("balanced", "areas_balanced"),
                              ("crop", "areas_crop")):
                a = np.asarray(s[area], np.float64)
                if s.get(f"mean_{key}") != float(a.mean()) or \
                        s.get(f"sd_{key}") != float(a.std(ddof=1)):
                    out.append(f"{what}: mean or SD of {area} not its "
                               "areas'")
        if "rerun_of" not in r and not r.get("timings"):
            out.append(f"{what}: no timings")
    return out


def m2_problems(records, spec, backbone):
    """M2: trial numbers 0, 1, ...; every record on the spec's job and this
    backbone; trial 0 step 1, then step 2's other configurations in
    step2_configs order, then the search's asks and nothing else; step 2
    complete; exactly the spec's 500 asks."""
    out = []
    if [r["trial"] for r in records] != list(range(len(records))):
        out.append("trial numbers are not 0, 1, 2, ...")
    for r in records:
        if r["job"] != spec.job or r["config"]["backbone"] != backbone:
            out.append(f"trial {r['trial']}: not {backbone} on {spec.job}")
    default = config_id(spec.default(backbone))
    want = [("step1", default)] + [("step2", config_id(c))
                                   for c in step2_configs(spec, backbone)
                                   if config_id(c) != default]
    got = [(r["step"], r["config_id"]) for r in records[:len(want)]]
    if got != want:
        bad = next((i for i, (g, w) in enumerate(zip(got, want)) if g != w),
                   len(got))
        out.append(f"steps 1-2 not as step2_configs gives them (first "
                   f"difference at trial {bad})")
    rest = records[len(want):]
    if any(r["step"] != "search" for r in rest):
        out.append("a record other than a search ask after step 2")
    asks = sum(r["step"] == "search" for r in records)
    if asks != spec.search["trials"]:
        out.append(f"{asks} search asks, not {spec.search['trials']}")
    try:
        step2_result(records, spec, backbone)
    except SearchError as e:
        out.append(f"step 2: {e}")
    return out


def m3_problems(records, spec, backbone, space):
    """M3: every search ask replayed whole (decisions 11c, 11b amended): the
    study rebuilt from the history before it, a sampler seeded for its ask,
    the suggestion asked again. Not replaced: it must equal the record's
    parameters and not be in that history. Replaced: it must equal
    `replaced.params` and be the configuration of `replaced.repeat_of` in
    that history; then draws 1 .. `replaced.draws` replayed, every one but
    the last in the history, the last equal to the record's parameters and
    not in it. search_history first checks each record's driver fields
    (asks, seeds, readouts equal to step 2's choice, parameters,
    `replaced`'s form). Stops at the first difference."""
    try:
        hist = search_history(records, spec, backbone, space)
    except SearchError as e:
        return [str(e)]
    no_tree = spec.space["tree_route"]["not_for_rules"]
    taken = {}                       # config id -> trial, the history so far
    for n, (rec, params, _) in enumerate(hist):
        where = f"ask {n} (trial {rec['trial']})"
        study = rebuild_study([(p, v) for _, p, v in hist[:n]], space)
        study.sampler = tpe_sampler(spec, backbone, n)
        sugg = ask_params(study, space, no_tree)
        sid = config_id(decode(sugg, backbone))
        r = rec["search"].get("replaced")
        if r is None:
            if sugg != params:
                return [f"{where}: the replayed suggestion differs from the "
                        "record's"]
            if sid in taken:
                return [f"{where}: its suggestion was trial {taken[sid]}'s "
                        "configuration, already in the history, and was not "
                        "replaced"]
        else:
            if sugg != r["params"]:
                return [f"{where}: the replayed suggestion differs from the "
                        "one recorded as replaced"]
            if taken.get(sid) != r["repeat_of"]:
                return [f"{where}: the replaced suggestion was not trial "
                        f"{r['repeat_of']}'s configuration in the history"]
            for draw in range(1, r["draws"] + 1):
                p = replacement_draw(spec, backbone, n, draw, space, no_tree)
                new = config_id(decode(p, backbone)) not in taken
                if draw < r["draws"] and new:
                    return [f"{where}: replacement draw {draw} was not in the "
                            "history, so it should have been taken"]
                if draw == r["draws"] and (p != params or not new):
                    return [f"{where}: replacement draw {draw} is not the "
                            "record's configuration, new to the history"]
        taken[rec["config_id"]] = rec["trial"]
    return []


def m4_problems(records):
    """M4: every repeat names the earliest scored trial of its configuration
    on its job, with the same configuration; no configuration scored twice
    in trials/ (decision 11b); no configuration twice among the search's
    records (11b amended: so every repeat reuses a step-1 or step-2 trial,
    and the search's 500 asks are 500 distinct configurations)."""
    out, first, searched = [], {}, {}
    for r in records:
        key = (r["job"], r["config_id"])
        o = first.get(key)
        if "repeat_of" in r:
            if o is None or o["trial"] != r["repeat_of"] or \
                    o["config"] != r["config"]:
                out.append(f"trial {r['trial']}: not a repeat of the earliest "
                           "scored trial of its configuration")
        elif o is not None:
            out.append(f"trial {r['trial']}: trial {o['trial']}'s "
                       "configuration scored again")
        else:
            first[key] = r
        if r["step"] == "search":
            if key in searched:
                out.append(f"trial {r['trial']}: trial {searched[key]}'s "
                           "configuration again in the search")
            else:
                searched[key] = r["trial"]
    return out


def m5_problems(records, reruns, chosen):
    """M5: every trial of the rerun set rerun, and every rerun in reruns/
    (the set and any made by --rerun) equal to its original in both areas
    in every draw, exactly."""
    out = []
    by = {r["trial"]: r for r in records}
    done = {r["rerun_of"]: r for r in reruns}
    for t in chosen:
        if t not in done:
            out.append(f"trial {t}: in the rerun set, not rerun")
    for t, rr in sorted(done.items()):
        o = by.get(t)
        if o is None or "repeat_of" in o or o["config_id"] != rr["config_id"]:
            out.append(f"rerun of trial {t}: no scored trial of its "
                       "configuration")
            continue
        diff = rerun_differs(o, rr)
        if diff:
            out.append(f"rerun of trial {t}: differs at {diff}")
    return out


def index_problems(folder, records):
    """M6's first part: trials_index.csv as written equals the index
    recomputed from the JSON files."""
    path = os.path.join(folder, "trials_index.csv")
    if not os.path.exists(path):
        return ["trials_index.csv missing"]
    with open(path, encoding="utf-8", newline="") as fh:
        disk = fh.read()
    return [] if disk == index_text(records) else [
        "trials_index.csv differs from the JSON files"]


def m6_problems(folder, records, spec, win, ties, winner_sha):
    """M6: trials_index.csv, the winner and the ties as written equal those
    recomputed from the JSON files; winner/ as written (its hash, the
    predictions file's hash)."""
    out = index_problems(folder, records)
    w2, t2 = winner_and_ties(folder, spec.job,
                             spec.raw["ties"]["threshold_se"], spec.n_draws)
    if (w2["trial"], [t["trial"] for t in t2]) != \
            (win["trial"], [t["trial"] for t in ties]):
        out.append("the winner or ties differ when recomputed")
    wdir = os.path.join(folder, "winner")
    try:
        with open(os.path.join(wdir, "winner.json"), "rb") as fh:
            raw = fh.read()
        doc = json.loads(raw)
        with open(os.path.join(wdir, "predictions.csv.gz"), "rb") as fh:
            pred = fh.read()
    except (OSError, ValueError) as e:
        return out + [f"winner/: {e}"]
    if hashlib.sha256(raw).hexdigest() != winner_sha:
        out.append("winner/winner.json differs from the one written")
    if (doc.get("trial"), doc.get("config_id"),
            [t["trial"] for t in doc.get("ties", [])]) != \
            (w2["trial"], w2["config_id"], [t["trial"] for t in t2]):
        out.append("winner/winner.json's winner or ties differ from those "
                   "recomputed")
    if hashlib.sha256(pred).hexdigest() != \
            (doc.get("predictions") or {}).get("sha256"):
        out.append("winner/predictions.csv.gz differs from its hash")
    return out


# ---------------------------------------------------------------- manifest
def _counts(records, spec, s2):
    scored = [r for r in records if "repeat_of" not in r]
    srch = [r for r in records if r["step"] == "search"]

    def key(r):
        return f"{r['config']['rule']['name']}/{r['config']['route']}"
    return {"step2_configurations": s2["configurations"],
            "search_asks": len(srch),
            "search_scored": sum("repeat_of" not in r for r in srch),
            "search_step_reuses": sum("repeat_of" in r for r in srch),
            "search_replaced": {
                "random_phase": sum("replaced" in r["search"] and
                                    r["search"]["ask"] <
                                    spec.search["random_trials"]
                                    for r in srch),
                "tpe_phase": sum("replaced" in r["search"] and
                                 r["search"]["ask"] >=
                                 spec.search["random_trials"]
                                 for r in srch)},
            "distinct_configurations_in_search":
                len({r["config_id"] for r in srch}),
            "distinct_configurations": len({r["config_id"] for r in scored}),
            "trials": len(records),
            "scored_trials_by_rule_and_route":
                dict(sorted(Counter(map(key, scored)).items())),
            "search_asks_by_rule_and_route":
                dict(sorted(Counter(map(key, srch)).items()))}


def _timing(records):
    scored = [r for r in records if "repeat_of" not in r]
    by = defaultdict(list)
    for r in scored:
        t = r["timings"]
        by[f"{r['config']['rule']['name']}/{r['config']['route']}"].append(
            t["vectors_s"] + t["rule_and_score_s"])
    every = [x for v in by.values() for x in v]
    return {"seconds_per_trial_by_rule_and_route": {
                k: {"trials": len(v), "mean": float(np.mean(v)),
                    "median": float(np.median(v)), "total": float(np.sum(v))}
                for k, v in sorted(by.items())},
            "scored_trials": len(every),
            "mean_s_per_trial": float(np.mean(every)),
            "total_gpu_hours": float(np.sum(every)) / 3600.0,
            "budget": BUDGET}


def _sensitivity(records, win, ties):
    """Decision 1's items for this backbone: the winner's per-crop area,
    its rank by per-crop area among the distinct configurations (1 = best),
    and whether the best by per-crop area is the winner or tied with it."""
    scored = [r for r in records if "repeat_of" not in r]
    wc = win["scores"]["mean_crop"]
    best = sorted(scored, key=lambda r: (-r["scores"]["mean_crop"],
                                         r["trial"]))[0]
    near = {win["trial"]} | {t["trial"] for t in ties}
    return {"winner_mean_crop": wc,
            "winner_rank_by_crop": 1 + sum(r["scores"]["mean_crop"] > wc
                                           for r in scored),
            "best_by_crop": {"trial": best["trial"],
                             "config_id": best["config_id"],
                             "mean_crop": best["scores"]["mean_crop"]},
            "best_by_crop_is_winner_or_tied": best["trial"] in near}


def _fail(folder, report, log):
    path = os.path.join(folder, FAILED)
    _write_part(path, (json.dumps(report, sort_keys=True, indent=1,
                                  ensure_ascii=True, allow_nan=False)
                       + "\n").encode("ascii"))
    if log:
        for k, v in report["checks"].items():
            log(f"{k}: {'pass' if v['passed'] else 'FAIL'} "
                f"{'; '.join(v['problems'][:3])}")
    return {"passed": False, "path": path, "report": report}


def close_search(spec, backbone, folder, provenance, rescore, predict,
                 log=None):
    """The search manifest (decision 12b; points 2, 3 and 5): run once a
    backbone's 500 asks are recorded, and resumed by the same call.

    M1-M4 and the index part of M6 first; only if they pass, the reruns
    (rerun_set, by rescore(cfg), trial_rescorer; reruns already made are
    kept), M5, the winner's record (predict(cfg), trial_predictor) and M6.
    If every check passes, search_manifest.json is written via .part and
    closes the folder; otherwise search_manifest.failed.json, and the
    backbone is refused from then on (a check that fails is examined, never
    run again until it passes). Refused: a text backbone; a complete
    backbone; one with a failed manifest; an Optuna version other than the
    spec's (M3 replays with it). .part files are discarded first.
    -> {"passed", "path", "report"}"""
    import optuna
    refuse_text_backbone(spec, backbone)
    if os.path.exists(os.path.join(folder, MANIFEST)):
        raise SearchError(f"{folder}: this backbone's search is complete")
    if os.path.exists(os.path.join(folder, FAILED)):
        raise SearchError(f"{folder}: its manifest failed; examine {FAILED}")
    if optuna.__version__ != spec.search["optuna"]:
        raise SearchError(f"Optuna {optuna.__version__}, not the spec's "
                          f"{spec.search['optuna']} (decision 13)")
    try:
        asks = sum(r["step"] == "search" for r in read_records(folder))
    except (SearchError, KeyError, ValueError):
        asks = None                     # unreadable records: M1 reports it
    if asks is not None and asks < spec.search["trials"]:
        raise SearchError(f"the search is not finished: {asks} of "
                          f"{spec.search['trials']} asks recorded")
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    discarded = discard_parts(folder)
    checks = {m: {"passed": None, "problems": []} for m in
              ("M1", "M2", "M3", "M4", "M5", "M6")}
    report = {"backbone": backbone, "job": spec.job, "checks": checks,
              "provenance": dict(provenance, start=start),
              "discarded": discarded}

    def put(m, problems):
        checks[m] = {"passed": not problems, "problems": problems}
        return not problems
    try:
        records = read_records(folder)
        reruns = read_reruns(folder)
    except (SearchError, KeyError, ValueError) as e:
        put("M1", [f"records unreadable: {e}"])
        return _fail(folder, report, log)
    ok = put("M1", m1_problems(records, reruns, spec, provenance))
    ok &= put("M2", m2_problems(records, spec, backbone))
    if checks["M2"]["passed"]:
        s2 = step2_result(records, spec, backbone)
        space = search_space(spec, backbone, s2["choice"])
        ok &= put("M3", m3_problems(records, spec, backbone, space))
    ok &= put("M4", m4_problems(records))
    if index_problems(folder, records):
        ok = put("M6", index_problems(folder, records))
    if not ok:
        return _fail(folder, report, log)
    win, ties = winner_and_ties(folder, spec.job,
                                spec.raw["ties"]["threshold_se"], spec.n_draws)
    no_tree = spec.space["tree_route"]["not_for_rules"]
    chosen, covered, never = rerun_set(records, win["trial"], space, no_tree)
    by = {r["trial"]: r for r in records}
    for t in chosen:
        rr, reused = rerun_trial(by[t], folder, provenance, rescore)
        if log:
            log(f"rerun of trial {t}: {'kept' if reused else 'made'}")
    reruns = read_reruns(folder)
    ok = put("M1", m1_problems(records, reruns, spec, provenance))
    ok &= put("M5", m5_problems(records, reruns, chosen))
    report["reruns"] = {"trials": chosen, "values_covered": covered,
                        "values_never_scored": [list(v) for v in never],
                        "other_reruns": [r["rerun_of"] for r in reruns
                                         if r["rerun_of"] not in chosen]}
    if not ok:
        return _fail(folder, report, log)
    rank, (cols, rows) = predict(win["config"])
    wsha = write_winner(folder, spec, win, ties, rank, cols, rows,
                        provenance)
    if not put("M6", m6_problems(folder, records, spec, win, ties, wsha)):
        return _fail(folder, report, log)
    s = win["scores"]
    report.update({
        "spec_version": spec.raw["version"],
        "counts": _counts(records, spec, s2),
        "step2": s2,
        "winner": {"trial": win["trial"], "step": win["step"],
                   "config": win["config"], "config_id": win["config_id"],
                   **{k: s[k] for k in ("mean_balanced", "sd_balanced",
                                        "mean_crop", "sd_crop")}},
        "ties": [{"trial": t["trial"], "config_id": t["config_id"],
                  "mean_balanced": t["scores"]["mean_balanced"],
                  "sd_balanced": t["scores"]["sd_balanced"]} for t in ties],
        "sensitivity": _sensitivity(records, win, ties),
        "timing": _timing(records),
        "winner_record_sha256": wsha})
    report["provenance"]["end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                time.gmtime())
    path = os.path.join(folder, MANIFEST)
    _write_part(path, (json.dumps(report, sort_keys=True, indent=1,
                                  ensure_ascii=True, allow_nan=False)
                       + "\n").encode("ascii"))
    if log:
        log(f"all checks pass: {path}")
    return {"passed": True, "path": path, "report": report}
