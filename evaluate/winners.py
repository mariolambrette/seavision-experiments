"""The v3 winners (schedule WP27; project doc "WP27 config decisions", points
1-7, 17 December 2026; experiments/v3_winners/spec.yaml).

  choose   once every search and every text step is closed: the three
           backbones whose image-only winners have the highest mean balanced
           area on validation, written to chosen.json (committed by hand; no
           scores) and, with the scores, to choice.json (point 2)
  lock     test scoring refused unless chosen.json as committed equals a
           fresh choice, and the winners' spec is the one that was there when
           each search ran (point 2)
  jobs     the tests: `main`, main-test as the search reads a job; `k1` ...
           `k100`, at each k every species usable there; `k100_curve`, the 33
           at every k. Each is a job of its own for the search's code, so the
           classes, priors, tree route and ties follow its species; all share
           main-test's pool (point 3)
  score    a backbone's results (text_off, its winner; for a text backbone
           also text_on, its best blend, and names_only, its best zero-shot;
           point 4), by the search's and the text step's own functions: first
           on validation, where every number must equal the one stored, then
           once on each test (point 5)
  close    checks W1-W6, then winners_manifest.json, which closes the folder
           (point 6)
  summary  once every backbone is closed: validation and test side by side

evaluate/search.py and evaluate/text_step.py are used, never changed (point
1). Test scores choose nothing, and none is logged before the checks pass.

One folder per backbone (experiments/v3_winners/README.md):

  validation.json                     the rescoring on validation
  scores/<result>_<test>.json         one scoring; its presence means done
  predictions/<result>_<test>.csv.gz  its per-crop record
  winners_manifest.json               or winners_manifest.failed.json
"""
from __future__ import annotations

import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import statistics
import subprocess
import time
from collections import defaultdict

import numpy as np

from evaluate import classify, metrics
from evaluate import search as S
from evaluate import text_step as X
from evaluate.draws import DRAW_COLUMNS, SPECIES_COLUMNS, _csv_rows, \
    sha256_file, species_sort

RESULTS = ("text_off", "text_on", "names_only")
CHOSEN, TABLE = "chosen.json", "choice.json"
VALIDATION = "validation.json"
MANIFEST = "winners_manifest.json"
FAILED = "winners_manifest.failed.json"
SUMMARY = ("summary.csv", "summary.json")
CHECKS = ("W1", "W2", "W3", "W4", "W5", "W6")
CURVE = "k100_curve"
# W1: every record shares these with the run that closes the folder
SAME = ("commit", "versions", "spec_sha256", "search_spec_sha256",
        "inputs_sha256")

# ------------------------------------------------- what this code implements
# The spec's sections must equal these; the species counts (None here) are
# read from the spec and checked against the draws.
CHOOSE = {
    "from": "every_backbone_of_the_extraction_spec",
    "needs": ["search_manifest", "text_step_manifest"],
    "winner": "image_only", "score": "mean_balanced_area", "keep": 3,
    "equal_means": "extraction_spec_order", "tied_with_third": "reported",
    "per_crop": "reported", "committed": CHOSEN,
    "committed_holds": ["chosen", "tied_with_third", "configurations",
                        "manifest_sha256"],
    "table": TABLE, "rule_first": "this_spec_unchanged_since_each_search"}
TEST = {
    "only_if": "chosen_json_committed_and_equal_to_a_fresh_choice",
    "results": {"every_backbone": ["text_off"],
                "text_backbones": ["text_on", "names_only"]},
    "first": "rescored_on_validation", "scored": "once",
    "printed": "after_every_check_passes",
    "tests": {"main": {"job": "main-test", "species": None},
              "per_k": {"job": "additional-test", "species": None,
                        "area": "none"},
              CURVE: {"job": "additional-test", "species": None,
                      "ks": [1, 5, 20, 50, 100], "area": "none"}},
    "candidates": "the_species_of_the_test",
    "pool": "every_ozfish_crop_of_the_test_partition", "chooses": "nothing"}
RECORD = {
    "per_crop": "as_the_search_winners",
    "per_species": ["recall_balanced", "recall_per_crop"],
    "per_draw": ["macro_recall_balanced", "macro_recall_per_crop",
                 "top3_recall_balanced", "rank_recall"],
    "over_draws": ["mean", "sd"], "manifest": MANIFEST,
    "manifest_checks": ["W1_records", "W2_complete", "W3_lock",
                        "W4_validation", "W5_recount", "W6_files"],
    "recount_tolerance": 1e-12, "summary": list(SUMMARY)}


class WinnersError(S.SearchError):
    pass


class Spec:
    """The winners' spec, read strictly and checked against what this code
    implements, with the search spec it names (`search`). `root`: the
    repository they sit in."""

    def __init__(self, path, root):
        from splits.spec import load_yaml_strict
        s = load_yaml_strict(path)
        self.raw, self.path, self.root = s, path, root
        self.sha256 = sha256_file(path)
        self.relpath = os.path.relpath(path, root).replace(os.sep, "/")
        if set(s) != {"spec_format", "version", "decided", "inputs",
                      "choose", "test", "record"} or \
                set(s["inputs"]) != {"search_spec"}:
            raise WinnersError("winners' spec: sections missing or extra")
        shown = copy.deepcopy(s)
        try:
            tests = shown["test"]["tests"]
            self.n_species = {t: tests[t]["species"] for t in tests}
            for t in tests:
                tests[t]["species"] = None
        except (KeyError, TypeError) as e:
            raise WinnersError(f"winners' spec, test.tests: {e!r}") from e
        for sec, want in (("choose", CHOOSE), ("test", TEST),
                          ("record", RECORD)):
            if shown[sec] != want:
                raise WinnersError(f"winners' spec {sec!r} is not what this "
                                   "code implements")
        self.search = S.Spec(os.path.join(root, s["inputs"]["search_spec"]),
                             root)
        score, tests = self.search.raw["score"], s["test"]["tests"]
        if tests["main"]["job"] != score["test_job"] or {
                tests[t]["job"] for t in ("per_k", CURVE)} != {
                    score["additional_job"]}:
            raise WinnersError("winners' spec: the tests' jobs are not the "
                               "search spec's")
        self.ks = list(self.search.jobs[score["additional_job"]]["ks"])
        if tests[CURVE]["ks"] != self.ks or \
                list(self.n_species["per_k"]) != self.ks:
            raise WinnersError("winners' spec: the additional tests' ks are "
                               "not the draws spec's")
        self.tests = ["main"] + [f"k{k}" for k in self.ks] + [CURVE]

    def expected(self, test):
        """A test's number of species (the spec's)."""
        if test in self.n_species:
            return self.n_species[test]
        return self.n_species["per_k"][int(test[1:])]

    def results(self, backbone):
        text = backbone in self.search.rules["text_backbones"]
        return list(RESULTS) if text else [RESULTS[0]]


# --------------------------------------------------------------------- git
def normalised(data):
    """A file's bytes with line endings normalised and no final newline."""
    return data.replace(b"\r\n", b"\n").rstrip(b"\n")


def committed(root, commit, relpath):
    """A file's bytes as they are at a commit (or HEAD)."""
    if commit != "HEAD" and not re.fullmatch("[0-9a-f]{40}", str(commit)):
        raise WinnersError(f"{commit!r} is not a commit")
    r = subprocess.run(["git", "show", f"{commit}:{relpath}"], cwd=root,
                       capture_output=True)
    if r.returncode != 0:
        raise WinnersError(f"{relpath} is not in the repository at {commit}")
    return r.stdout


def rule_problems(spec, found):
    """The rule came first (point 2): the winners' spec now is the one that
    was there at the commit each search and each text step ran from."""
    with open(spec.path, "rb") as fh:
        now = normalised(fh.read())
    out = []
    for b, f in found.items():
        for what, commit in f["commits"].items():
            try:
                then = normalised(committed(spec.root, commit, spec.relpath))
            except WinnersError as e:
                out.append(f"{b}, {what}: {e}")
                continue
            if then != now:
                out.append(f"{b}, {what}: {spec.relpath} has changed since "
                           f"its commit {commit[:7]}")
    return out


# ------------------------------------------------------------------ choose
def _closed(folder, manifest, failed, what):
    """A closed folder's manifest -> (its path, its content)."""
    path = os.path.join(folder, manifest)
    if not os.path.exists(path):
        raise WinnersError(f"its {what} " + (
            f"failed its checks ({failed})" if os.path.exists(
                os.path.join(folder, failed)) else "is not finished"))
    return path, X.read_json(path)


def finished(spec, run, backbone):
    """One backbone's validation results, from its closed folders: the
    search's winner (text_step.load_winner: manifest passed, this spec, its
    hashes agreeing) and, for a text backbone, the text step's best blend and
    best zero-shot (its manifest passed, this spec, made on this search
    manifest, its hashes agreeing). `run`: the search's run.yaml.
    -> {"records": {result: trial record}, "sha256": {manifest: sha256},
    "commits": {step: commit}, "crop": the best trial by per-crop area}"""
    ss = spec.search
    folder = os.path.join(run["out"], backbone)
    path, man = _closed(folder, S.MANIFEST, S.FAILED, "search")
    win = X.load_winner(ss, backbone, folder)
    out = {"records": {"text_off": win},
           "sha256": {"search_manifest_sha256": sha256_file(path)},
           "commits": {"search": man["provenance"]["commit"]},
           "crop": man["sensitivity"]["best_by_crop"]}
    if len(spec.results(backbone)) == 1:
        return out
    folder = os.path.join(run["out_text"], backbone)
    path, man = _closed(folder, X.MANIFEST, X.FAILED, "text step")
    prov, res = man["provenance"], man["results"]
    if (man["backbone"], man["job"]) != (backbone, ss.job) or \
            not man["checks"] or \
            not all(c["passed"] for c in man["checks"].values()):
        raise WinnersError("its text step's manifest is another's, or its "
                           "checks did not all pass")
    if prov["spec_sha256"] != ss.sha256 or \
            prov["inputs_sha256"]["search_manifest_sha256"] != \
            out["sha256"]["search_manifest_sha256"] or \
            res["text_off"]["config_id"] != win["config_id"]:
        raise WinnersError("its text step was made with another spec or "
                           "another search")
    for which in RESULTS[1:]:
        r = res[which]
        if sha256_file(os.path.join(folder, which, "result.json")).lower() \
                != r["record_sha256"]:
            raise WinnersError(f"{which}/result.json differs from its "
                               "manifest's")
        rec = X.read_json(S.trial_path(folder, r["trial"], r["config_id"]))
        if not (rec["config_id"] == r["config_id"]
                == S.config_id(rec["config"])) or \
                rec["config"] != r["config"] or \
                rec["scores"]["mean_balanced"] != r["mean_balanced"]:
            raise WinnersError(f"{which}: its trial and its manifest "
                               "disagree")
        out["records"][which] = rec
    out["sha256"]["text_step_manifest_sha256"] = sha256_file(path)
    out["commits"]["text step"] = prov["commit"]
    return out


def all_finished(spec, run):
    """finished() for every backbone of the extraction spec, in its order;
    refused, naming every one that is not ready, unless all are."""
    found, bad = {}, []
    for b in spec.search.backbones:
        try:
            found[b] = finished(spec, run, b)
        except (S.SearchError, OSError, KeyError, ValueError) as e:
            bad.append(f"{b}: {e if isinstance(e, S.SearchError) else repr(e)}")
    if bad:
        raise WinnersError("every search and text step must be finished and "
                           "passed first: " + "; ".join(bad))
    return found


def choose(spec, found):
    """The choice (point 2), from all_finished's records alone.
    -> (chosen, table): what chosen.json holds (no scores, and no order of
    the backbones not chosen), and everything, scores included."""
    n, se = spec.search.n_draws, spec.search.raw["ties"]["threshold_se"]
    keep = spec.raw["choose"]["keep"]
    wins = [{"id": b, "order": i, "areas":
             f["records"]["text_off"]["scores"]["areas_balanced"]}
            for i, (b, f) in enumerate(found.items())]
    kept, tied = metrics.best_n(wins, keep, n, se)
    order = [t["id"] for t in metrics.best_n(wins, len(wins), n, se)[0]]
    crop = sorted(found, key=lambda b: (-found[b]["crop"]["mean_crop"],
                                        list(found).index(b)))[:keep]
    chosen = {
        "version": spec.raw["version"], "chosen": [t["id"] for t in kept],
        "tied_with_third": [t["id"] for t in tied],
        "backbones": {b: {**f["sha256"], "results": {
            r: {"config": rec["config"], "config_id": rec["config_id"]}
            for r, rec in f["records"].items()}} for b, f in found.items()}}
    table = {
        "chosen": chosen["chosen"], "tied_with_third":
        chosen["tied_with_third"], "order": order,
        "scores": {b: {r: {"trial": rec["trial"], "config": rec["config"],
                           **{k: rec["scores"][k] for k in (
                               "mean_balanced", "sd_balanced", "mean_crop",
                               "sd_crop", "areas_balanced", "areas_crop")}}
                       for r, rec in found[b]["records"].items()}
                   for b in order},
        "per_crop": {"chosen": crop, "same_three":
                     set(crop) == set(chosen["chosen"])}}
    return chosen, table


def chosen_path(spec):
    return os.path.join(os.path.dirname(spec.path), CHOSEN)


def write_choice(spec, found, out, provenance):
    """chosen.json beside the spec, to be committed by hand, and choice.json
    in the results. Refused if the rule was not there first, or if another
    choice is already written. -> (chosen, table)"""
    bad = rule_problems(spec, found)
    if bad:
        raise WinnersError("the rule must be there before the searches: "
                           + "; ".join(bad))
    chosen, table = choose(spec, found)
    path = chosen_path(spec)
    if os.path.exists(path):
        try:
            same = X.read_json(path) == chosen
        except ValueError:                  # not JSON
            same = False
        if not same:
            raise WinnersError(f"{path} holds another choice: examine it")
    S._write_part(os.path.join(out, TABLE),
                  X._bytes({**table, "provenance": provenance}))
    S._write_part(path, X._bytes(chosen))
    return chosen, table


def lock(spec, found):
    """Test scoring's lock (point 2): chosen.json as committed equals the
    choice worked out again from the searches, and the rule came first.
    -> (the choice, the committed file's sha256, normalised)"""
    raw = committed(spec.root, "HEAD", os.path.relpath(
        chosen_path(spec), spec.root).replace(os.sep, "/"))
    try:
        got = json.loads(raw)
    except ValueError as e:
        raise WinnersError(f"{CHOSEN} as committed is not JSON: {e}") from e
    if got != choose(spec, found)[0]:
        raise WinnersError(f"{CHOSEN} as committed is not the choice the "
                           "searches give")
    bad = rule_problems(spec, found)
    if bad:
        raise WinnersError("; ".join(bad))
    return got, hashlib.sha256(normalised(raw)).hexdigest().upper()


# -------------------------------------------------------------------- jobs
def check_draw_files(run, jobs):
    """The draws files read here, against the draws manifest's own hashes
    (the manifest itself is pinned by the search spec)."""
    want = X.read_json(os.path.join(run["draws"], "draws_manifest.json"))[
        "files_sha256"]
    for job in jobs:
        for name in ("draws.csv.gz", "species.csv"):
            if sha256_file(os.path.join(run["draws"], job, name)) != \
                    want.get(f"{job}/{name}"):
                raise WinnersError(f"draws {job}/{name} differs from the "
                                   "draws manifest")


def read_draws(run, job):
    """One draws job's files. -> ({species: (k_max, in the k = 100 set)},
    references {draw: {species: [(rank, key)]}}, queries {draw: [(key,
    species, deployment)]})"""
    folder = os.path.join(run["draws"], job)
    i, j = SPECIES_COLUMNS.index("k_max"), SPECIES_COLUMNS.index("in_k100_set")
    species = {r[0]: (int(r[i]), r[j] == "1") for r in _csv_rows(
        os.path.join(folder, "species.csv"),
        SPECIES_COLUMNS + S._attempts(folder))}
    refs = defaultdict(lambda: defaultdict(list))
    queries = defaultdict(list)
    for d, sp, role, rank, key, _pub, dep in _csv_rows(
            os.path.join(folder, "draws.csv.gz"), DRAW_COLUMNS):
        if sp not in species or role not in ("ref", "query"):
            raise WinnersError(f"{job}: species {sp!r}, role {role!r}")
        if role == "ref":
            refs[int(d)][sp].append((int(rank), key))
        else:
            queries[int(d)].append((key, sp, dep))
    return species, refs, queries


class SmallJob:
    """One test: a job as the search's code reads it (evaluate.search.Job),
    over the given species and ks of a draws job, with another job's pool.
    Every species needs references 1 .. max(ks) and queries in every draw;
    a crop is never both."""

    def __init__(self, name, read, species, ks, n_draws, pool_keys,
                 pool_surveys):
        _, refs, queries = read
        self.name, self.ks, self.n_draws = name, list(ks), n_draws
        self.pool_keys, self.pool_surveys = pool_keys, pool_surveys
        self.species = species_sort(species)
        self.C = len(self.species)
        cls = {s: i for i, s in enumerate(self.species)}
        pos = {k: i for i, k in enumerate(pool_keys)}
        if sorted(queries) != list(range(n_draws)):
            raise WinnersError(f"{name}: draws are not 0..{n_draws - 1}")
        top = max(self.ks)
        self.draws = []
        for d in range(n_draws):
            q = [(k, s, dep) for k, s, dep in queries[d] if s in cls]
            ranked = {s: sorted(refs[d][s]) for s in self.species}
            for s, r in ranked.items():
                if [x for x, _ in r[:top]] != list(range(1, top + 1)):
                    raise WinnersError(f"{name} draw {d} species {s}: "
                                       f"references not ranked 1..{top}")
            used = {k for r in ranked.values() for _, k in r[:top]}
            if {s for _, s, _ in q} != set(self.species) or \
                    used & {k for k, _, _ in q}:
                raise WinnersError(f"{name} draw {d}: a species without "
                                   "queries, or a crop on both sides")
            off = [k for k in used | {k for k, _, _ in q} if k not in pos]
            if off:
                raise WinnersError(f"{name}: {off[0]} is not in the pool")
            q = sorted((pos[k], cls[s], dep) for k, s, dep in q)
            self.draws.append({
                "q_rows": np.array([r for r, _, _ in q]),
                "q_true": np.array([c for _, c, _ in q]),
                "q_dep": np.array([dep for _, _, dep in q]),
                "refs": {k: (np.array([pos[key] for s in self.species
                                       for _, key in ranked[s][:k]]),
                             np.array([cls[s] for s in self.species
                                       for _ in range(k)]))
                         for k in self.ks}})


def additional_jobs(spec, read, name, n_draws, pool_keys, pool_surveys,
                    expected=True):
    """The additional tests (point 3) over a draws job that has been read:
    at each k every species usable there, and the k = 100 set at every k.
    expected: their numbers of species must be the spec's (the smoke run's
    are its own). -> {test: SmallJob}"""
    species = read[0]
    out = {}
    for k in spec.ks:
        out[f"k{k}"] = ([s for s, (top, _) in species.items() if top >= k],
                        [k])
    out[CURVE] = ([s for s, (_, hundred) in species.items() if hundred],
                  spec.ks)
    for test, (sp, _) in out.items():
        if expected and len(sp) != spec.expected(test):
            raise WinnersError(f"{test}: {len(sp)} species in the draws, the "
                               f"spec's are {spec.expected(test)}")
    return {test: SmallJob(name, read, sp, ks, n_draws, pool_keys,
                           pool_surveys) for test, (sp, ks) in out.items()}


def test_jobs(spec, run):
    """Every test's job, in the spec's order. -> {test: job}"""
    score = spec.search.raw["score"]
    main, more = score["test_job"], score["additional_job"]
    check_draw_files(run, (main, more))
    parts = {spec.search.jobs[j]["partition"] for j in (main, more)}
    if parts != {"test"}:
        raise WinnersError(f"the tests' jobs are on {sorted(parts)}")
    job = S.Job(spec.search, run, main)
    if job.C != spec.expected("main"):
        raise WinnersError(f"main: {job.C} species in the draws, the spec's "
                           f"are {spec.expected('main')}")
    return {"main": job, **additional_jobs(
        spec, read_draws(run, more), more, spec.search.n_draws,
        job.pool_keys, job.pool_surveys)}


# ----------------------------------------------------------------- scoring
class Kept:
    """search.Vectors, with the processed vectors kept while the pool stays
    the same (the tests share one): they depend on every field of a
    configuration but its rule and route."""

    def __init__(self, vectors):
        self.vectors, self.views = vectors, vectors.views
        self.pool, self.made = None, {}

    def __call__(self, cfg, job):
        if job.pool_keys is not self.pool:
            self.pool, self.made = job.pool_keys, {}
        which = tuple(cfg[f] for f in S.BASE_FIELDS
                      if f not in ("rule", "route"))
        if which not in self.made:
            self.made[which] = self.vectors(cfg, job)
        return self.made[which]


def rankings(ss, configs, job, vectors, text, route, device):
    """Every result's each(d, k) (search.rankings' form: every class in
    order, ties broken; the species log-probabilities) on one job, through
    the search's and the text step's own functions. The winner and the blend
    into it share one pass over the winner's scores. `ss`: the search spec;
    `configs`: {result: configuration}. -> {result: each}"""
    cfg = configs["text_off"]
    tree = cfg["route"] == "tree"
    if "text_on" not in configs:
        return {"text_off": S.rankings(cfg, ss, job, vectors(cfg, job),
                                       route, device)}
    blender = X.Blender(cfg, ss, job, vectors, text, route, device)
    w, form = configs["text_on"]["weight"], configs["text_on"]["form"]
    both = X.once(lambda d, k: blender.at(d, k)(w, form))

    def off(d, k):
        _, s, proto = both(d, k)
        return (classify.ranked(s, proto, neg_inf=tree),
                S.species_log_probabilities(cfg, s, k))

    def on(d, k):
        p, s, proto = both(d, k)
        with np.errstate(divide="ignore"):
            return classify.blend_ranked(p, s, proto), np.log(p)
    names = configs["names_only"]
    return {"text_off": off, "text_on": on, "names_only":
            X.zeroshot_rankings(X.image_side(vectors, names, job, text),
                                text.vectors[names["form"]], text.scale,
                                job)}


def search_numbers(each, job):
    """The numbers the search and the text step store for a configuration
    (metrics.score_configuration), as their records hold them."""
    res = {(d, k): (each(d, k)[0][:, :3], dr["q_true"], dr["q_dep"])
           for d, dr in enumerate(job.draws) for k in job.ks}
    return S._lists(metrics.score_configuration(res, job.ks, job.n_draws,
                                                job.C))


def _recalls(hits, job):
    """hits[(d, k)], one 0/1 per query -> recall per species [draws, ks, C]
    and its mean over the species [draws, ks], balanced by deployment and per
    crop: metrics.score_hits without an area, so one k is enough."""
    out = {}
    for w, weighting in (("balanced", "deployment"), ("crop", "crop")):
        a = np.array([[metrics.hit_recall(hits[(d, k)], dr["q_true"],
                                          dr["q_dep"], job.C, weighting)
                       for k in job.ks] for d, dr in enumerate(job.draws)])
        out[f"species_{w}"] = a
        out[f"macro_{w}"] = np.array([[metrics.macro_recall(r) for r in row]
                                      for row in a])
    return out


def numbers(each, ss, job, route, area):
    """One result on one test (point 6): species, macro and top-3 recall at
    every draw and k, genus, family and order recall read both ways
    (decision 9d), and, over the draws, means and SDs at each k; with `area`
    (the main test) the area too. -> (scores, rank recall, by k), as lists"""
    ranks = ss.route_ranks[:-1]
    taxa = {r: route.taxa(i)[0] for i, r in enumerate(ranks)}
    top1, top3 = {}, {}
    rank = {r: {"summed": {}, "ancestors": {}} for r in ranks}
    for d, dr in enumerate(job.draws):
        true = dr["q_true"]
        for k in job.ks:
            order, lp = each(d, k)
            top1[(d, k)] = (order[:, 0] == true).astype(np.int64)
            top3[(d, k)] = (order[:, :3] == true[:, None]).any(1).astype(
                np.int64)
            for r, tx in taxa.items():
                both = metrics.rank_predictions(lp, order, tx)
                for reading, pred in zip(("summed", "ancestors"), both):
                    rank[r][reading][(d, k)] = (pred == tx[true]).astype(
                        np.int64)
    scores = _recalls(top1, job)
    scores["top3_balanced"] = _recalls(top3, job)["macro_balanced"]
    if area:
        for w in ("balanced", "crop"):
            a = metrics.area(scores[f"macro_{w}"], job.ks)
            scores.update({f"areas_{w}": a, f"mean_{w}": float(a.mean()),
                           f"sd_{w}": float(a.std(ddof=1))})
    rank = {r: {reading: S._lists(_recalls(h, job)) for reading, h in
                by.items()} for r, by in rank.items()}
    return S._lists(scores), rank, by_k(scores, rank)


def by_k(scores, rank):
    """Means and SDs (n - 1) over the draws at each k, the numbers a figure
    shows: {measure: {"mean": [ks], "sd": [ks]}}; genus, family and order
    recall in the reading that is reported (summed)."""
    m = {"recall": scores["macro_balanced"],
         "recall_per_crop": scores["macro_crop"],
         "top3": scores["top3_balanced"],
         **{r: by["summed"]["macro_balanced"] for r, by in rank.items()}}
    return {name: {"mean": np.mean(v, 0).tolist(),
                   "sd": np.std(v, 0, ddof=1).tolist()}
            for name, v in m.items()}


# --------------------------------------------------- W5: the second route
def recount(data, taxa):
    """Every number of `numbers`, worked out again from a per-crop file's
    bytes alone, by other code: plain dictionaries over the rows, no array.
    taxa: {species: {rank: taxon}}. -> ({(draw, k): {(key, species,
    deployment): rows}}, {(draw, k): {measure: {species: (balanced, per
    crop)}}}); the measures: top1, top3, and <rank> and <rank>_ancestors."""
    seen = defaultdict(lambda: defaultdict(int))
    hits = defaultdict(lambda: defaultdict(lambda: defaultdict(
        lambda: defaultdict(list))))
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8",
                   newline="") as fh:
        for r in csv.DictReader(fh):
            at, sp, dep = (int(r["draw"]), int(r["k"])), r["species"], \
                r["deployment"]
            seen[at][(r["key"], sp, dep)] += 1
            mine, guess = taxa[sp], taxa[r["top1"]]
            m = {"top1": r["top1"] == sp,
                 "top3": sp in (r["top1"], r["top2"], r["top3"])}
            for rank, taxon in mine.items():
                m[rank] = r[f"{rank}_summed"] == taxon
                m[f"{rank}_ancestors"] = guess[rank] == taxon
            for name, hit in m.items():
                hits[at][name][sp][dep].append(hit)
    out = {}
    for at, by in hits.items():
        out[at] = {name: {sp: (
            math.fsum(sum(h) / len(h) for h in deps.values()) / len(deps),
            sum(map(sum, deps.values())) / sum(map(len, deps.values())))
            for sp, deps in of.items()} for name, of in by.items()}
    return seen, out


def recount_problems(rec, data, queries, taxa, tol):
    """W5 for one scoring: the crops in its per-crop file exactly the draws'
    queries of its species, once at every k; every recall, mean, SD and area
    in its record equal to the recount's within tol. queries: read_draws'."""
    seen, again = recount(data, taxa)
    sp, ks, n = rec["species"], rec["ks"], len(rec["queries_per_draw"])
    what = f"{rec['result']}_{rec['test']}"
    if set(seen) != {(d, k) for d in range(n) for k in ks}:
        return [f"{what}: draws or ks missing from the per-crop file"]
    for d in range(n):
        want = {q: 1 for q in queries[d] if q[1] in set(sp)}
        for k in ks:
            if dict(seen[(d, k)]) != want:
                return [f"{what}: draw {d}, k {k}: the crops are not the "
                        "draws'"]
    out = []

    def near(name, got, want):
        if not (len(got) == len(want) and all(
                abs(a - b) <= tol for a, b in zip(got, want))):
            out.append(f"{what}: {name} differs from the recount")
    s, rank = rec["scores"], rec["rank_recall"]
    parts = [("top1", s, "species recall")] + [
        (r if reading == "summed" else f"{r}_ancestors", rank[r][reading],
         f"{r} recall ({reading})") for r in rank for reading in rank[r]]
    means = {}
    for d in range(n):
        for j, k in enumerate(ks):
            a = again[(d, k)]
            for name, held, words in parts:
                for i, w in enumerate(("balanced", "crop")):
                    v = [a[name][x][i] for x in sp]
                    near(f"{words}, {w}", held[f"species_{w}"][d][j], v)
                    m = math.fsum(v) / len(v)
                    near(f"mean {words}, {w}", [held[f"macro_{w}"][d][j]],
                         [m])
                    means.setdefault((name, w), {})[(d, k)] = m
            m = math.fsum(a["top3"][x][0] for x in sp) / len(sp)
            near("top-3 recall", [s["top3_balanced"][d][j]], [m])
            means.setdefault(("top3", "balanced"), {})[(d, k)] = m
    for name, key in (("recall", ("top1", "balanced")),
                      ("recall_per_crop", ("top1", "crop")),
                      ("top3", ("top3", "balanced")),
                      *((r, (r, "balanced")) for r in rank)):
        v = [[means[key][(d, k)] for d in range(n)] for k in ks]
        near(f"mean {name} by k", rec["by_k"][name]["mean"],
             [statistics.fmean(x) for x in v])
        near(f"SD of {name} by k", rec["by_k"][name]["sd"],
             [statistics.stdev(x) for x in v])
    if rec["test"] == "main":
        x = [math.log(k) for k in ks]
        for w in ("balanced", "crop"):
            v = means[("top1", w)]
            a = [math.fsum((x[j + 1] - x[j]) * (v[(d, ks[j])]
                                                + v[(d, ks[j + 1])]) / 2
                           for j in range(len(ks) - 1)) / (x[-1] - x[0])
                 for d in range(n)]
            near(f"areas, {w}", s[f"areas_{w}"], a)
            near(f"mean and SD of the areas, {w}",
                 [s[f"mean_{w}"], s[f"sd_{w}"]],
                 [statistics.fmean(a), statistics.stdev(a)])
    return sorted(set(out))


def species_taxa(ss, job, route):
    """{species: {rank: taxon}} from the tree route's own paths."""
    return {s: dict(zip(ss.route_ranks[:-1], path))
            for s, path in zip(job.species, route.paths)}


# ------------------------------------------------------------ one backbone
class Backbone:
    """One backbone's test scoring (points 4-6): its inputs, and the calls
    that score it, resume it when killed, and close it. `jobs` and
    `validation` are functions, so that nothing of the test set is read
    before the validation step has passed."""

    def __init__(self, spec, run, backbone, folder, found, chosen,
                 provenance, device="cpu", log=print):
        self.spec, self.run, self.backbone = spec, run, backbone
        self.folder, self.found, self.chosen = folder, found, chosen
        self.provenance, self.device, self.log = provenance, device, log
        self.configs = {r: c["config"] for r, c in chosen["backbones"][
            backbone]["results"].items()}
        self.vectors = Kept(S.Vectors(spec.search, run))
        self._jobs = self._texts = None

    # -------------------------------------------------------------- inputs
    def text(self, job):
        """The text vectors of a job's species (None: no text side)."""
        if "text_on" not in self.configs:
            return None
        return X.Text(self.spec.search, self.run, self.backbone, job.species)

    def jobs(self):
        if self._jobs is None:
            self._jobs = test_jobs(self.spec, self.run)
        return self._jobs

    def rankings(self, job, route):
        return rankings(self.spec.search, self.configs, job, self.vectors,
                        self.text(job), route, self.device)

    def path(self, kind, result, test):
        ext = {"scores": "json", "predictions": "csv.gz"}[kind]
        return os.path.join(self.folder, kind, f"{result}_{test}.{ext}")

    def refuse_closed(self):
        for name, why in ((MANIFEST, "this backbone is complete"),
                          (FAILED, f"its checks failed; examine {FAILED}")):
            if os.path.exists(os.path.join(self.folder, name)):
                raise WinnersError(f"{self.folder}: {why}")

    def own(self, doc, what):
        """Refuse a record that another run left here (point 5: after a
        change to the code the folder is kept aside, not carried on)."""
        bad = provenance_problems(doc, self.provenance)
        if bad:
            raise WinnersError(f"{self.folder}: {what}: {bad[0]}; keep this "
                               "folder aside and start again")

    # ------------------------------------------------------------- scoring
    def validate(self):
        """Point 5, before the test set is read: every result scored again on
        validation; every number must equal the one its search or text step
        stored. Kept if this run's own."""
        path = os.path.join(self.folder, VALIDATION)
        if os.path.exists(path):
            self.own(X.read_json(path), VALIDATION)
            return
        ss = self.spec.search
        check_draw_files(self.run, (ss.job,))
        start, t0 = X._now(), time.time()
        job = S.Job(ss, self.run, ss.job)
        each = self.rankings(job, S.job_route(ss, self.run, job))
        got = {r: search_numbers(e, job) for r, e in each.items()}
        for r, scores in got.items():
            bad = differing(scores, self.found["records"][r]["scores"])
            if bad:
                raise WinnersError(f"{self.backbone}, {r}: validation does "
                                   f"not give the stored numbers ({bad}): "
                                   "the test set stays unread")
        S._write_part(path, X._bytes({
            "backbone": self.backbone, "job": job.name, "results": {
                r: {"config_id": S.config_id(self.configs[r]), "scores": s}
                for r, s in got.items()},
            "timings": {"seconds": time.time() - t0, "start": start,
                        "end": X._now()},
            "provenance": self.provenance}))
        self.log(f"validation: {len(got)} results, every stored number again")

    def run_tests(self):
        """Each result on each test, once: what has a record is kept, if this
        run's own. Nothing about a score is logged. -> scorings made"""
        self.refuse_closed()
        self.validate()
        made = 0
        for test, job in self.jobs().items():
            todo = []
            for r in self.configs:
                p = self.path("scores", r, test)
                if os.path.exists(p):
                    self.own(X.read_json(p), os.path.basename(p))
                else:
                    todo.append(r)
            if not todo:
                continue
            route = S.job_route(self.spec.search, self.run, job)
            each = self.rankings(job, route)
            for r in todo:
                start, t0 = X._now(), time.time()
                self.write(r, test, job, route, X.once(each[r]), start, t0)
                made += 1
                self.log(f"{test}: {r} scored ({job.C} species, "
                         f"{time.time() - t0:.0f} s)")
        return made

    def write(self, result, test, job, route, each, start, t0):
        """One scoring's per-crop file, then its record."""
        ss = self.spec.search
        scores, rank, byk = numbers(each, ss, job, route, test == "main")
        cols, rows = S.prediction_rows(each, ss, job, route)
        data = S.predictions_bytes(cols, rows)
        path = self.path("predictions", result, test)
        S._write_part(path, data)
        S._write_part(self.path("scores", result, test), X._bytes({
            "backbone": self.backbone, "result": result, "test": test,
            "job": job.name, "config": self.configs[result],
            "config_id": S.config_id(self.configs[result]),
            "ks": list(job.ks), "species": list(job.species),
            "queries_per_draw": [len(d["q_rows"]) for d in job.draws],
            "scores": scores, "rank_recall": rank, "by_k": byk,
            "rank_recall_averaged": ss.raw["record"]["rank_recall_averaged"],
            "predictions": {"file": os.path.basename(path), "rows": len(rows),
                            "columns": cols,
                            "sha256": hashlib.sha256(data).hexdigest()},
            "timings": {"seconds": time.time() - t0, "start": start,
                        "end": X._now()},
            "provenance": self.provenance}))

    # ------------------------------------------------------------- closing
    def expected_files(self):
        return sorted([VALIDATION] + [
            f"{kind}/{os.path.basename(self.path(kind, r, t))}"
            for kind in ("scores", "predictions") for r in self.configs
            for t in self.spec.tests])

    def close(self):
        """Checks W1-W6 on the files as written; if all pass, the manifest,
        which closes the folder; else the failed one, and the backbone is
        refused from then on (a failed check is examined, never run again
        until it passes). -> {"passed", "path", "report"}"""
        self.refuse_closed()
        S.discard_parts(self.folder, ("scores", "predictions"))
        checks = {w: {"passed": None, "problems": []} for w in CHECKS}
        report = {"backbone": self.backbone, "checks": checks,
                  "provenance": dict(self.provenance, start=X._now())}
        want = self.expected_files()
        there = sorted(
            os.path.relpath(os.path.join(d, f), self.folder).replace(
                os.sep, "/")
            for d, _, files in os.walk(self.folder) for f in files)
        recs, val = {}, {}

        def w2():
            if there != want:
                return [f"files missing {sorted(set(want) - set(there))[:3]} "
                        f"or extra {sorted(set(there) - set(want))[:3]}"]
            return [p for rec in recs.values() for p in self.w2(rec)]

        def w3():
            fresh = all_finished(self.spec, self.run)
            got, _ = lock(self.spec, fresh)
            held = got["backbones"][self.backbone]["results"]
            return [f"{r['result']}_{r['test']}: not the configuration "
                    f"{CHOSEN} holds" for r in recs.values()
                    if held.get(r["result"]) != {
                        "config": r["config"], "config_id": r["config_id"]}]

        def w4():
            return [f"{r}: {bad}" for r in self.configs for bad in differing(
                val["results"][r]["scores"],
                self.found["records"][r]["scores"])] + [
                    f"{r}: another configuration" for r, c in
                    self.configs.items() if val["results"][r]["config_id"]
                    != S.config_id(c)]
        steps = {
            "W1": lambda: self.w1(recs, val), "W2": w2, "W3": w3, "W4": w4,
            "W5": lambda: self.w5(recs), "W6": lambda: self.w6(recs)}
        try:
            val.update(X.read_json(os.path.join(self.folder, VALIDATION)))
            for p in want:
                if p.startswith("scores/"):
                    recs[p] = X.read_json(os.path.join(self.folder, p))
        except (OSError, ValueError) as e:
            checks["W1"] = {"passed": False,
                            "problems": [f"records unreadable: {e}"]}
            steps = {}
        for w, fn in steps.items():
            try:
                bad = fn()
            except (S.SearchError, OSError, KeyError, ValueError, TypeError,
                    IndexError, metrics.MetricsError) as e:
                bad = [f"{type(e).__name__}: {e}"]
            checks[w] = {"passed": not bad, "problems": bad[:20]}
        passed = all(c["passed"] for c in checks.values())
        report["provenance"]["end"] = X._now()
        if passed:
            report.update({
                "version": self.spec.raw["version"],
                "chosen": self.backbone in self.chosen["chosen"],
                "results": self.results(recs),
                "files": {p: sha256_file(os.path.join(self.folder, p))
                          for p in want}})
        path = os.path.join(self.folder, MANIFEST if passed else FAILED)
        S._write_part(path, X._bytes(report))
        for w, c in checks.items():
            self.log(f"{w}: " + ("pass" if c["passed"] else "not run" if
                                 c["passed"] is None else "FAIL "
                                 + "; ".join(c["problems"][:3])))
        return {"passed": passed, "path": path, "report": report}

    def results(self, recs):
        """The manifest's results: each one's validation score and its tests'
        numbers by k (and the main test's area)."""
        out = {}
        for r in self.configs:
            v = self.found["records"][r]["scores"]
            mine = {x["test"]: x for x in recs.values() if x["result"] == r}
            out[r] = {
                "config": self.configs[r],
                "validation": {
                    "ks": self.spec.search.ks, "species": len(
                        v["species_balanced"][0][0]),
                    **{k: v[k] for k in ("mean_balanced", "sd_balanced",
                                         "mean_crop", "sd_crop")},
                    "by_k": by_k(v, {})},
                "tests": {t: {
                    "ks": mine[t]["ks"], "species": len(mine[t]["species"]),
                    **{k: mine[t]["scores"][k] for k in (
                        "mean_balanced", "sd_balanced", "mean_crop",
                        "sd_crop") if t == "main"},
                    "by_k": mine[t]["by_k"]} for t in self.spec.tests}}
        return out

    # -------------------------------------------------------------- checks
    def w1(self, recs, val):
        """W1: every record made with a clean tree, at this commit, with
        these versions, specs and inputs; its numbers finite and in their
        shapes."""
        out = []
        for name, doc in [(VALIDATION, val), *recs.items()]:
            out += [f"{name}: {p}" for p in provenance_problems(
                doc, self.provenance)]
        n = self.spec.search.n_draws
        for name, rec in recs.items():
            full = (n, len(rec["ks"]), len(rec["species"]))
            for key, v in _arrays(rec):
                a = np.asarray(v, np.float64)
                if a.shape != full[:a.ndim] or not np.isfinite(a).all():
                    out.append(f"{name}: {key} not finite numbers over "
                               f"{full[:max(a.ndim, 1)]}")
        return out

    def w2(self, rec):
        """W2 for one record: its file's result and test, and that test's
        job, ks, species and queries, as the draws give them."""
        job = self.jobs()[rec["test"]]
        got = (rec["backbone"], rec["job"], rec["ks"], rec["species"],
               rec["queries_per_draw"])
        want = (self.backbone, job.name, list(job.ks), list(job.species),
                [len(d["q_rows"]) for d in job.draws])
        out = [] if got == want and len(rec["species"]) == \
            self.spec.expected(rec["test"]) else [
                f"{rec['result']}_{rec['test']}: not this test's job, ks, "
                "species or queries"]
        path = self.path("scores", rec["result"], rec["test"])
        if X.read_json(path) != rec:
            out.append(f"{rec['result']}_{rec['test']}: in another's file")
        return out

    def w5(self, recs):
        """W5: recount_problems for every scoring, the draws' queries read
        again."""
        ss, out, queries = self.spec.search, [], {}
        tol = self.spec.raw["record"]["recount_tolerance"]
        for rec in recs.values():
            job = self.jobs()[rec["test"]]
            if job.name not in queries:
                queries[job.name] = read_draws(self.run, job.name)[2]
            route = S.job_route(ss, self.run, job)
            with open(self.path("predictions", rec["result"], rec["test"]),
                      "rb") as fh:
                data = fh.read()
            out += recount_problems(rec, data, queries[job.name],
                                    species_taxa(ss, job, route), tol)
        return out

    def w6(self, recs):
        """W6: every per-crop file the one its record was written with."""
        return [f"{r['result']}_{r['test']}: its per-crop file differs from "
                "its recorded sha256" for r in recs.values()
                if sha256_file(self.path("predictions", r["result"],
                                         r["test"])).lower()
                != r["predictions"]["sha256"]]


def _arrays(rec):
    """Every array of numbers by draw in a record: (name, values)."""
    out = list((k, v) for k, v in rec["scores"].items()
               if isinstance(v, list))
    for r, by in rec["rank_recall"].items():
        for reading, d in by.items():
            out += [(f"{r} {reading} {k}", v) for k, v in d.items()]
    return out


def provenance_problems(doc, provenance):
    p = doc.get("provenance") or {}
    return (["made with uncommitted changes"] if p.get("dirty") is not False
            else []) + [f"{k} differs from this run's" for k in SAME
                        if p.get(k) != provenance.get(k)]


def differing(a, b):
    """The names of the numbers that are not exactly equal."""
    return sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))


# ----------------------------------------------------------------- summary
COLUMNS = ["backbone", "result", "chosen", "partition", "test", "k",
           "species", "measure", "mean", "sd"]


def summary(spec, out):
    """Once every backbone is closed (point 6): one table, a row per
    backbone, result, test, k and measure (k empty for the area), validation
    beside test; and the orders of the winners on both. Read from the
    manifests, each file first checked against its sha256 there.
    -> (the csv's text, the json's content)"""
    mans, bad = {}, []
    for b in spec.search.backbones:
        folder = os.path.join(out, b)
        try:
            _, man = _closed(folder, MANIFEST, FAILED, "test scoring")
            if man["provenance"]["spec_sha256"] != spec.sha256 or \
                    man["backbone"] != b:
                raise WinnersError("its manifest is another's")
            for p, sha in man["files"].items():
                if sha256_file(os.path.join(folder, p)) != sha:
                    raise WinnersError(f"{p} differs from its manifest's")
        except (S.SearchError, OSError, KeyError, ValueError) as e:
            bad.append(f"{b}: {e if isinstance(e, S.SearchError) else repr(e)}")
            continue
        mans[b] = man
    if bad:
        raise WinnersError("every backbone must be closed first: "
                           + "; ".join(bad))
    rows = []
    for b, man in mans.items():
        for r, res in man["results"].items():
            for part, test, x in [("validation", "main", res["validation"])] \
                    + [("test", t, x) for t, x in res["tests"].items()]:
                head = [b, r, int(man["chosen"]), part, test]
                if "mean_balanced" in x:
                    rows += [head + ["", x["species"], m, x[f"mean_{w}"],
                                     x[f"sd_{w}"]] for m, w in (
                                         ("area", "balanced"),
                                         ("area_per_crop", "crop"))]
                rows += [head + [k, x["species"], m, v["mean"][j],
                                 v["sd"][j]] for m, v in x["by_k"].items()
                         for j, k in enumerate(x["ks"])]
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    w.writerows([*r[:8], repr(r[8]), repr(r[9])] for r in rows)

    def order(get):
        score = {b: get(m["results"]["text_off"]) for b, m in mans.items()}
        return sorted(score, key=lambda b: (-score[b], list(mans).index(b)))
    doc = {"version": spec.raw["version"],
           "chosen": [b for b, m in mans.items() if m["chosen"]],
           "order_on_validation": order(
               lambda r: r["validation"]["mean_balanced"]),
           "order_on_test": order(
               lambda r: r["tests"]["main"]["mean_balanced"]),
           "areas": {b: {r: {"validation": [x["validation"][k] for k in (
                                 "mean_balanced", "sd_balanced")],
                             "test": [x["tests"]["main"][k] for k in (
                                 "mean_balanced", "sd_balanced")]}
                         for r, x in m["results"].items()}
                     for b, m in mans.items()},
           "manifests_sha256": {b: sha256_file(os.path.join(out, b, MANIFEST))
                                for b in mans}}
    return buf.getvalue(), doc


def write_summary(spec, out):
    """summary.csv and summary.json; the same folders give the same bytes."""
    text, doc = summary(spec, out)
    S._write_part(os.path.join(out, SUMMARY[0]), text.encode("utf-8"))
    S._write_part(os.path.join(out, SUMMARY[1]), X._bytes(doc))
    return doc
