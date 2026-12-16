"""The text step (schedule WP25, the text part; project doc "WP25 config
decisions", "The text part of the search", points 1-3, 16 December 2026;
experiments/v3_search/spec.yaml `procedure.text_step` and `blend`, checked
by evaluate.search.Spec).

Run for a text backbone once its image search is complete. It asks what
names add, and chooses nothing: the winner stays the image search's.

  zero-shot  every configuration: form x geometry (average included) x
             enhancement x TTA, 60, or 72 for SigLIP 2. Cosine of a crop's
             `final` vector (views averaged, L2, never centred or whitened)
             to each species' text vector; no reference crop is read, so the
             answer is the same at every k; exact ties to the lowest AphiaID.
  blends     the winner's probabilities mixed with the text's, 3 weights x 3
             forms: (1 - w) image + w text. On the tree route the winner's
             own species probabilities; on the direct route decision
             4c(iii)'s, at the backbone's logit scale where the winner leaves
             the temperature free (point 2). The text half reads `final`
             under the winner's own geometry, enhancement and TTA. Exact ties
             by the winner's own score, nearest prototype, lowest AphiaID.
  results    always all three (point 3): text_off, the winner; text_on, the
             best blend, whether or not it beats the winner; names_only, the
             best zero-shot. Best: highest mean balanced area, the first in
             order if equal.

One folder per backbone, apart from the search's (run.yaml out_text):

  trials/<trial>_<config id>.json   as the search's: trial 0, 1, ... the
                                    zero-shot configurations in the spec's
                                    order, then the 9 blends
  weight_zero.json                  the blend at w = 0, made in the same pass
                                    as the 9: must be the winner (X4)
  text_index.csv                    computed from the JSON files
  reruns/                           the best zero-shot and the best blend (X5)
  text_on/, names_only/             each one's full record, as the winner's:
                                    result.json, predictions.csv.gz
  text_step_manifest.json           if checks X1-X6 pass, and then the folder
                                    is closed; else
                                    text_step_manifest.failed.json

A configuration is canonical JSON, its id that text's sha256 (decision 7b):

  {"backbone", "kind": "zeroshot", "form", "geometry", "enhancement", "tta"}
  {"backbone", "kind": "blend", "winner": <the winner's config id>,
   "weight", "form"}
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time

import numpy as np

from evaluate import classify, metrics, processing
from evaluate import search as S
from evaluate.draws import sha256_file
from evaluate.search import SearchError

TEXT_MANIFEST = "text_manifest.json"            # the vectors' (extract/text.py)
MANIFEST = "text_step_manifest.json"
FAILED = "text_step_manifest.failed.json"
ZERO = "weight_zero.json"
INDEX = "text_index.csv"
INDEX_COLUMNS = ["trial", "kind", "form", "weight", "geometry", "enhancement",
                 "tta", "config_id", "mean_balanced", "sd_balanced",
                 "mean_crop", "sd_crop"]
RECORDS = ("text_on", "names_only")             # full records (spec)
CHECKS = ("X1", "X2", "X3", "X4", "X5", "X6")


# ------------------------------------------------------------------ inputs
def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def require_text_backbone(spec, backbone):
    if backbone not in spec.rules["text_backbones"]:
        raise SearchError(f"{backbone} has no text side: the text step is for "
                          f"{spec.rules['text_backbones']}")


def text_pin(spec, run):
    """The text vectors' manifest against the spec's pin. -> its sha256."""
    if not run.get("text"):
        raise SearchError("run.yaml names no folder for the text vectors")
    got = sha256_file(os.path.join(run["text"], TEXT_MANIFEST))
    want = spec.raw["inputs"]["text_manifest_sha256"]
    if got != want:
        raise SearchError(f"{TEXT_MANIFEST}: sha256 {got[:12]}... is not the "
                          f"pinned {want[:12]}...")
    return got


def check_pins(spec, run, backbone):
    """The search's pinned inputs, the text vectors' manifest, and the
    backbone's search manifest, whose sha256 is recorded (the spec cannot pin
    it: it is written by the search). -> {pin: sha256}, the records'
    inputs_sha256."""
    out = S.check_pins(spec, run)
    out["text_manifest_sha256"] = text_pin(spec, run)
    path = os.path.join(run["out"], backbone, S.MANIFEST)
    if not os.path.exists(path):
        raise SearchError(f"{backbone}: no {S.MANIFEST}: the text step runs "
                          "after its image search is complete")
    out["search_manifest_sha256"] = sha256_file(path)
    return out


class Text:
    """One backbone's text vectors for a job's species, in class order:
    `vectors[form]` [C, d], and the model's own logit scale. Read through
    the manifest (its checks passed, its files' hashes), matched by
    AphiaID."""

    def __init__(self, spec, run, backbone, species):
        man = read_json(os.path.join(run["text"], TEXT_MANIFEST))
        if not man.get("checks") or not all(man["checks"].values()):
            raise SearchError(f"{TEXT_MANIFEST}: its checks did not all pass")
        facts = man["backbones"].get(backbone)
        if facts is None:
            raise SearchError(f"{TEXT_MANIFEST}: no {backbone}")
        folder = os.path.join(run["text"], backbone)
        for name, key in (("vectors.npy", "vectors_sha256"),
                          ("done.json", "done_sha256")):
            if sha256_file(os.path.join(folder, name)) != facts[key]:
                raise SearchError(f"{backbone}/{name} differs from "
                                  f"{TEXT_MANIFEST}")
        done = read_json(os.path.join(folder, "done.json"))
        v = np.load(os.path.join(folder, "vectors.npy"))
        self.forms = spec.rules["zeroshot"]["forms"]
        if done["text_forms"] != self.forms:
            raise SearchError(f"{backbone}: forms {done['text_forms']}, the "
                              f"spec's are {self.forms}")
        row = {str(s): i for i, s in enumerate(done["species_id"])}
        if len(row) != len(v) or v.shape[1:2] != (len(self.forms),):
            raise SearchError(f"{backbone}: vectors {v.shape} for "
                              f"{len(row)} species")
        missing = [s for s in species if s not in row]
        if missing:
            raise SearchError(f"{backbone}: no names for species {missing}")
        rows = [row[s] for s in species]
        self.vectors = {f: v[rows, j] for j, f in enumerate(self.forms)}
        self.scale = float(facts["logit_scale"])
        if not (np.isfinite(self.scale) and self.scale > 0):
            raise SearchError(f"{backbone}: logit scale {self.scale}")


def load_winner(spec, backbone, folder):
    """The image search's winner, from its closed folder: the manifest (this
    backbone and job, every check passed, made with this spec), winner.json
    (its sha256 in the manifest) and the winner's trial record, which must
    agree. -> the trial record."""
    path = os.path.join(folder, S.MANIFEST)
    man = read_json(path)
    if (man["backbone"], man["job"]) != (backbone, spec.job):
        raise SearchError(f"{path}: {man['backbone']} on {man['job']}")
    if not man["checks"] or not all(c["passed"] for c in
                                    man["checks"].values()):
        raise SearchError(f"{path}: its checks did not all pass")
    if man["provenance"]["spec_sha256"] != spec.sha256:
        raise SearchError(f"{path}: made with another search spec")
    wpath = os.path.join(folder, "winner", "winner.json")
    with open(wpath, "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != man["winner_record_sha256"]:
        raise SearchError(f"{wpath} differs from the manifest's")
    doc, win = json.loads(raw), man["winner"]
    rec = read_json(S.trial_path(folder, win["trial"], win["config_id"]))
    same = ("areas_balanced", "areas_crop")
    if not (doc["config_id"] == win["config_id"] == rec["config_id"]
            == S.config_id(rec["config"])) or \
            any(doc["scores"][k] != rec["scores"][k] for k in same):
        raise SearchError(f"{folder}: the winner's record, its trial and the "
                          "manifest disagree")
    S.check_config(rec["config"], spec)
    return rec


# ---------------------------------------------------------- configurations
def zeroshot_configs(spec, backbone):
    """Every zero-shot configuration, in the spec's order (form, geometry,
    enhancement, TTA): the extraction spec's geometries, then `average`."""
    geos = list(spec.backbones[backbone]["geometries"])
    if set(spec.space["geometry_average"]) <= set(geos):
        geos.append("average")
    return [{"backbone": backbone, "kind": "zeroshot", "form": f,
             "geometry": g, "enhancement": e, "tta": t}
            for f in spec.rules["zeroshot"]["forms"] for g in geos
            for e in spec.space["enhancement"] for t in spec.space["tta"]]


def blend_configs(spec, backbone, winner_id):
    """The blends into the winner, in the spec's order (weight, form)."""
    b = spec.raw["blend"]
    return [{"backbone": backbone, "kind": "blend", "winner": winner_id,
             "weight": w, "form": f}
            for w in b["weights"] for f in b["forms"]]


# ----------------------------------------------------------------- scoring
def image_side(vectors, cfg, job, text):
    """The pool's vectors text is compared with: `final` under cfg's
    geometry, enhancement and TTA, views averaged, L2 (decision 3d)."""
    F = processing.text_side(vectors.views(cfg, job, "final"))
    d = next(iter(text.vectors.values())).shape[1]
    if F.shape[1] != d:
        raise SearchError(f"`final` is {F.shape[1]} wide, the text {d}")
    return F


def zeroshot_rankings(F, T, scale, job):
    """each(d, k) for search.rank_recall and prediction_rows: the same at
    every k; exact ties to the lowest class index (lowest AphiaID)."""
    def each(d, k):
        s = classify.zero_shot(F[job.draws[d]["q_rows"]], T)
        return (classify.ranked(s, np.zeros_like(s)),
                classify.log_softmax(scale * s))
    return each


def score_zeroshot(F, T, job):
    """One zero-shot configuration's numbers (decision 5's), from the pool's
    image side F and the species' text vectors T."""
    res = {}
    for d, dr in enumerate(job.draws):
        s = classify.zero_shot(F[dr["q_rows"]], T)
        top = classify.ranked(s, np.zeros_like(s), top=3)
        for k in job.ks:                  # no reference crop: the same answer
            res[(d, k)] = (top, dr["q_true"], dr["q_dep"])
    return metrics.score_configuration(res, job.ks, job.n_draws, job.C)


def image_probabilities(cfg, scores, k, scale):
    """The winner's species probabilities for the blend (point 2; spec
    blend.probabilities), from its scores at one draw and k: on the tree
    route its own, as scored; on the direct route 4c(iii)'s, nearest
    prototype (and LDA at k = 1, which is it) at the logit scale."""
    if cfg["route"] == "tree":
        return np.exp(np.asarray(scores, np.float64))
    name = cfg["rule"]["name"]
    if name == "lda" and k == 1:
        name = "prototype"
    return classify.probabilities(name, scores, scale)


class Blender:
    """The winner's scores and the text's, draw by draw: at(d, k) -> a
    function (weight, form) -> (blended probabilities, the winner's scores,
    the prototype's)."""

    def __init__(self, cfg, spec, job, vectors, text, route, device):
        if cfg["route"] == "tree" and route is None:
            raise SearchError("the tree route needs the tree (job_route)")
        self.cfg, self.spec, self.job, self.text = cfg, spec, job, text
        self.route, self.device = route, device
        self.X = vectors(cfg, job)
        self.F = image_side(vectors, cfg, job, text)
        self.graph = S._graph(cfg, spec, self.X, device)

    def at(self, d, k):
        s, proto = S._scores(self.cfg, self.spec, self.job, self.X, d, k,
                             self.graph, self.route, self.device)
        image = image_probabilities(self.cfg, s, k, self.text.scale)
        Q = self.F[self.job.draws[d]["q_rows"]]
        names = {}

        def mix(weight, form):
            if form not in names:
                names[form] = classify.probabilities(
                    "zeroshot", classify.zero_shot(
                        Q, self.text.vectors[form]), self.text.scale)
            return classify.blend(image, names[form], weight), s, proto
        return mix

    def rankings(self, weight, form):
        """each(d, k) for search.rank_recall and prediction_rows."""
        def each(d, k):
            p, s, proto = self.at(d, k)(weight, form)
            with np.errstate(divide="ignore"):
                return classify.blend_ranked(p, s, proto), np.log(p)
        return each


def once(each):
    """each(d, k), made once: rank_recall and prediction_rows both read every
    draw and k, and scoring the winner again is what takes the time."""
    made = {}

    def kept(d, k):
        if (d, k) not in made:
            made[(d, k)] = each(d, k)
        return made[(d, k)]
    return kept


def score_blends(blender, pairs):
    """Every (weight, form) of `pairs` in one pass over the winner's draws
    and ks. -> their numbers (decision 5's), in order."""
    job = blender.job
    res = [{} for _ in pairs]
    for d, dr in enumerate(job.draws):
        for k in job.ks:
            mix = blender.at(d, k)
            for r, (w, f) in zip(res, pairs):
                p, s, proto = mix(w, f)
                r[(d, k)] = (classify.blend_ranked(p, s, proto, top=3),
                             dr["q_true"], dr["q_dep"])
    return [metrics.score_configuration(r, job.ks, job.n_draws, job.C)
            for r in res]


# --------------------------------------------------------------------- run
def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Step:
    """One backbone's text step on the spec's job: its inputs, and the calls
    that score, close and (killed) resume it."""

    def __init__(self, spec, backbone, folder, search_folder, provenance,
                 job, vectors, text, route, device="cpu"):
        require_text_backbone(spec, backbone)
        if job.name != spec.job:
            raise SearchError(f"the text step runs on {spec.job}")
        self.spec, self.backbone, self.folder = spec, backbone, folder
        self.search_folder, self.provenance = search_folder, provenance
        self.job, self.vectors, self.text = job, vectors, text
        self.route, self.device = route, device
        self.winner = load_winner(spec, backbone, search_folder)
        self.zeroshot = zeroshot_configs(spec, backbone)
        self.blends = blend_configs(spec, backbone, self.winner["config_id"])
        self.configs = self.zeroshot + self.blends
        self._blender = None

    # ------------------------------------------------------------- scoring
    def blender(self):
        if self._blender is None:
            self._blender = Blender(self.winner["config"], self.spec, self.job,
                                    self.vectors, self.text, self.route,
                                    self.device)
        return self._blender

    def _write(self, trial, scores, timings):
        cfg = self.configs[trial]
        S.write_record(self.folder, {
            "trial": trial, "step": cfg["kind"], "job": self.job.name,
            "config": cfg, "config_id": S.config_id(cfg),
            "scores": S._lists(scores), "timings": timings,
            "provenance": self.provenance})

    def refuse_closed(self):
        for name, why in ((MANIFEST, "this backbone's text step is complete"),
                          (FAILED, f"its manifest failed; examine {FAILED}")):
            if os.path.exists(os.path.join(self.folder, name)):
                raise SearchError(f"{self.folder}: {why}")

    def run(self, log=print):
        """Score what is not yet recorded: the zero-shot configurations,
        reading each image option once for its three forms, then the blends
        in one pass. Records of a killed run are kept if they are this
        step's own (same commit, versions, spec and inputs; each trial the
        configuration expected there); otherwise refused.
        -> configurations scored."""
        self.refuse_closed()
        done = S.read_records(self.folder)        # .part files not read
        bad = S.m1_problems(done, [], self.spec, self.provenance) + [
            f"trial {r['trial']}: not the configuration expected there"
            for r in done if r["trial"] >= len(self.configs)
            or r["config"] != self.configs[r["trial"]]]
        if bad:
            raise SearchError(f"{self.folder} holds records this run cannot "
                              f"resume: {bad[:3]}")
        todo = [t for t in range(len(self.configs))
                if t not in {r["trial"] for r in done}]
        images = {}
        for t in todo:
            c = self.configs[t]
            if c["kind"] == "zeroshot":
                images.setdefault((c["geometry"], c["enhancement"], c["tta"]),
                                  []).append(t)
        for option, trials in images.items():
            start, t0 = _now(), time.time()
            F = image_side(self.vectors, self.configs[trials[0]], self.job,
                           self.text)
            read = time.time() - t0
            for t in trials:
                t0 = time.time()
                sc = score_zeroshot(F, self.text.vectors[
                    self.configs[t]["form"]], self.job)
                self._write(t, sc, {
                    "vectors_s": read, "vectors_shared_by": len(trials),
                    "rule_and_score_s": time.time() - t0, "start": start,
                    "end": _now()})
            log(f"zero-shot {'/'.join(option)}: {len(trials)} forms")
        first = len(self.zeroshot)
        late = [t for t in todo if t >= first]
        if late or not os.path.exists(os.path.join(self.folder, ZERO)):
            self._blend(late)
            log(f"blends into trial {self.winner['trial']}: {len(late)}")
        S._write_part(os.path.join(self.folder, INDEX),
                      index_text(S.read_records(self.folder)).encode("utf-8"))
        return len(todo)

    def _blend(self, trials):
        """One pass: weight 0, written first, then the blends in `trials`
        (so recorded blends always have their weight-0 record)."""
        start, t0 = _now(), time.time()
        b = self.blender()
        read = time.time() - t0
        pairs = [(0.0, self.text.forms[0])] + [
            (self.configs[t]["weight"], self.configs[t]["form"])
            for t in trials]
        t0 = time.time()
        zero, *scores = score_blends(b, pairs)
        times = {"vectors_s": read, "rule_and_score_s": time.time() - t0,
                 "pass_shared_by": len(pairs), "start": start, "end": _now()}
        doc = {"winner_trial": self.winner["trial"], "job": self.job.name,
               "config": self.winner["config"],
               "config_id": self.winner["config_id"], "weight": 0.0,
               "scores": S._lists(zero), "timings": times,
               "provenance": self.provenance}
        S._write_part(os.path.join(self.folder, ZERO), _bytes(doc))
        for t, sc in zip(trials, scores):
            self._write(t, sc, times)

    def rescore(self, cfg):
        """One text configuration from scratch -> (numbers, timings), for
        search.rerun_trial: vectors read again, nothing kept from the run."""
        start, t0 = _now(), time.time()
        if cfg["kind"] == "zeroshot":
            F = image_side(self.vectors, cfg, self.job, self.text)
            t1 = time.time()
            sc = score_zeroshot(F, self.text.vectors[cfg["form"]], self.job)
        else:
            b = Blender(self.winner["config"], self.spec, self.job,
                        self.vectors, self.text, self.route, self.device)
            t1 = time.time()
            sc = score_blends(b, [(cfg["weight"], cfg["form"])])[0]
        return sc, {"vectors_s": t1 - t0, "rule_and_score_s":
                    time.time() - t1, "start": start, "end": _now()}

    def rankings(self, cfg):
        """each(d, k) of one text configuration, for its full record."""
        if cfg["kind"] == "zeroshot":
            return zeroshot_rankings(
                image_side(self.vectors, cfg, self.job, self.text),
                self.text.vectors[cfg["form"]], self.text.scale, self.job)
        return self.blender().rankings(cfg["weight"], cfg["form"])

    # ------------------------------------------------------------- closing
    def best(self, records, kind):
        """The best of one kind and those tied with it (decision 6's rule):
        highest mean balanced area, the first in order if equal."""
        rs = [r for r in records if r["step"] == kind]
        by = {r["trial"]: r for r in rs}
        top, tied = metrics.select(
            [{"id": r["config_id"], "order": r["trial"],
              "areas": r["scores"]["areas_balanced"]} for r in rs],
            self.spec.n_draws, self.spec.raw["ties"]["threshold_se"])
        return by[top["order"]], [by[t["order"]] for t in tied]

    def close(self, log=print):
        """Checks X1-X4 and the index; if they pass, the two reruns (X5), the
        two full records and X6; then the manifest, which closes the folder,
        or the failed one, and the step is refused from then on (a failed
        check is examined, never run again until it passes).
        -> {"passed", "path", "report"}"""
        self.refuse_closed()
        S.discard_parts(self.folder, RECORDS)
        spec, start = self.spec, _now()
        checks = {x: {"passed": None, "problems": []} for x in CHECKS}
        report = {"backbone": self.backbone, "job": self.job.name,
                  "checks": checks,
                  "provenance": dict(self.provenance, start=start)}

        def put(x, problems):
            checks[x] = {"passed": not problems, "problems": problems}
            return not problems

        def finish(passed):
            report["provenance"]["end"] = _now()
            path = os.path.join(self.folder, MANIFEST if passed else FAILED)
            S._write_part(path, _bytes(report))
            for x, c in checks.items():
                log(f"{x}: " + ("pass" if c["passed"] else "not run" if
                                c["passed"] is None else "FAIL "
                                + "; ".join(c["problems"][:3])))
            return {"passed": passed, "path": path, "report": report}
        try:
            records = S.read_records(self.folder)
            reruns = S.read_reruns(self.folder)
            zero = read_json(os.path.join(self.folder, ZERO))
        except (SearchError, OSError, KeyError, ValueError) as e:
            put("X1", [f"records unreadable: {e}"])
            return finish(False)
        ok = put("X1", self.x1_problems(records, reruns, zero))
        ok &= put("X2", self.x2_problems(records))
        ok &= put("X3", self.x3_problems())
        ok &= put("X4", self.x4_problems(zero))
        if index_problems(self.folder, records):
            ok = put("X6", index_problems(self.folder, records))
        if not ok:
            return finish(False)
        chosen = {"text_on": self.best(records, "blend"),
                  "names_only": self.best(records, "zeroshot")}
        trials = [chosen[x][0]["trial"] for x in RECORDS]
        for x in RECORDS:
            rec = chosen[x][0]
            S.rerun_trial(rec, self.folder, self.provenance, self.rescore)
            log(f"rerun of trial {rec['trial']} ({x})")
        reruns = S.read_reruns(self.folder)
        ok = put("X1", self.x1_problems(records, reruns, zero))
        ok &= put("X5", S.m5_problems(records, reruns, trials))
        if not ok:
            return finish(False)
        shas = {x: self.write_result(x, *chosen[x]) for x in RECORDS}
        if not put("X6", self.x6_problems(records, shas)):
            return finish(False)
        off, on = self.winner, chosen["text_on"][0]
        report.update({
            "spec_version": spec.raw["version"],
            "logit_scale": self.text.scale,
            "counts": {"zeroshot": len(self.zeroshot),
                       "blends": len(self.blends)},
            "results": {"text_off": summary(off),
                        **{x: {**summary(chosen[x][0]), "ties": [
                            t["trial"] for t in chosen[x][1]],
                            "record_sha256": shas[x]} for x in RECORDS}},
            "text_on_against_text_off": compare(
                on, off, spec.raw["ties"]["threshold_se"]),
            "ks": list(self.job.ks)})
        return finish(True)

    def write_result(self, which, rec, ties):
        """<folder>/<which>/: predictions.csv.gz, then result.json with its
        sha256: the full record the search writes for its winner (top-5
        species with probabilities; genus, family and order recall, both
        readings). -> result.json's sha256."""
        each = once(self.rankings(rec["config"]))
        rank = S.rank_recall(each, self.spec, self.job, self.route)
        cols, rows = S.prediction_rows(each, self.spec, self.job, self.route)
        pred = S.predictions_bytes(cols, rows)
        out = os.path.join(self.folder, which)
        S._write_part(os.path.join(out, "predictions.csv.gz"), pred)
        doc = {"result": which, **summary(rec), "job": rec["job"],
               "areas_balanced": rec["scores"]["areas_balanced"],
               "areas_crop": rec["scores"]["areas_crop"],
               "ties": [t["trial"] for t in ties],
               "rank_recall": {r: {reading: S._lists(v)
                                   for reading, v in by.items()}
                               for r, by in rank.items()},
               "rank_recall_averaged":
                   self.spec.raw["record"]["rank_recall_averaged"],
               "predictions": {"file": "predictions.csv.gz",
                               "sha256": hashlib.sha256(pred).hexdigest(),
                               "rows": len(rows), "columns": cols},
               "provenance": self.provenance}
        data = _bytes(doc)
        S._write_part(os.path.join(out, "result.json"), data)
        return hashlib.sha256(data).hexdigest()

    # -------------------------------------------------------------- checks
    def x1_problems(self, records, reruns, zero):
        """X1: every record, rerun and the weight-0 record valid, clean, from
        one commit, set of versions, spec and inputs (as M1)."""
        return S.m1_problems(records, reruns, self.spec, self.provenance) + [
            f"weight 0: {p.split(': ', 1)[1]}" for p in S.m1_problems(
                [], [{**zero, "rerun_of": 0}], self.spec, self.provenance)]

    def x2_problems(self, records):
        """X2: exactly the zero-shot configurations and the 9 blends into
        this winner, each once, in the spec's order, on the spec's job; every
        zero-shot answer the same at every k."""
        out = []
        got = [(r["trial"], r["step"], r["config_id"]) for r in records]
        want = [(t, c["kind"], S.config_id(c))
                for t, c in enumerate(self.configs)]
        if got != want:
            bad = next((i for i, (g, w) in enumerate(zip(got, want))
                        if g != w), min(len(got), len(want)))
            out.append(f"{len(got)} configurations, {len(want)} expected; "
                       f"first difference at trial {bad}")
        for r in records:
            if r["job"] != self.spec.job:
                out.append(f"trial {r['trial']}: on {r['job']}")
            if r["step"] == "zeroshot":
                for key in ("species_balanced", "species_crop"):
                    a = np.asarray(r["scores"][key])
                    if (a != a[:, :1]).any():
                        out.append(f"trial {r['trial']}: zero-shot differs "
                                   "between ks")
                        break
        return out

    def x3_problems(self):
        """X3: the search's manifest passed, unchanged since this step began
        (its sha256 in every record), and its winner the one blended into."""
        path = os.path.join(self.search_folder, S.MANIFEST)
        try:
            if sha256_file(path) != self.provenance["inputs_sha256"][
                    "search_manifest_sha256"]:
                return [f"{path} changed since the step began"]
            now = load_winner(self.spec, self.backbone, self.search_folder)
        except (SearchError, OSError, KeyError, ValueError) as e:
            return [str(e)]
        return [] if now == self.winner else ["the winner changed"]

    def x4_problems(self, zero):
        """X4: at weight 0 the blend is the winner: every number it stores,
        in every draw, exactly."""
        if zero["config_id"] != self.winner["config_id"]:
            return ["weight 0 of another winner"]
        a, b = zero["scores"], self.winner["scores"]
        return [f"weight 0 differs from the winner in {k}"
                for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]

    def x6_problems(self, records, shas):
        """X6: the index, and the two named results with their files, as
        recomputed from the JSON files."""
        out = index_problems(self.folder, records)
        fresh = S.read_records(self.folder)
        for which, kind in (("text_on", "blend"),
                            ("names_only", "zeroshot")):
            rec, ties = self.best(fresh, kind)
            where = os.path.join(self.folder, which)
            try:
                with open(os.path.join(where, "result.json"), "rb") as fh:
                    raw = fh.read()
                doc = json.loads(raw)
                with open(os.path.join(where, "predictions.csv.gz"),
                          "rb") as fh:
                    pred = fh.read()
            except (OSError, ValueError) as e:
                out.append(f"{which}/: {e}")
                continue
            if hashlib.sha256(raw).hexdigest() != shas[which]:
                out.append(f"{which}/result.json differs from the one "
                           "written")
            if (doc.get("trial"), doc.get("config_id"), doc.get("ties")) != (
                    rec["trial"], rec["config_id"],
                    [t["trial"] for t in ties]):
                out.append(f"{which}: not the one recomputed")
            if hashlib.sha256(pred).hexdigest() != (
                    doc.get("predictions") or {}).get("sha256"):
                out.append(f"{which}/predictions.csv.gz differs from its "
                           "hash")
        return out


# ----------------------------------------------------------------- reports
def _bytes(doc):
    return (json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")


def summary(rec):
    """One result: its configuration, means and SDs, and its mean recall at
    each k (balanced; over the draws), so the three results can be set
    against the number of reference crops."""
    s = rec["scores"]
    return {"trial": rec["trial"], "config": rec["config"],
            "config_id": rec["config_id"],
            **{k: s[k] for k in ("mean_balanced", "sd_balanced", "mean_crop",
                                 "sd_crop")},
            "recall_by_k": np.asarray(s["macro_balanced"]).mean(0).tolist()}


def compare(on, off, threshold_se):
    """Text on against text off, draw by draw (decision 6's rule): the mean
    difference of the balanced areas (on - off), its SE over the draws, which
    is higher, and whether the lower is tied with it."""
    a = np.asarray(on["scores"]["areas_balanced"], np.float64)
    b = np.asarray(off["scores"]["areas_balanced"], np.float64)
    d = a - b
    hi, lo = (a, b) if d.mean() >= 0 else (b, a)
    return {"mean_difference": float(d.mean()),
            "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "higher": "text_on" if d.mean() > 0 else
            "text_off" if d.mean() < 0 else "equal",
            "tied": metrics.paired_tie(hi, lo, threshold_se)}


def index_text(records):
    """text_index.csv's text: one row per configuration, in trial order."""
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(INDEX_COLUMNS)
    for r in records:
        c, s = r["config"], r["scores"]
        w.writerow([r["trial"], c["kind"], c["form"], c.get("weight", ""),
                    c.get("geometry", ""), c.get("enhancement", ""),
                    c.get("tta", ""), r["config_id"]]
                   + [repr(s[k]) for k in INDEX_COLUMNS[-4:]])
    return buf.getvalue()


def index_problems(folder, records):
    path = os.path.join(folder, INDEX)
    if not os.path.exists(path):
        return [f"{INDEX} missing"]
    with open(path, encoding="utf-8", newline="") as fh:
        return [] if fh.read() == index_text(records) else [
            f"{INDEX} differs from the JSON files"]
