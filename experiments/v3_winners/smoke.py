#!/usr/bin/env python3
"""WP27's smoke run (schedule WP27; project doc "WP27 config decisions",
point 7, 17 December 2026). Thin: the work is in evaluate/winners.py,
evaluate/draws.py and the search's own smoke run
(experiments/v3_search/smoke.py), whose rules it keeps.

    python experiments/v3_winners/smoke.py --out <empty folder outside the repo>

What it is for: the additional tests ask for two things nothing has run on
real embeddings, k = 100 and about 250 candidate species. This does both once,
on training crops, before WP26's first trial, so that a crash, a GPU memory
limit or a result that does not repeat shows now and not once the test set is
open. It scores nothing that counts: no validation or test crop is read, and
no score is written anywhere.

  draws    one job, `smoke-winners`, on the training partition, by WP23's own
           draw code and additional-test's own rule: every species usable
           there, each to its largest k up to 100; two draws (every draw has
           the same species and the same number of references). The held-out
           genera are kept in: without them training could hold fewer species
           than the test set, and nothing is trained here. The species that
           reach k = 100 stand in for the 33. Written to <out>/draws/.
  runs     the per-k tests and the k = 100 curve, through
           evaluate/winners.py: the eleven stand-in winners of WP25c (every
           rule at its most expensive setting on both routes, the heaviest
           images and processing) on DINOv3 H+; then, on BioCLIP 2.5 Huge,
           label propagation as the winner with one blend into it and names
           only. Each is scored twice, its per-crop rows made and recounted
           (W5) in memory.
  writes   <out>/smoke_report.json: per configuration only whether it ran
           (and the error if not), the seconds, the peak GPU memory, whether
           every number was finite, and whether the second scoring equalled
           the first exactly.

Refuses: uncommitted changes; an --out that is not empty or lies inside the
repository or a results or draws folder; inputs whose sha256 differs from the
specs; a crop outside training; a test with fewer species than the real one.
Exits 0 only if every configuration ran, was finite and repeated exactly.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from evaluate import classify, processing, search, text_step  # noqa: E402
from evaluate import draws as D  # noqa: E402
from evaluate import winners as W  # noqa: E402
from extract.provenance import device_info, git_state, versions  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402


def _search_smoke():
    s = importlib.util.spec_from_file_location("v3_search_smoke", os.path.join(
        ROOT, "experiments", "v3_search", "smoke.py"))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OLD = _search_smoke()
SmokeError, PARTITION = OLD.SmokeError, OLD.PARTITION      # training
JOB = "smoke-winners"
N_DRAWS = 2
BACKBONE, TEXT_BACKBONE = "dinov3_vith16plus", "bioclip25_huge"


# ================================================================== draws
def smoke_draws(inp, dspec, folder, job=JOB, n_draws=N_DRAWS):
    """The training job, by additional-test's rule, written to folder/<job>/
    in the draws layout. -> {species: largest usable k}"""
    labels, deps, crop_id = D.v3_pool(inp, PARTITION)
    ks, q_min = dspec["jobs"]["additional-test"]["ks"], dspec["q_min"]
    k_max = {}
    for sp in deps:
        ok = D.usable_at(deps[sp].values(), ks, q_min=q_min)
        if any(ok.values()):
            k_max[sp] = max(k for k in ks if ok[k])
    species = D.species_sort(k_max)
    sub = {sp: deps[sp] for sp in species}
    res = D.make_draws(labels, sub, n_draws, k_max, q_min, dspec["seed"],
                       max_tries=dspec["max_attempts"], order="sha256",
                       job=job, crop_id=crop_id)
    rows = []
    for d in range(n_draws):
        for sp in species:
            s = res["draws"][d][sp]
            for r, key in enumerate(s["ref"][:k_max[sp]], 1):
                rows.append([d, sp, "ref", r, key, crop_id[key],
                             inp.recs[key][1]])
            for key in s["query"]:
                rows.append([d, sp, "query", "", key, crop_id[key],
                             inp.recs[key][1]])
    srows = [[sp, inp.name_of.get(sp, ""), inp.genus_of.get(sp, ""),
              int(inp.genus_of.get(sp) in inp.heldout), k_max[sp],
              int(k_max[sp] == max(ks)), len(sub[sp]), sum(sub[sp].values())]
             + [res["attempts"][d][sp] for d in range(n_draws)]
             for sp in species]
    out = os.path.join(folder, job)
    os.makedirs(out)
    with open(os.path.join(out, "draws.csv.gz"), "wb") as fh:
        fh.write(D._gz_bytes(D._csv_bytes(D.DRAW_COLUMNS, rows)))
    with open(os.path.join(out, "species.csv"), "wb") as fh:
        fh.write(D._csv_bytes(D.SPECIES_COLUMNS + [
            f"attempt_{d}" for d in range(n_draws)], srows))
    return k_max


def smoke_jobs(spec, run, folder, job=JOB, n_draws=N_DRAWS):
    """The additional tests over the training job, its pool every training
    crop; refused if any holds fewer species than the real test.
    -> ({test: job}, what read_draws gave)"""
    keys, surveys = processing.partition_pool(
        D.input_path(run, "records_crops_sha256"),
        D.input_path(run, "split_crops_sha256"), PARTITION)
    read = W.read_draws(dict(run, draws=folder), job)
    jobs = W.additional_jobs(spec, read, job, n_draws, keys, surveys,
                             expected=False)
    small = [f"{t}: {j.C} of {spec.expected(t)}" for t, j in jobs.items()
             if j.C < spec.expected(t)]
    if small:
        raise SmokeError("fewer species in training than the real tests "
                         f"have: {small}")
    return jobs, read


# ================================================================ scoring
def configs(spec):
    """The stand-in winners: WP25c's eleven on BACKBONE; then label
    propagation, the heaviest on GPU memory, on TEXT_BACKBONE."""
    ss = spec.search
    heavy = [c for c in OLD.configs(ss, (TEXT_BACKBONE,))
             if c["rule"]["name"] == "labelprop"]
    return OLD.configs(ss, (BACKBONE,)) + heavy


def results_of(spec, cfg):
    """What is scored for a stand-in winner: on a text backbone, also one
    blend into it and one zero-shot configuration on the same images."""
    ss = spec.search
    out = {"text_off": cfg}
    if cfg["backbone"] in ss.rules["text_backbones"]:
        out["text_on"] = text_step.blend_configs(
            ss, cfg["backbone"], search.config_id(cfg))[-1]
        out["names_only"] = [c for c in text_step.zeroshot_configs(
            ss, cfg["backbone"]) if all(c[k] == cfg[k] for k in (
                "geometry", "enhancement", "tta"))][-1]
    return out


def scorer(spec, run, jobs, read, vectors):
    """run_smoke's scorer: every result of a stand-in winner on every test,
    as winners.Backbone scores it, each recounted from its per-crop rows; a
    recount that differs is an error, which names no number."""
    ss, tol = spec.search, spec.raw["record"]["recount_tolerance"]

    def score(cfg, _spec, _job, _X, device, _route):
        todo, out = results_of(spec, cfg), []
        for test, job in jobs.items():
            route = search.job_route(ss, run, job)
            text = text_step.Text(ss, run, cfg["backbone"], job.species) \
                if len(todo) > 1 else None
            each = W.rankings(ss, todo, job, vectors, text, route, device)
            for r, e in each.items():
                e = text_step.once(e)
                scores, rank, by_k = W.numbers(e, ss, job, route, False)
                cols, rows = search.prediction_rows(e, ss, job, route)
                rec = {"result": r, "test": test, "species": job.species,
                       "ks": job.ks, "scores": scores, "rank_recall": rank,
                       "by_k": by_k, "queries_per_draw": [
                           len(d["q_rows"]) for d in job.draws]}
                bad = W.recount_problems(
                    rec, search.predictions_bytes(cols, rows), read[2],
                    W.species_taxa(ss, job, route), tol)
                if bad:
                    raise SmokeError(f"W5: {bad[:2]}")
                out.append((scores, rank, by_k, np.array(
                    [[float(p) for p in row[10:15]] for row in rows])))
        return out, None
    return score


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True,
                    help="an empty folder outside the repository")
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_winners", "run.yaml"))
    ap.add_argument("--device", help="overrides run.yaml's device")
    args = ap.parse_args(argv)
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    own = load_yaml_strict(args.run)
    try:
        path = os.path.join(ROOT, own["spec"])
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(path))))
        run = load_yaml_strict(os.path.join(repo, own["search_run"]))
        for out in (run["out"], own["out"]):
            OLD.refuse_out(args.out, dict(run, out=out))
        spec = W.Spec(path, repo)
        pins = search.check_pins(spec.search, run)
        pins["text_manifest_sha256"] = text_step.text_pin(spec.search, run)
        dspec = load_yaml_strict(os.path.join(
            repo, spec.search.raw["inputs"]["draws_spec"]))
        cfgs = configs(spec)
        classify.deterministic()             # before any CUDA work
        import torch
        dev = torch.device(args.device or own["device"])
        inp = D.v3_inputs(run, dspec, repo)
        os.makedirs(args.out, exist_ok=True)
        folder = os.path.join(args.out, "draws")
        smoke_draws(inp, dspec, folder)
        jobs, read = smoke_jobs(spec, run, folder)
        bad = OLD.check_training_only(jobs["k1"], run)
        if bad:
            raise SmokeError("not training crops: " + "; ".join(bad))
        print(f"{JOB}: " + ", ".join(
            f"{t} {j.C} species (the real test {spec.expected(t)})"
            for t, j in jobs.items())
            + f"; {len(jobs['k1'].pool_keys)} crops in the pool")
        vec = W.Kept(search.Vectors(spec.search, run))
        t0 = time.time()
        entries = OLD.run_smoke(cfgs, spec.search, jobs["k1"], vec, dev, None,
                                scorer=scorer(spec, run, jobs, read, vec))
    except (search.SearchError, D.DrawError, processing.ProcessingError,
            SmokeError) as e:
        sys.exit(f"\nSMOKE RUN NOT RUN: {e}")
    ok, text = OLD.summary(entries)
    import scipy
    import sklearn
    v = versions()
    v.update({"python": platform.python_version(),
              "scikit-learn": sklearn.__version__, "scipy": scipy.__version__})
    report = {"what": "WP27 smoke run: no score is recorded",
              "provenance": {"commit": gs["commit"], "dirty": gs["dirty"],
                             "spec_sha256": spec.sha256,
                             "search_spec_sha256": spec.search.sha256,
                             "run_yaml_sha256": D.sha256_file(args.run),
                             "inputs_sha256": pins, "versions": v,
                             "device": device_info(dev)},
              "job": {"name": JOB, "partition": PARTITION, "draws": N_DRAWS,
                      "pool": len(jobs["k1"].pool_keys),
                      "species": {t: j.C for t, j in jobs.items()},
                      "queries_per_draw": {t: [len(d["q_rows"])
                                               for d in j.draws]
                                           for t, j in jobs.items()}},
              "configurations": entries, "minutes": (time.time() - t0) / 60,
              "passed": ok}
    with open(os.path.join(args.out, "smoke_report.json"), "w",
              encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print(f"\n{text}; {report['minutes']:.0f} minutes")
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
