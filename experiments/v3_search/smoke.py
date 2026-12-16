#!/usr/bin/env python3
"""WP25c: the smoke run (schedule WP25; project doc "WP25 config
decisions", "WP25c", points (a)-(d), 14 December 2026). Thin: the work is
in evaluate/search.py and evaluate/draws.py.

    python experiments/v3_search/smoke.py --out <empty folder outside the repo>
    python experiments/v3_search/smoke.py --text --out <another empty folder>

What it is for: the real code, on real embeddings at real sizes, once,
before WP26's first trial freezes the spec, so that a crash, a GPU memory
limit, an operation with no deterministic version or numerical trouble
shows now and not after the freeze (decision 7a). It scores nothing that
counts: no validation data, and no score is written anywhere.

  draws    one job, `smoke-train`, on the training partition (point b), by
           WP23's own draw code (the sha256 orders, the job's name in every
           hash): 69 species, each usable at k = 50 in training and none in
           a held-out genus, the first 69 in sha256 order; 10 draws, the
           spec's ks, at least q_min queries. Written in the draws layout to
           <out>/draws/smoke-train/, never into the real draws folder.
  runs     per backbone (point d: DINOv3 H+, SigLIP 2, Bio-DINO), each
           rule at its most expensive setting on both routes (label
           propagation direct only): 11 configurations, with the heaviest
           processing (the four geometries averaged with mirror, SigLIP 2's
           native geometry instead; CLAHE; survey centring; whitening) and
           the patch mean at the earliest intermediate layer. Each is
           scored twice on the device, through `Vectors` and `score_trial`,
           never `run_trial` (point a: which then refused text backbones,
           a refusal lifted on 16 December 2026), so nothing is recorded.
  writes   <out>/smoke_report.json: per configuration only whether it ran
           (and the error if not), the seconds, the peak GPU memory, whether
           every vector and every number scored was finite, and whether the
           second scoring equalled the first exactly, in every number
           score_trial returns and in the raw score matrices (a sha256 over
           the rule's and the prototype's scores, each draw and k, compared
           in memory). No score (point c).

--text (16 December 2026) does the same for the text step
(evaluate/text_step.py), on the same training job, for the four text
backbones, each at its heaviest images (as above):

  zero-shot  the three forms: scored, then its full record made (rank
             recall, predictions)
  blends     all nine into each of four stand-in winners, the cases whose
             probabilities differ in kind: nearest prototype and LDA on the
             direct route (the logit scale; LDA's k = 1), label propagation
             (negatives clipped), soft k-NN on the tree route (species
             excluded). Besides running, finite and repeating exactly, weight
             0 must give the stand-in winner's own scoring, every number.

Refuses: uncommitted changes; an --out that is not empty or lies inside
the repository, run.yaml's results folder or its draws folder; inputs whose
sha256 differs from the specs; any crop in the job's draws or pool that is
not a training crop (point c). Exits 0 only if every configuration ran,
was finite and repeated exactly.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
from extract.provenance import device_info, git_state, versions  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402

JOB = "smoke-train"
PARTITION = "train"
N_SPECIES = 69                    # the real job's count (point b)
BACKBONES = ("dinov3_vith16plus", "siglip2_naflex", "bio_dino_252")
PROTOTYPE_TREE_T = 0.07           # point d (any T costs the same)


class SmokeError(Exception):
    pass


# ================================================================== draws
def smoke_draws(inp, dspec, folder, n_species=N_SPECIES, job=JOB):
    """The training job (point b), written to folder/<job>/ in the draws
    layout (draws.csv.gz, species.csv). -> its species, in species order."""
    labels, deps, crop_id = D.v3_pool(inp, PARTITION)
    kmax, q_min = dspec["largest_k"], dspec["q_min"]
    eligible = [sp for sp in deps
                if inp.genus_of.get(sp) not in inp.heldout
                and D.usable(deps[sp].values(), kmax, q_min=q_min)]
    chosen = D.sha256_order(eligible, f"{dspec['seed']}|{job}|species|")
    chosen = chosen[:n_species]
    if len(chosen) < n_species:
        raise SmokeError(f"only {len(chosen)} species are usable at k = "
                         f"{kmax} in {PARTITION} outside the held-out genera "
                         f"(need {n_species})")
    species = D.species_sort(chosen)
    sub = {sp: deps[sp] for sp in species}
    res = D.make_draws(labels, sub, dspec["n_draws"], kmax, q_min,
                       dspec["seed"], max_tries=dspec["max_attempts"],
                       order="sha256", job=job, crop_id=crop_id)
    rows = []
    for d in range(dspec["n_draws"]):
        for sp in species:
            s = res["draws"][d][sp]
            for r, key in enumerate(s["ref"][:kmax], 1):
                rows.append([d, sp, "ref", r, key, crop_id[key],
                             inp.recs[key][1]])
            for key in s["query"]:
                rows.append([d, sp, "query", "", key, crop_id[key],
                             inp.recs[key][1]])
    srows = [[sp, inp.name_of.get(sp, ""), inp.genus_of.get(sp, ""),
              int(inp.genus_of.get(sp) in inp.heldout), kmax, 0,
              len(sub[sp]), sum(sub[sp].values())]
             + [res["attempts"][d][sp] for d in range(dspec["n_draws"])]
             for sp in species]
    out = os.path.join(folder, job)
    os.makedirs(out)
    with open(os.path.join(out, "draws.csv.gz"), "wb") as fh:
        fh.write(D._gz_bytes(D._csv_bytes(D.DRAW_COLUMNS, rows)))
    with open(os.path.join(out, "species.csv"), "wb") as fh:
        fh.write(D._csv_bytes(D.SPECIES_COLUMNS + [
            f"attempt_{d}" for d in range(dspec["n_draws"])], srows))
    return species


def smoke_job(spec, run, folder, job=JOB):
    """The search's Job over the training draws: the spec and run.yaml as
    they are, with the job added in memory and the draws folder pointed at
    the smoke run's own. -> (job, spec, run) for the smoke run."""
    spec_s = copy.copy(spec)
    spec_s.jobs = dict(spec.jobs, **{job: {"partition": PARTITION,
                                           "ks": list(spec.ks)}})
    run_s = dict(run, draws=folder)
    return search.Job(spec_s, run_s, job), spec_s, run_s


def check_training_only(job, run):
    """Point c: every crop in the job's pool is a training crop, read again
    from the split file itself (the draws' rows index the pool, so this
    covers them; Job also refuses a draw naming a crop outside its
    partition). -> problems (empty if none)."""
    part = {key: p for key, _s, _sp, _g, _h, p, _pub in D._csv_rows(
        D.input_path(run, "split_crops_sha256"), D.SPLIT_COLUMNS)}
    bad = sorted({k for k in job.pool_keys if part.get(k) != PARTITION})
    return [f"{len(bad)} crops not in {PARTITION}, e.g. {bad[:3]}"] if bad \
        else []


# ========================================================= configurations
def configs(spec, backbones=None):
    """Point d: per backbone (BACKBONES unless given), each rule at its most
    expensive setting on both routes (label propagation on the direct route
    only), the heaviest processing, the patch mean at the earliest
    intermediate layer. Each checked by the search's own check_config."""
    R = spec.rules
    backbones = BACKBONES if backbones is None else backbones
    rules = [({"name": "prototype"}, "direct"),
             ({"name": "prototype", "T": PROTOTYPE_TREE_T}, "tree"),
             ({"name": "lda"}, "direct"), ({"name": "lda"}, "tree")]
    for rt in ("direct", "tree"):
        rules.append(({"name": "probe", "C": max(R["probe"]["C"])}, rt))
    for rt in ("direct", "tree"):
        rules.append(({"name": "mlp",
                       "width_fraction": max(R["mlp"]["width_fraction"]),
                       "alpha": min(R["mlp"]["alpha"])}, rt))
    for rt in ("direct", "tree"):
        rules.append(({"name": "knn", "T": min(R["knn"]["T"])}, rt))
    rules.append(({"name": "labelprop", "K": max(R["labelprop"]["K"])},
                  "direct"))
    out = []
    for b in backbones:
        bb = spec.backbones[b]
        means = sorted((int(a.split("@")[1]), a) for a in bb["arrays"]
                       if a.startswith("patch_mean@"))
        geometry = "native" if "native" in bb["geometries"] else "average"
        for rule, route in rules:
            cfg = {"backbone": b, "readout": means[0][1],
                   "geometry": geometry, "enhancement": "clahe",
                   "tta": "mirror", "centring": "survey",
                   "scaling": "whitening", "rule": dict(rule),
                   "route": route}
            search.check_config(cfg, spec)
            out.append(cfg)
    return out


def text_configs(spec):
    """--text: per text backbone, the three zero-shot forms, then the four
    stand-in winners, each at the heaviest images (configs' geometry, CLAHE
    and mirror) and, for the winners, its readout and processing."""
    rules = [({"name": "prototype"}, "direct"), ({"name": "lda"}, "direct"),
             ({"name": "labelprop", "K": max(spec.rules["labelprop"]["K"])},
              "direct"),
             ({"name": "knn", "T": min(spec.rules["knn"]["T"])}, "tree")]
    out = []
    for b in spec.rules["text_backbones"]:
        base = configs(spec, (b,))[0]
        out += [c for c in text_step.zeroshot_configs(spec, b)
                if all(c[k] == base[k] for k in ("geometry", "enhancement",
                                                 "tta"))]
        for rule, route in rules:
            out.append({**base, "rule": rule, "route": route})
            search.check_config(out[-1], spec)
    return out


class TextVectors:
    """run_smoke's `vectors` for --text: a zero-shot configuration's image
    side, or a stand-in winner's vectors as the search reads them."""

    def __init__(self, vectors, texts):
        self.vectors, self.texts = vectors, texts

    def views(self, *a):
        return self.vectors.views(*a)

    def __call__(self, cfg, job):
        if cfg.get("kind") == "zeroshot":
            return text_step.image_side(self.vectors, cfg, job,
                                        self.texts[cfg["backbone"]])
        return self.vectors(cfg, job)


def text_scorer(vectors, texts, route):
    """run_smoke's `scorer` for --text: everything the text step computes
    from one configuration; a weight 0 that is not the stand-in winner is an
    error, which names no number."""
    def score(cfg, spec, job, X, device, _tr):
        text = texts[cfg["backbone"]]
        if cfg.get("kind") == "zeroshot":
            T = text.vectors[cfg["form"]]
            out = [text_step.score_zeroshot(X, T, job)]
            each = text_step.zeroshot_rankings(X, T, text.scale, job)
        else:
            b = text_step.Blender(cfg, spec, job, vectors, text, route,
                                  device)
            mix = spec.raw["blend"]
            pairs = [(w, f) for w in mix["weights"] for f in mix["forms"]]
            out = text_step.score_blends(b, [(0.0, text.forms[0])] + pairs)
            own, _ = search.score_trial(cfg, spec, job, X, device, route)
            bad = sorted(k for k in own if not np.array_equal(own[k],
                                                              out[0][k]))
            if bad:
                raise SmokeError(f"weight 0 is not the winner: {bad}")
            each = b.rankings(*pairs[-1])
        each = text_step.once(each)
        rank = search.rank_recall(each, spec, job, route)
        _, rows = search.prediction_rows(each, spec, job, route)
        return (out, rank, [[float(p) for p in r[10:15]] for r in rows]), None
    return score


# ==================================================================== run
def _numbers(x):
    """Every number in a nested result, as one float64 array."""
    if isinstance(x, dict):
        parts = [_numbers(v) for _k, v in sorted(x.items())]
    elif isinstance(x, (list, tuple)):
        parts = [_numbers(v) for v in x]
    elif isinstance(x, np.ndarray):
        return x.astype(np.float64).ravel()
    elif isinstance(x, (int, float, np.integer, np.floating)) and \
            not isinstance(x, bool):
        return np.array([float(x)])
    else:
        return np.zeros(0)
    return np.concatenate(parts) if parts else np.zeros(0)


def _hashed(fn):
    """fn() with search._scores wrapped for its duration: a running sha256
    of every score matrix it returns (the rule's and the prototype's, each
    draw and k, in order), so two scorings compare on their raw numbers and
    not only on the recalls computed from their top three. -> (fn(), hex)."""
    h, orig = hashlib.sha256(), search._scores

    def wrapped(*a, **kw):
        out = orig(*a, **kw)
        for m in out:
            m = np.ascontiguousarray(np.asarray(m, dtype=np.float64))
            h.update(repr(m.shape).encode())
            h.update(m.tobytes())
        return out
    search._scores = wrapped
    try:
        return fn(), h.hexdigest()
    finally:
        search._scores = orig


def run_smoke(cfgs, spec, job, vectors, device, route, log=print,
              scorer=None):
    """Each configuration read once and scored twice. -> one entry per
    configuration, holding no score (point c)."""
    import torch
    scorer = scorer or search.score_trial
    cuda = str(device).startswith("cuda")
    if cuda:
        # CUDA starts lazily, on its first use. Nothing before the scoring
        # uses the GPU (vectors are read and processed on the CPU), so the
        # first peak-memory reset would come before CUDA has started, which
        # PyTorch refuses ("Invalid device argument": WP25c's first run,
        # 14 December). Start it here, once.
        torch.cuda.init()
    entries = []
    for i, cfg in enumerate(cfgs, 1):
        e = {"config": cfg, "config_id": search.config_id(cfg), "ran": False,
             "error": None, "vectors_finite": None, "scores_finite": None,
             "identical_results": None, "identical_raw": None,
             "seconds": {}, "peak_gpu_bytes": None}
        try:
            t0 = time.time()
            X = vectors(cfg, job)
            e["seconds"]["vectors"] = time.time() - t0
            e["vectors_finite"] = bool(np.isfinite(X).all())
            tr = route if cfg.get("route") == "tree" else None
            if cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            (first, _), h1 = _hashed(
                lambda: scorer(cfg, spec, job, X, device, tr))
            e["seconds"]["first"] = time.time() - t0
            t0 = time.time()
            (second, _), h2 = _hashed(
                lambda: scorer(cfg, spec, job, X, device, tr))
            e["seconds"]["second"] = time.time() - t0
            if cuda:
                e["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated(
                    device))
            a, b = _numbers(first), _numbers(second)
            e["scores_finite"] = bool(a.size > 0 and np.isfinite(a).all())
            e["identical_results"] = bool(a.shape == b.shape and
                                          np.array_equal(a, b))
            e["identical_raw"] = h1 == h2
            e["ran"] = True
            del first, second, a, b                 # no score leaves here
        except Exception as err:                    # noqa: BLE001
            e["error"] = f"{type(err).__name__}: {err}"[:1000]
            if cuda:
                torch.cuda.empty_cache()
        e["ok"] = bool(e["ran"] and e["vectors_finite"]
                       and e["scores_finite"] and e["identical_results"]
                       and e["identical_raw"])
        entries.append(e)
        log(f"{i:2d}/{len(cfgs)} {line(e)}")
    return entries


def line(e):
    c = e["config"]
    if c.get("kind") == "zeroshot":
        c = {**c, "rule": {"name": f"zeroshot {c['form']}"}, "route": "direct"}
    rule = c["rule"]["name"] + "".join(
        f" {k}={v}" for k, v in sorted(c["rule"].items()) if k != "name")
    s = e["seconds"]
    mem = "" if e["peak_gpu_bytes"] is None else \
        f", peak {e['peak_gpu_bytes'] / 2**30:.1f} GiB"
    if not e["ran"]:
        return f"FAIL {c['backbone']:18s} {rule:34s} {c['route']:6s} " \
               f"{e['error']}"
    return (f"{'ok  ' if e['ok'] else 'FAIL'} {c['backbone']:18s} {rule:34s} "
            f"{c['route']:6s} {s.get('vectors', 0):.0f}+"
            f"{s.get('first', 0):.0f}+{s.get('second', 0):.0f} s{mem}; "
            f"finite {e['vectors_finite'] and e['scores_finite']}, "
            f"identical {e['identical_results'] and e['identical_raw']}")


def _real(p):
    return os.path.normcase(os.path.realpath(p))


def refuse_out(out, run, root=ROOT):
    """--out must be empty and outside the repository, the results folders
    and the draws folder (compared as real paths, case folded on Windows)."""
    o = _real(out)
    for name, p in (("the repository", root), ("run.yaml's out", run["out"]),
                    ("run.yaml's out_text", run["out_text"]),
                    ("run.yaml's draws", run["draws"])):
        p = _real(p)
        if o == p or o.startswith(p.rstrip(os.sep) + os.sep):
            raise SmokeError(f"--out lies inside {name} ({p})")
    if os.path.exists(o) and os.listdir(o):
        raise SmokeError(f"--out {o} is not empty")


def summary(entries):
    n_ok = sum(e["ok"] for e in entries)
    return n_ok == len(entries) and len(entries) > 0, \
        f"{n_ok} of {len(entries)} configurations ran, finite and identical"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True,
                    help="an empty folder outside the repository")
    ap.add_argument("--run", default=os.path.join(ROOT, "experiments",
                                                  "v3_search", "run.yaml"))
    ap.add_argument("--device", help="overrides run.yaml's device")
    ap.add_argument("--text", action="store_true",
                    help="the text step's smoke run instead")
    args = ap.parse_args(argv)
    gs = git_state(ROOT)
    if gs["dirty"] is not False:
        sys.exit("refusing to run: uncommitted changes in the repository "
                 f"(or git unavailable): {gs['status']}")
    run = load_yaml_strict(args.run)
    try:
        refuse_out(args.out, run)
        spec_path = os.path.join(ROOT, run["spec"])
        repo = os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(spec_path))))
        spec = search.Spec(spec_path, repo)
        pins = search.check_pins(spec, run)
        dspec = load_yaml_strict(os.path.join(repo,
                                              spec.raw["inputs"]["draws_spec"]))
        D.validate_v3_spec(dspec)
        # refused before anything is read
        cfgs = text_configs(spec) if args.text else configs(spec)
        if args.text:
            pins["text_manifest_sha256"] = text_step.text_pin(spec, run)
        classify.deterministic()             # before any CUDA work
        import torch
        dev = torch.device(args.device or run["device"])
        inp = D.v3_inputs(run, dspec, repo)
        os.makedirs(args.out, exist_ok=True)
        dfolder = os.path.join(args.out, "draws")
        species = smoke_draws(inp, dspec, dfolder)
        job, spec_s, run_s = smoke_job(spec, run, dfolder)
        bad = check_training_only(job, run)
        if bad:
            raise SmokeError("point c: " + "; ".join(bad))
        route = search.job_route(spec_s, run_s, job)
        print(f"smoke-train: {len(species)} species, {len(job.pool_keys)} "
              f"crops in the pool, {[len(d['q_rows']) for d in job.draws]}"
              " queries per draw")
        vec, scorer = search.Vectors(spec_s, run_s), None
        if args.text:
            texts = {b: text_step.Text(spec_s, run_s, b, job.species)
                     for b in spec.rules["text_backbones"]}
            vec = TextVectors(vec, texts)
            scorer = text_scorer(vec, texts, route)
        t0 = time.time()
        entries = run_smoke(cfgs, spec_s, job, vec, dev, route, scorer=scorer)
    except (search.SearchError, D.DrawError, processing.ProcessingError,
            SmokeError) as e:
        sys.exit(f"\nSMOKE RUN NOT RUN: {e}")
    ok, text = summary(entries)
    import scipy
    import sklearn
    v = versions()
    v.update({"python": platform.python_version(),
              "scikit-learn": sklearn.__version__, "scipy": scipy.__version__})
    report = {"what": ("text step" if args.text else "WP25c") + " smoke run: "
              "no score is recorded (point c)",
              "provenance": {"commit": gs["commit"], "dirty": gs["dirty"],
                             "spec_sha256": spec.sha256,
                             "run_yaml_sha256": D.sha256_file(args.run),
                             "inputs_sha256": pins, "versions": v,
                             "device": device_info(dev)},
              "job": {"name": JOB, "partition": PARTITION,
                      "species": len(species), "draws": len(job.draws),
                      "pool": len(job.pool_keys),
                      "queries_per_draw": [len(d["q_rows"])
                                           for d in job.draws],
                      "references_at_k": {str(k): len(job.draws[0]["refs"][k]
                                                      [0]) for k in job.ks}},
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
