# v3 search (schedule WP25, run in WP26)

The search for each backbone's best configuration on the OzFish validation
draws, and how every configuration is scored: the harness reads only stored
files (the WP24 embeddings, the WP23 draws, the WP22 split) and trains
nothing but the light classifiers below. Decisions and their evidence:
project doc *WP25 config decisions* (4 December 2026), cited here as
decisions 1–8. References are given in full there.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is searched and how it is scored. Committed before any WP25 code. Editable until WP26's first trial (WP25b adds the tree route, the Optuna settings and resume; the text manifest is pinned once extracted); frozen from then: a change is a new version (`v3.1`) in its own output folder (decision 7a). |
| `run.yaml` | Where from and where to. The only file with machine paths; it never changes what is produced. |
| `run.py` | Thin entry script: scores the step-1 configuration of a backbone (`--step1 --backbone <name>`) or one configuration file (`--config cfg.json`), records it as the backbone's next trial and rewrites `trials_index.csv`. The work is in `evaluate/search.py`. WP25b adds the Optuna driver. |
| `README.md` | This file. |

`PENDING` in `spec.yaml` marks a value still to be decided in WP25b or taken
on the workstation; the code refuses to run the part that needs it.

## Fields of `spec.yaml`

| Field | Value | Why |
|---|---|---|
| `spec_format`, `version`, `decided` | 1, v3, 2026-12-04 | Layout of this file; the output version; the date the decisions were settled. |
| `inputs.extract_spec`, `draws_spec`, `split_spec` | repo paths | Backbones, readouts and geometries come from the extraction spec; the ks from the draws spec; neither is copied here, so they cannot drift. |
| `inputs.*_sha256` | sha256 of each input | Pinned by content: a different file stops the run before anything is scored. The verification report and draws manifest prove WP24 and WP23 passed their checks; the record list gives each crop's survey (centring), the split each crop's partition (the pool for centring, whitening and label propagation). |
| `inputs.text_manifest_sha256` | null | The text vectors (decision 2) are extracted separately; text rules refuse to run until it is pinned, before WP26. |
| `score.job`, `test_job`, `additional_job` | main-validation, main-test, additional-test | The WP23 jobs: the score that chooses, the same score on test (WP27, reported), the additional scores (reported). |
| `score.ks` | 1, 5, 20, 50 | The method's grid (largest k 50, WP22); checked equal to the draws spec's main jobs. |
| `score.area` | trapezoid on ln k ÷ ln 50; weights 0.2057, 0.3829, 0.2943, 0.1171 | The method's area; the weights are recomputed from the ks and checked, so a changed k cannot leave stale weights. |
| `score.recall_within_species` | deployment_balanced | Decision 1: each query deployment's recall counts equally within its species, then the mean over species. Crops within a deployment are not independent; the deployment is the unit of the split and the draws. |
| `score.recall_also_stored` | per_crop | Decision 1: stored for every trial, never read by the search, ties or selection; in case Sareh prefers it (then the search is rerun) and to show whether the choice mattered. |
| `score.top_n_also_stored` | 3 | The method reports top-3 recall alongside the score (decision 5). |
| `processing.order` | L2 → average views → centre → whiten → L2 | Decision 3a: every view counts equally; means and covariances are not dominated by long raw vectors. As Hu, Pateux and Gripon (2022) and BioCLIP's few-shot code. |
| `processing.centring` | none or per survey; pool: all of the survey's crops in the partition scored, labels unused | Decision 3b: what SeaVision can do on a new survey. Transductive (uses the unlabelled queries); stated in the methods. |
| `processing.scaling` | none or whitening: Ledoit–Wolf, ZCA, same pool | Decision 3c: no shrinkage amount to choose; any rotation gives the same cosines after L2. |
| `processing.text_side` | final readout, views averaged, L2 only | Decision 3d: centring or whitening with image statistics would move image vectors relative to the text vectors (the modality gap; Liang *et al.*, 2022). |
| `rules.prototype` | squared Euclidean to the class mean | Decision 4b: SimpleShot, BioCLIP's code, prototypical networks; LDA with an identity covariance is exactly this, so the two nest. |
| `rules.lda` | scikit-learn, lsqr, shrinkage auto, equal priors; nearest prototype at k = 1 | Decision 4a–b: published implementation; its limit where no within-species spread exists. |
| `rules.probe` | C = 0.1, 1, 10 (scikit-learn form); L-BFGS, 1,000 iterations, tol 1e-4 | Decision 4b: scikit-learn's default C and a decade either side; CLIP's linear-probe settings; the penalty relaxes as k grows. |
| `rules.mlp` | on a fixed C = 1 probe; widths d/4 and d; alpha 1e-5, 1e-4, 1e-3; scikit-learn MLPClassifier training defaults; output layer starts at zero | Decision 4b: one hidden layer added to the probe (the method); CLIP-Adapter's quarter width; scikit-learn's defaults; starts exactly at the probe. |
| `rules.knn` | 20 neighbours, weights exp(cos/T), T = 0.007, 0.07, 0.7 | Decision 4b: Wu *et al.* (2018) as DINO uses it; DINO found 20 neighbours best. |
| `rules.labelprop` | all of the partition's crops as nodes; K = 10, 30, 100; γ 3, α 0.99, 20 conjugate-gradient iterations | Decision 4b: Iscen *et al.* (2019); K half-decades around Douze *et al.*'s (2018) best 30. |
| `rules.zeroshot` | scientific, common, taxonomic + common; the model's logit scale; no processing | Decisions 2 and 3d. |
| `rules.text_backbones` | the four image–text backbones | The method: text rules only where a text encoder exists. |
| `rules.ties` | nearest prototype, then lowest AphiaID | Decision 4d: no result depends on array order. |
| `blend` | after the search, into each text backbone's winner; w = 0.25, 0.5, 0.75 × 3 forms; weighted sum of probabilities | Decision 4c: WiSE-FT's two-step pattern and centre weight; Tip-Adapter; the sum rule (Kittler *et al.*, 1998), not the product rule, which would let soft k-NN's zeros veto. |
| `search_space` | readouts and geometries from the extraction spec; `average` = the four geometries; enhancement, TTA, routes | The method's search space; `tree_route` PENDING (WP25b, after WP16). |
| `procedure.step1_default` | final, square_m10, no enhancement or TTA, no processing, nearest prototype, direct | The method's step 1. |
| `procedure.step2_readouts.keep` | 3 | The method's step 2. |
| `procedure.search` | TPE, 500 trials, first 100 random, seed 12345, sequential | The method's steps 4–6; sequential trials keep the search reproducible (decision 4d). How repeats count: PENDING (WP25b). |
| `ties` | balanced areas; tied if mean difference < 2 × SD/√10 (n − 1); identical tied; winner the highest mean, equal means by earliest trial | Decision 6, as agreed with Sareh. Descriptive: the draws share crops, so the SE is optimistic and the tied set a minimum (Dietterich, 1998; Nadeau and Bengio, 2003). |
| `seeds` | 12345; MLP seed sha256('{seed}\|mlp\|{job}\|{draw}\|{k}'); TPE 12345 | Decision 4d: sha256 as the split and draws; the same MLP seed for every configuration at a draw and k keeps comparisons paired. |
| `determinism` | deterministic algorithms, no TF32, float32 classifiers, float64 statistics; reruns exact | Decision 4d: a trial rerun on the same workstation must match exactly (as WP24's re-embedding check did). |
| `record` | one JSON per trial; config id = sha256 of its canonical JSON; index, manifest and winner computed from the JSON files | Decisions 5 and 7c. |

## A configuration (decision 7b)

Canonical JSON with only the fields that apply: `backbone`, `readout`,
`geometry`, `enhancement`, `tta`, `centring`, `scaling`, `rule` with its own
settings, `route`, and `blend` (post-search step only). Zero-shot has no
processing fields and exists only for the text backbones; `native` only for
SigLIP 2. Its sha256 is its id; a configuration already scored is reused,
not recomputed. A missing, extra or out-of-range field is refused.

```json
{"backbone": "clip_laion2b", "readout": "cls@17", "geometry": "average",
 "enhancement": "none", "tta": "mirror", "centring": "survey",
 "scaling": "whitening", "rule": {"name": "probe", "C": 1.0},
 "route": "direct"}
```

`rule` is `{"name": ...}` plus its own settings, each a value from
`spec.yaml` and of one type: `probe` `C`, `mlp` `width_fraction` and
`alpha`, `knn` `T` (floats); `labelprop` `K` (a whole number). So `1` and
`1.0` cannot both name a setting, and one configuration has one id
(`evaluate.search.canonical`: keys sorted, no spaces, ASCII).

**Refused for now** (project doc, 7 December 2026): zero-shot and the blend,
until the text extraction exists and `text_manifest_sha256` is set; the tree
route, until WP25b.

## Output (`run.yaml` `out`)

```
results/v3_search/<backbone>/
  trials/<trial>_<config id>.json   one per trial, trial number in 5 digits (written as .part, then renamed)
  trials_index.csv                  computed from the JSON files
  search_manifest.json              commit, spec and input hashes, versions, GPU, counts, timings, winner, ties, checks
  winner/                           the winner's full record (decision 5)
```

## Before WP26 (decision 7a)

WP25c is a smoke run, not a timing run: every rule at its most expensive
setting, both routes, the largest backbone, SigLIP 2 and one small backbone,
on the OzFish training partition (never scored), writing no scores. Timing
is read from WP26's first trials.
