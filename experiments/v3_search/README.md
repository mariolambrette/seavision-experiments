# v3 search (schedule WP25, run in WP26)

The search for each backbone's best configuration on the OzFish validation
draws, and how every configuration is scored: the harness reads only stored
files (the WP24 embeddings, the WP23 draws, the WP22 split) and trains
nothing but the light classifiers below. Decisions and their evidence:
project doc *WP25 config decisions*, cited here as decisions 1–8 (WP25a,
4 December 2026) and 9–14 (WP25b, 8 December 2026), and as points 1–3 of the
text part (16 December 2026). References are given in full there.

**The search is image-only and the same for all eight backbones.** Text asks a
question of its own, whether names improve on the images, so it is scored
afterwards, in a text step with its own output (`procedure.text_step`;
`evaluate/text_step.py`). It never changes a backbone's winner.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is searched and how it is scored. Committed before the code that reads it (WP25a's values before WP25a's code; WP25b's, in fields of their own, before WP25b's). Editable until WP26's first trial; frozen from then: a change is a new version (`v3.1`) in its own output folder (decision 7a). |
| `run.yaml` | Where from and where to. The only file with machine paths; it never changes what is produced. |
| `run.py` | Thin entry script, one backbone per command, scoring only the procedure's own steps (WP25b code part 4: `--config` removed, so no configuration chosen by hand can enter a backbone's ties): `--step1` the default configuration; `--step2` (after step 1) every readout under the four processing options; `--search` the TPE search over step 2's three readouts to the 500th ask, then the reruns, the winner's record and the search manifest; `--rerun <trial>` one recorded trial rescored into `reruns/` and compared exactly. `--text`, for a text backbone whose search is complete, the text step (the work is in `evaluate/text_step.py`). Each records its trials and rewrites `trials_index.csv`; killed at any point, the same command resumes. The work is in `evaluate/search.py`; a tree-route configuration reads WP16's tree through `evaluate.taxonomy.load()` (`search.job_route`). All eight backbones run (the four text backbones were refused from 9 to 16 December, while zero-shot was still to join the search and the blend its manifest). |
| `benchmark_backbones.ps1` | Runs `run.py` unattended: four backbones on one GPU, one command after another (below). It scores nothing itself. |
| `smoke.py` | The smoke runs on training crops (WP25c; `--text`). |
| `README.md` | This file. |

Nothing in `spec.yaml` is `PENDING` any more. `inputs.text_manifest_sha256`
was pinned on 16 December 2026, once the text vectors were verified
(`experiments/v3_text/`); only the text step reads them. WP25b's values are
in fields of their own (`search_space.tree_route` and `prototype_T`,
`probabilities`, `procedure.step2_readouts` and `search`, `record`,
`inputs.tree_*`), and so are the text step's (`procedure.text_step`; it also
amended `blend`): the sections `rules`, `processing`, `ties`, `seeds` and
`determinism` are unchanged since WP25a, as the code requires.

## Running all eight unattended

    .\experiments\v3_search\benchmark_backbones.ps1 -Gpu 0
    .\experiments\v3_search\benchmark_backbones.ps1 -Gpu 1    (in a second window)
    .\experiments\v3_search\benchmark_backbones.ps1 -Status   (at any time)

"One backbone per command, never a loop" was made because loops that carried on
hid two crashes. The queue does go on to the next backbone after a failure
(Mario, 18 December 2026), so it is built so that a failure cannot be hidden:

- a backbone is done only when its passed manifest is on disk (the search's, and
  the text step's for a text backbone), never because a command ended well;
- a command that fails is run again a minute later (the same command resumes),
  five attempts in all, then that backbone is left and the next one starts; one
  whose manifest checks failed is never run again;
- every failed attempt is shown in red, kept in `failures_gpu<n>.txt` (only ever
  added to) and listed at the end, put right or not;
- the last thing shown is the state of its backbones, read back from disk, and
  it exits 0 only if all are done. `-Status` shows the same for all eight, whether
  each queue is running, and when each search last wrote a record.

The same line started again passes over what is done and goes on with the rest.
Its logs are in `v3_search_queue`, beside `run.yaml`'s `out`. Nothing may be
committed or changed in the clone while it runs: `run.py` refuses uncommitted
changes, and a backbone's records must all come from one commit.

## Fields of `spec.yaml`

| Field | Value | Why |
|---|---|---|
| `spec_format`, `version`, `decided`, `decided_wp25b`, `decided_text_step` | 1, v3, 2026-12-04, 2026-12-08, 2026-12-16 | Layout of this file; the output version; the dates WP25a's, WP25b's and the text step's decisions were settled. |
| `inputs.extract_spec`, `draws_spec`, `split_spec` | repo paths | Backbones, readouts and geometries come from the extraction spec; the ks from the draws spec; neither is copied here, so they cannot drift. |
| `inputs.*_sha256` | sha256 of each input | Pinned by content: a different file stops the run before anything is scored. The verification report and draws manifest prove WP24 and WP23 passed their checks; the record list gives each crop's survey (centring), the split each crop's partition (the pool for centring, whitening and label propagation). |
| `inputs.text_manifest_sha256` | sha256 of `embeddings/v3_text/text_manifest.json` | The text vectors (decision 2), made and verified by `experiments/v3_text/` (checks V1–V6). The manifest holds each backbone's vectors' sha256 and logit scale, so pinning it pins them all. Checked by the code that reads them (the text step). |
| `inputs.tree_spec`, `tree_manifest_sha256` | repo path; sha256 of `taxonomy/v3/tree_manifest.json` | WP16's tree, read only through `evaluate.taxonomy.load()`, which checks every file against the manifest; the manifest is pinned here, so the tree the search used cannot change unnoticed. The route's levels come from the tree spec (`tree.route_ranks`), not copied. |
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
| `blend` | in the text step, into each text backbone's image-only winner; w = 0.25, 0.5, 0.75 × 3 forms; weighted sum of probabilities | Decision 4c: WiSE-FT's two-step pattern and centre weight; Tip-Adapter; the sum rule (Kittler *et al.*, 1998), not the product rule, which would let soft k-NN's zeros veto. |
| `blend.probabilities.tree_route`, `prototype`, `lda_at_k1` | a tree-route winner's own species probabilities; on the direct route nearest prototype (and LDA at k = 1, which is it) at the backbone's logit scale | Text part, point 2: the question is whether text improves the winner, so the winner is what the blend starts from. On the tree route the temperature is searched because it changes predictions (10a), so rebuilding at the logit scale would blend into another classifier; on the direct route it changes none. At w = 0 the blend gives the winner back (checked, X4). |
| `blend.ties` | the winner's own score, then nearest prototype, then lowest AphiaID | Label propagation's small negative scores are clipped when they become probabilities, so classes the winner ranks apart can tie there; its own score settles them as it did. |
| `search_space` | readouts and geometries from the extraction spec; `average` = the four geometries; enhancement, TTA, routes | The method's search space. |
| `search_space.tree_route.combine`, `scored` | product of the conditionals along each species' path; every species scored | Decision 9a: Mario's direction (WP16 decision 1) that probabilities are carried down the tree, never a greedy descent, so a doubtful early step can be overturned. The multiplicative approach (Silla and Freitas, 2011, §4.1; YOLO9000's WordTree, Redmon and Farhadi, 2017); the most probable root-to-leaf path (Kosmopoulos *et al.*, 2015). Not the sum along the path: one-child nodes would add unearned credit. |
| `…node_classes`, `node_references`, `node_priors`, `prototype_prior`, `lda_priors` | children holding candidate species; all the references beneath each child, unbalanced; priors proportional to the candidate species beneath each child | Decision 9b: the priors multiply along the path to exactly 1/C for every species, as on the direct route and as macro recall weighs them (equal priors would skew it 30-fold among the 69). Most rules carry it through the reference counts; nearest prototype adds log(prior), LDA's discriminant with an identity covariance (Hastie, Tibshirani and Friedman, 2009, §4.3). Priors are not searched. |
| `…rule_at_nodes`, `knn_neighbours`, `lda_at_k1`, `mlp_seed`, `not_for_rules` | the configuration's rule and settings at every node; k-NN with min(20, n); LDA at k = 1 nearest prototype at T = 0.07; the MLP's seed gains the node; not label propagation or zero-shot | Decision 9c: one base classifier at every node (as Hernandez, Sucar and Morales, 2013). Label propagation is linear in its labels, so its tree route is its direct route (shown on synthetic worlds); zero-shot is direct only (text part, point 4 of the names table), in the text step. |
| `…one_child_nodes`, `ties` | probability 1, no classifier; ties by the direct route's prototype score, then lowest AphiaID | Decision 9d. Scores are summed as log-probabilities (the same ranking as the product, without underflow). |
| `search_space.prototype_T` | 0.007, 0.07, 0.7 | Decision 10a: on the tree route the temperature changes predictions, so it is searched there (soft k-NN's grid; CLIP's temperature was initialised at 0.07, Radford *et al.*, 2021); on the direct route it changes none and is absent. |
| `probabilities` | prototype softmax(−d²/2T), T = 0.07 for reporting; the other rules as the blend | Decision 10: one answer for the tree route, the winner's record and rank recall, the same on every backbone; the blend keeps each text backbone's logit scale. |
| `procedure.step2_readouts` | each readout at the step-1 defaults under the four processing options (36 configurations, 20 for SigLIP 2); its best of the four; the best three kept, ties with the third reported | Decision 12a, a change to the method as agreed with Sareh (to put to her): raw intermediate readouts can carry massive activations in a few dimensions (Sun *et al.*, 2024; Darcet *et al.*, 2024), which centring and whitening remove, so a pass without them could discard them unfairly. |
| `procedure.step1_default` | final, square_m10, no enhancement or TTA, no processing, nearest prototype, direct | The method's step 1. |
| `procedure.step2_readouts.keep` | 3 | The method's step 2. |
| `procedure.search` | TPE, 500 trials, first 100 random, seed 12345, sequential | The method's steps 4–6; sequential trials keep the search reproducible (decision 4d). |
| `procedure.search.duplicates`, `history` | count and reuse; Optuna's history holds search trials only | Decision 11b: exactly 500 asks; a suggestion already scored (in the search, or in step 1 or 2) returns its stored result and counts (Optuna's FAQ). |
| `procedure.search.optuna`, `tpe_settings`, `encoding`, `ask_order`, `objective` | Optuna 5.1.0; multivariate, grouped TPE, no constant liar; each setting asked only where it applies | Decisions 11a and 13: the multivariate kernel models interactions (Watanabe, 2023), `group` lets it work on a conditional space; Optuna pinned because `group` is experimental. |
| `procedure.search.trial_seed`, `storage`, `resume` | a new sampler before each ask, seeded from sha256; `{trial}` is the search's ask number, 0–499; no Optuna database; resume by the same command | Decision 11c: the study is rebuilt from the trial records before every ask, so a killed run, resumed, makes exactly the suggestions of an uninterrupted one; refused on another commit or Optuna version, and `.part` files discarded. The ask number, not the record's trial number (agreed 8 December, code part 3): it is Optuna's own numbering of the history it sees, and does not depend on how many step-1 and step-2 trials came first. |
| `procedure.search.encoding` (as coded) | parameters `readout`, `geometry`, `enhancement`, `tta`, `rule`, `<rule>_<setting>` (`probe_C`, `mlp_width_fraction`, `mlp_alpha`, `knn_T`, `labelprop_K`), `route`, `prototype_T`, `centring`, `scaling`, each categorical over the spec's list | Decision 11a. Each setting has a name of its own, so one name always has one list of choices. The readouts are step 2's three, in the extraction spec's order; rules in the spec's order (zero-shot is not one of them); geometries in the extraction spec's order, then `average`. |
| `procedure.text_step` | after a text backbone's search manifest: every zero-shot configuration (60, or 72 for SigLIP 2) and the 9 blends into the winner; text off, text on (the best blend) and names only (the best zero-shot) always reported; chooses nothing; own folder and manifest | Text part, points 1 and 3 (16 December 2026). Zero-shot uses no reference crops, so it is reported beside the winner, as CLIP (Radford *et al.*, 2021, §3.1) and BioCLIP 2 (Gu *et al.*, 2025, Table 1) report it apart from few-shot results. The three backbones for retraining are chosen on image-only winners: retraining changes the image encoder, and ordinary fine-tuning weakens its match to the text side (Nam, Heo and Lee, 2024). The best blend is reported whether or not it wins, since it is the best of nine picked on validation. |
| `…zeroshot_ties` | lowest AphiaID | Nearest prototype, the other rules' tie-break, would read reference crops. No two of the 69 species share a name in any form; seven pairs of the 545 share a common name. |
| `…manifest_checks` | X1 records valid, one commit; X2 the zero-shot set and the blends exactly, each once, zero-shot the same at every k; X3 the search manifest passed and unchanged; X4 w = 0 gives the winner's stored areas exactly; X5 the best blend and the best zero-shot rerun exactly; X6 index and named results recomputed | As M1–M6: the manifest is written only if every check passes. |
| `ties` | balanced areas; tied if mean difference < 2 × SD/√10 (n − 1); identical tied; winner the highest mean, equal means by earliest trial | Decision 6, as agreed with Sareh. Descriptive: the draws share crops, so the SE is optimistic and the tied set a minimum (Dietterich, 1998; Nadeau and Bengio, 2003). |
| `seeds` | 12345; MLP seed sha256('{seed}\|mlp\|{job}\|{draw}\|{k}'); TPE 12345 | Decision 4d: sha256 as the split and draws; the same MLP seed for every configuration at a draw and k keeps comparisons paired. |
| `determinism` | deterministic algorithms, no TF32, float32 classifiers, float64 statistics; reruns exact | Decision 4d: a trial rerun on the same workstation must match exactly (as WP24's re-embedding check did). |
| `record` | one JSON per trial; config id = sha256 of its canonical JSON; index, manifest and winner computed from the JSON files | Decisions 5 and 7c. |
| `record.manifest_checks`, `rerun_check`, `repeat_record` | M1–M6; the winner, then the scored trials in trial order, each rerun only if it brings a value not yet covered, until every value the scored trials hold is covered; a repeat records the trial it repeats | Decision 12b: the manifest is written only if every check passes (M1 records valid, one commit, clean tree, one set of versions; M2 numbering, step 2 complete, exactly 500 asks; M3 every suggestion replayed; M4 repeats; M5 reruns exact in both areas, every draw; M6 index, winner and ties recomputed, `winner/` as written); reruns cover every code path with no number to choose. Read exactly on 9 December 2026 (code part 4): a trial adding no value is skipped (a median of about 18 reruns per backbone, against about 100 rerunning every trial passed), and values the search never scored are listed in the manifest rather than failing it. |
| `record.rank_recall` | genus, family and order recall by summed probability, and by the predicted species' ancestors | Decision 9d: the summed reading on both routes answers whether the tree route reaches a more accurate genus (WP28's route swap is the named test); the ancestors' reading, calibration-free, in the supplement (Bertinetto *et al.*, 2020). |
| `record.rank_recall_averaged` | over_species | Decided 8 December (WP25b code part 2): each query right or wrong at the rank, balanced by deployment within its species, then the mean over species, as the score; per crop stored too. Under this weighting the summed reading is the call that maximises expected recall at the rank (each taxon weighs as much as its species); averaged over taxa, it would lean against taxa with few species. As per-level results on iNat21 (Valmadre, 2022), whose validation set holds 10 images per species. |

## A configuration (decision 7b)

Canonical JSON with only the fields that apply: `backbone`, `readout`,
`geometry`, `enhancement`, `tta`, `centring`, `scaling`, `rule` with its own
settings, and `route`. `native` is only for SigLIP 2. Label propagation's `route` is always `direct` (decision 9c);
nearest prototype carries `T` only on the tree route (decision 10a), e.g.
`"rule": {"name": "prototype", "T": 0.07}, "route": "tree"`. Its sha256 is its id; a configuration already scored is reused,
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

**Refused:** zero-shot and the blend. They are not configurations of the
search: they belong to the text step, whose records are kept apart.
The tree route runs from WP25b's code part 2 (8 December 2026).

## Output (`run.yaml` `out`)

```
results/v3_search/<backbone>/
  trials/<trial>_<config id>.json   one per trial, trial number in 5 digits (written as .part, then renamed);
                                    a search trial also holds `search`: its ask number, seed, Optuna parameters
                                    and the readouts it was asked over; a repeat (decision 11b) holds
                                    `repeat_of`, the earlier trial it repeats, and no numbers
  trials_index.csv                  computed from the JSON files; a repeat's row gives `repeat_of`, numbers empty
  reruns/<trial>_<config id>.json   M5's reruns (and --rerun's), named by the trial rerun: its configuration and
                                    its numbers rescored from scratch; never read with trials/, so never in the
                                    ties, the index, the repeats or Optuna's history
  winner/winner.json                the winner, its ties, genus, family and order recall both ways (9d), how its
                                    probabilities were made, the predictions file's sha256
  winner/predictions.csv.gz         one row per draw, k and query: true species, deployment, top-5 species and
                                    their probabilities (decision 10), the summed-reading taxon at each rank
                                    (gzip with no name and time 0: the same rows give the same bytes)
  search_manifest.json              provenance, counts, step 2, winner, ties, sensitivity items, timings against
                                    the budget, the reruns and the values never scored, winner.json's sha256, the
                                    checks; written only if M1-M6 pass, and then the folder is closed
  search_manifest.failed.json       instead, if a check fails: every check's problems; the backbone is refused
                                    from then on (a failed check is examined, never run again until it passes)
```

The text step's (`run.yaml` `out_text`; `run.py --text`, for a text backbone
whose search is complete):

```
results/v3_search_text/<backbone>/
  trials/<trial>_<config id>.json   as the search's: the zero-shot configurations in the spec's order (trials 0-59,
                                    0-71 for SigLIP 2), then the 9 blends into the winner
  weight_zero.json                  the blend at w = 0, made in the same pass as the 9: it must be the winner (X4)
  text_index.csv                    computed from the JSON files, one row per configuration
  reruns/<trial>_<config id>.json   the best zero-shot and the best blend, rescored from scratch (X5)
  text_on/, names_only/             the best blend's and the best zero-shot's full record, as winner/:
                                    result.json and predictions.csv.gz
  text_step_manifest.json           provenance (the search manifest's sha256 among the inputs), the three results
                                    with their recall at each k, text on against text off, the checks; written
                                    only if X1-X6 pass, and then the folder is closed
  text_step_manifest.failed.json    instead, if a check fails; the step is refused from then on
```

A text configuration is canonical JSON too: `{"backbone", "kind": "zeroshot",
"form", "geometry", "enhancement", "tta"}` or `{"backbone", "kind": "blend",
"winner", "weight", "form"}`, `winner` being the winner's configuration id.

## Before WP26 (decision 7a)

`smoke.py --text` is the same for the text step: the three zero-shot forms and
the nine blends into four stand-in winners for each text backbone, weight 0
checked against each winner's own scoring.

WP25c is a smoke run, not a timing run: every rule at its most expensive
setting, both routes, the largest backbone, SigLIP 2 and one small backbone,
on the OzFish training partition (never scored), writing no scores. Timing
is read from WP26's first trials.