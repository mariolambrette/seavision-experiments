# v3 winners (schedule WP27)

Two jobs, in this order. **Choose:** once every search is finished, take the
three backbones whose winners scored best on OzFish validation forward to
retraining, and commit that choice. **Score:** only then read the test set, and
score every winner on it once. The test scores are reported; they choose
nothing. Decisions and their evidence, with full references: project doc *WP27
config decisions*, points 1–7 (17 December 2026), cited here as point 1 and so
on.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is chosen and scored. Committed before the code that reads it and before WP26's first trial; frozen from that trial: a change is a new version (`v3.1`) in its own output folder. |
| `run.yaml` | Where from and where to. The only file here with machine paths; it never changes what is produced. |
| `run.py` | Thin entry script (the work is in `evaluate/winners.py`): `--choose`, `--backbone <name>`, `--summary`. |
| `smoke.py` | The smoke run on training crops, before WP26 (below). |
| `chosen.json` | The choice, written by `run.py --choose` once the searches are finished and then committed. Absent until then. |
| `README.md` | This file. |

**The scoring is the search's** (point 1). A winner is scored on test by the same
code, at the same configuration, as on validation (`experiments/v3_search/`,
`evaluate/search.py`, `evaluate/text_step.py`), and that code is not changed
here. These rules have a spec of their own because the search's freezes at
WP26's first trial and its sha256 is in every record: a later correction here
must not lock anyone out of the search's results.

## Running it

    python experiments/v3_winners/run.py --choose
    (commit and push chosen.json)
    python experiments/v3_winners/run.py --backbone bioclip2
    ... one command per backbone, all eight
    python experiments/v3_winners/run.py --summary

`--choose` refuses until every search and every text step is finished and
passed, naming those that are not. `--backbone` scores that backbone's results
again on validation, then each test once, then runs the checks; killed at any
point, the same command carries on with what is missing. Half a run left by
another commit is refused: keep its folder aside and start again. Nothing about
a score is printed before every check has passed. All of them refuse uncommitted
changes and inputs whose sha256 differs from the search spec's.

## Fields of `spec.yaml`

| Field | Value | Why |
|---|---|---|
| `spec_format`, `version`, `decided` | 1, v3, 2026-12-17 | Layout of this file; the output version; the date the points were settled. |
| `inputs.search_spec` | repo path | How a configuration is scored. Not pinned by hash: each search manifest records the sha256 of the spec it was made with, and one made with another is refused. |
| `choose.from`, `needs` | all eight backbones; every search manifest and every text step's manifest, passed | Nothing on validation is left to settle when the test set is first read (point 2). Never a choice from seven. |
| `choose.winner`, `score`, `keep` | the image-only winner; mean balanced area on validation; 3 | Agreed with Sareh (26 November: on validation, not test); image-only because retraining changes the image encoder (*WP25 config decisions*, the text part, point 3). Choosing and reporting on the same data flatters the score (Cawley and Talbot, 2010), so the choice is made on validation and finished before test is read. |
| `choose.equal_means` | the backbone listed first in the extraction spec | A fixed key, so the choice never depends on the order of files. Practically impossible. |
| `choose.tied_with_third` | reported | The search's tie rule (decision 6), on the per-draw differences from the third. |
| `choose.per_crop` | reported | Recall is balanced by deployment within a species (decision 1 of WP25); this says whether weighting it per crop would have chosen otherwise. Never used. |
| `choose.committed`, `committed_holds`, `table` | `chosen.json` in the repository, without scores; everything in `choice.json` with the results | The commit shows the choice came before the test scores. The repository is public, so the file holds only the three, any tied with the third, every result's configuration and the manifests' sha256, which pin the scores without showing them. |
| `choose.rule_first` | this file the same as at the commit each search ran from | Read back from git, line endings ignored. Fixing the analysis before the outcome is seen is what separates a prediction from hindsight (Nosek *et al.*, 2018). |
| `test.only_if` | `chosen.json` committed, and equal to the choice worked out again | A hand edit, a missing file or a changed search stops it, with the test set unread (point 2). |
| `test.results` | every backbone's winner (`text_off`); a text backbone's best blend (`text_on`) and best zero-shot (`names_only`) | Always all of them, at the settings fixed on validation (point 4). |
| `test.first` | each result scored again on validation, every number equal to the one stored | The searches are held to one commit, but this runs from a later one (it holds `chosen.json`): this shows the code, the libraries and the machine still give what the search gave (point 5). |
| `test.scored`, `printed` | once, never overwritten; nothing printed until every check passes | The harm in reading a test set again is letting what it said shape the next analysis (Dwork *et al.*, 2015). A crashed run is finished by the same command. A correction made after a score was seen is a new version beside the old one (point 5). |
| `test.tests.main` | `main-test`: the 69 fixed species, k = 1, 5, 20, 50, the area | The same score as validation's on other deployments: the two jobs differ only in the partition. |
| `test.tests.per_k` | `additional-test`: at each k, every species usable there (249, 221, 147, 93, 47), assigned among themselves; no area | Performance on everything that can be tested at each k (WP23 decision 1). Accuracy falls as classes are added and rises with examples (Triantafillou *et al.*, 2020), and here both change with k: every score is given with its number of species, and drawn as a curve only with that caveat (point 3). The counts are checked against the draws. |
| `test.tests.k100_curve` | the 33 species usable at k = 100 in validation and test, at k = 1, 5, 20, 50, 100; no area | The one curve past k = 50 whose species do not change (WP23 decision 1). No area: it would invite comparison with the score's, which is over other species and ks. |
| `test.candidates` | the species of the test | Each test is a job of its own for the search's code, so the classes, the priors (1 over their number), the tree and the tie-breaks follow its species. |
| `test.pool` | every OzFish crop in the test partition | As `main-test`: what centring, whitening and label propagation see is the survey's crops, not the species tested. |
| `test.chooses` | nothing | The three are fixed before the test set is read; no test score changes them (Sareh, 26 November). |
| `record.per_crop` | as the search's winners | Retrained models are scored on the same draws, so they can be compared draw by draw, species by species and crop by crop. Averages hide where a system fails (Burnell *et al.*, 2023). Other numbers can be made again: scorings repeat exactly (point 6). |
| `record.per_species`, `per_draw`, `over_draws` | recall per species, draw and k, both weightings; macro, top-3, genus, family and order recall per draw; means and SDs | As the search's trials and winners. The species are listed in every record because they change between tests. |
| `record.manifest`, `manifest_checks`, `summary` | one manifest per backbone, checks W1–W6; one summary at the end | Written only if every check passes, and then the folder is closed; below. |
| `record.recount_tolerance` | 1e-12 | W5 adds the same numbers in another order, so it can differ by rounding. |

## Checks

A backbone's `winners_manifest.json` is written only if every one passes, and
then its folder is closed.

| Check | What |
|---|---|
| W1 | Every record's numbers finite and in their shapes, made with no uncommitted changes, from one commit, one set of versions, specs and inputs. |
| W2 | Every result and test there, once each, on the spec's number of species, and the species those of the draws. |
| W3 | `chosen.json` as committed equals a fresh choice; the configurations scored are the ones in it; this spec unchanged since the searches. |
| W4 | The validation rescoring equal to the stored numbers, every one. |
| W5 | Every recall and area worked out again from the per-crop files by separate code; the crops in them exactly the draws'. |
| W6 | Every per-crop file equal to the sha256 in its record. The manifest then records the sha256 of every file, and the summary checks them all. |

## Output (`run.yaml` `out`)

```
results/v3_winners/
  choice.json                         the eight winners in order, with scores; the three; ties with the third;
                                      whether the three would differ per crop
  <backbone>/validation.json          the rescoring on validation (W4)
  <backbone>/scores/<result>_<test>.json            one scoring: configuration, species, recalls, provenance
  <backbone>/predictions/<result>_<test>.csv.gz     its per-crop record
  <backbone>/winners_manifest.json    the checks, every file's sha256, the results
  summary.csv, summary.json           once all eight are closed: validation and test side by side
```

`<result>` is `text_off`, `text_on` or `names_only`; `<test>` is `main`, `k1`,
`k5`, `k20`, `k50`, `k100` or `k100_curve`.

## Before WP26 (point 7)

    python experiments/v3_winners/smoke.py --out <an empty folder outside the repo>

A smoke run on the OzFish training partition, writing no score: the per-k tests
and the k = 100 curve at real sizes, which nothing before has used (k = 100;
about 250 species), for every rule at its most expensive setting on the largest
backbone (DINOv3 H+), and for names only and one blend on BioCLIP 2.5 Huge. Two
draws, each scored twice. The species are chosen by `additional-test`'s own
rule; the held-out genera are kept in, since without them training could hold
fewer species than the test set, and nothing is trained.

## References

Burnell, R. *et al.* (2023) 'Rethink reporting of evaluation results in AI',
*Science*, 380(6641), pp. 136–138, https://doi.org/10.1126/science.adf6369.
Cawley, G.C. and Talbot, N.L.C. (2010) 'On over-fitting in model selection and
subsequent selection bias in performance evaluation', *Journal of Machine
Learning Research*, 11, pp. 2079–2107.
Dwork, C. *et al.* (2015) 'The reusable holdout: preserving validity in adaptive
data analysis', *Science*, 349(6248), pp. 636–638,
https://doi.org/10.1126/science.aaa9375.
Nosek, B.A. *et al.* (2018) 'The preregistration revolution', *Proceedings of the
National Academy of Sciences*, 115(11), pp. 2600–2606,
https://doi.org/10.1073/pnas.1708274114.
Triantafillou, E. *et al.* (2020) 'Meta-Dataset: a dataset of datasets for
learning to learn from few examples', *International Conference on Learning
Representations*, https://doi.org/10.48550/arXiv.1903.03096.