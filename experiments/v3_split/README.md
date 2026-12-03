# v3 split (schedule WP22)

Divides every record of the four shard sets into train, validation and test
for the v3 backbone optimisation (*Fish crop species classification – Backbone
optimisation method*). The search scores on OzFish validation; each winner is
scored once on OzFish test; retraining (WP29) trains on train. Decisions and
their evidence: project doc *WP22 config decisions* (2 December 2026), cited
here as D1–D9.

| File | What it is |
|---|---|
| `spec.yaml` | **How** records are divided and what a draw must hold. `rules` fixed now; `limits` filled in from the trial run and committed before the real draw. Never edited once the real draw has run: a change is a new version (`v3.1`). |
| `run.yaml` | Where from and where to. The only file with machine paths; it never changes what is produced. |
| `README.md` | This file. |
| `records.py`, `trial.py`, `real_draw.py`, `publish.py` | The four runs, in order (code in `splits/`). |
| `published/` | The published split (written by `publish.py`; see its README). |

## Order of work

1. **Record list.** Keys from the shard tars themselves; everything else about
   a record (group, species, genus, survey, site, institution) from the
   collation, plus the FathomNet groups file for inferred groups. Written once
   and read by steps 2 and 4. Cross-checked against dev_v1's split files
   (check 14) but never read from them.
2. **Trial run.** 200 draws under `rules`, seeds `trial-1` … `trial-200`,
   counts only (no embedding or result is read). Writes the species usable at
   each k (shared validation–test set, and each alone, with and without
   held-out-genus species) and every standard's value per draw.
   `trial.py --kgrid` counts the same 200 draws at a finer grid of k (1, 5,
   10, 20 … 120, with 75), into `trial_kgrid/`, with proposed limits at
   k = 50, 75 and 100. Only the counting changes: `rules`, the seeds and
   the draws are the same, and the record list is still checked against
   `rules` (3 December; Mario, to see the species–k relationship and the
   middle ground Sareh suggested). `genera.csv` gives each eligible genus's
   size (species, species usable at k = 20, crops, deployments) beside how
   often it was held out, to measure any lean of the unseen standard
   towards large genera.
3. **Limits.** The largest k is decided from the trial's species-by-k plot
   alone (100, unless 50 brings in many more species; agreed with Sareh,
   26 November, who also suggested a middle ground). Decided 3 December:
   **50**, with the three winners also scored up to k = 100. Then every
   limit, the unseen minimum included, is placed where at least 98% of
   trial draws meet it, so about 95% meet all. Written into `limits` and
   committed; the trial's manifest records which of its proposals equals
   the committed limits (`spec_limits_match`).
4. **The real draw** (`real_draw.py`). Seed 12345, then 12346, … up to 10
   attempts; the first draw meeting every limit is kept, and every attempt
   is logged. Each record of the record list is labelled and written to
   `<out>/split/`; checks 1–12 then run on the files as written (12 draws and
   writes everything a second time and compares). Only if all pass is the
   folder kept; otherwise nothing is, and the reasons go to
   `split.failed.json`. Check 13 comes with the published files (step 5);
   check 14 ran when the record list was built.

   `<out>/split/` holds `split_<set>.csv.gz` for each shard set (lock_v1's
   columns `key, source, split, group, heldout_genus`, read by existing code,
   plus `partition` and `public_id`; `split` is train, validation, test,
   heldout or ungrouped), `groups.csv` (every unit drawn and its partition),
   `heldout_genera.csv`, `fixed_species.csv` (the shared set at the largest
   k, with each species' held-out flag and whether it is also usable at
   k = 100, for the winners' extra scoring), `draw_attempts.json` and
   `split_manifest.json` (provenance, inputs, limits, values, counts, checks,
   file hashes).
5. **The published files** (`publish.py`). The split per public unit, keyed
   on each source's own identifiers, to `<out>/published/`: OzFish
   deployments (video id), FishWIO videos (video name; one shooting per
   video, checked), FathomNet images (image UUID; ~470,000 rows, for the
   Zenodo deposit), held-out genera with their AphiaIDs, the fixed species
   set and a README saying how to rebuild every label; YOLO-BRUV is all test
   by rule. **Check 13** rebuilds every record's label from these files
   alone and requires the working files exactly; only then is the folder
   kept. The small files are copied into `experiments/v3_split/published/`
   for the repository. Then back up with `sync_storage.ps1 -Task push-derived
   -Execute`.

## `rules`

**inputs** — sha256 of the two collation files, the FathomNet groups file
and the four shard build manifests (taken 2 December 2026; all equal to the
values lock_v1 recorded on 13 October and WP24 on 1 December). A mismatch
stops the run. dev_v1's split files are pinned for check 14 only.

**sets, expected_records, expected_ungrouped** — every record of `crops`,
`square-m00`, `square-m10` and `background` gets one label (check 1); the
counts are the WP7 shard builds. Ungrouped records (17 FishWIO videos with no
metadata row; FathomNet crops with no inferred group) belong to no partition
(check 10).

**key_rule** — how a shard key finds its collation record, as
`pipeline/build_shards.py`.

**sources** — what is divided, in what proportions, balanced within what (D7a).

| Source | Divided by | train/val/test | Balanced within |
|---|---|---|---|
| OzFish | deployment (video) | 40/30/30 | survey |
| FishWIO | shooting | 0/50/50 | site |
| FathomNet | inferred group | 70/15/15 | institution |
| YOLO-BRUV | — | all test | — |

Proportions agreed with Sareh, 26 November. Survey E is balanced like the
others. FishWIO is balanced by site so validation and test cover the same
sites. A group whose records name more than one stratum takes the one most
of its records name; each such group is pinned in `stratum_conflicts`, and
the record list stops if the data disagree (D7e: one FishWIO shooting,
`20160305_E045.0400_S12.6700`, kept whole under Ilot Mtsamboro). Background records follow their deployment's partition (check 7).

**rounding, rounding_ties, take_order** — largest remainder within each
stratum, integer arithmetic only: plain rounding fails small strata (30% of
2 groups gives one each to validation and test and none to training). Exact
ties are broken in sha256 order of the partitions for that stratum, so they
fall at random but repeatably; a fixed order (first written as train →
validation → test) always gave validation the extra group whenever it tied
with test, which skews FishWIO (41 shootings over 19 sites) towards
validation (D7a, corrected 3 December). Counts are fixed before the groups
are ordered, so check 6 can verify them. Groups are put in hash order (below), then taken validation, test,
train.

**heldout_genera** — 5 genera, at random, from those with at least 2 species
usable at k = 20 over all OzFish deployments, counted before any division so
the list does not depend on the draw (D7b). Genus from the WoRMS lineage,
never the species name (WP6a). Every record of a held-out genus carries
`heldout_genus = 1` and never enters training; in training groups it is
labelled `heldout` and kept as a second unseen-genus test, reported
separately (D4).

**usable** — a species is usable at k if its deployments can be divided so
that some hold at least k crops and the rest at least 10 (D1). Units are
crops, as the method's score. Exact: `evaluate.draws.usable_at`, the one
function the split and the WP23 draws both use.

**standards** — counted on OzFish, crops set (D3–D5):
- *fixed_set*: species usable at the largest k in both validation and test
  (the score's one fixed species set);
- *unseen*: held-out-genus species usable at k = 20 in test deployments (the
  SeaVision case: an unseen genus on a new survey);
- *shares*: each partition's share of species-level crops, by deployment,
  near 40/30/30;
- *heldout_cap*: how much of training the held-out genera take.

FathomNet, FishWIO and YOLO-BRUV are reported, not required.

**public_ids** — the published split is keyed on each source's own
identifiers, so it can be rebuilt from the public releases (check 13); no
images are published (D9). FishWIO and YOLO-BRUV paths are not stored in the
collation, but each uid is a hash of its path, so they are recovered exactly
from the raw archive.

**order, seed, max_attempts, trial** — seed 12345 (Mario). No
random-number library: within each stratum, groups are sorted by sha256 of
`"{seed}|{job}|{stratum}|{group}"` and taken in that order; the held-out
genera are the first five eligible genera sorted by sha256 of
`"{seed}|genera||{genus}"`. NumPy does not promise the same shuffle from the
same seed across versions; sha256 order can be repeated in any language or
version, even by hand (D7d, revised 2 December). A failed draw is redrawn
whole with the next seed, never patched; at most 10 attempts. Trial seeds are
`trial-1` … `trial-200`, so no trial draw can be the real one (D6).

## `limits`

Set 3 December 2026 from the 200 trial draws, every limit by one rule: at
least 98% of trial draws meet it (D6). So each standard alone rejects no
more than 2% of trial draws, about 5% together: guards against unusual
splits, not a way of choosing among typical ones.

| Limit | Value | From |
|---|---|---|
| `largest_k` | 50 | species-by-k plot (D2): shared set 68 species at 50, 35 at 100 |
| `fixed_set_min` | 61 | shared set at k = 50, held-out species included |
| `unseen_min` | 6 | unseen species in test at k = 20 (D4: first fixed at 10; at 10 it rejected 25% of draws and made big genera about 1.4 times as likely to be held out) |
| `share_band_points` | 3.1 | largest OzFish share deviation, rounded up to 0.1 |
| `heldout_cap_percent` | 26.0 | held-out share of training's crops, rounded up to 0.5 |
| `fixed_set_includes_heldout` | true | D7b, confirmed after the trial (with them in, the backbone score does not depend on which genera are held out) |

*Lethrinus* stays eligible (D7b, 3 December).

## Checks on the written split (D8, D9)

1. one label per record, totals as `expected_records`;
2. no group in two partitions;
3. no held-out-genus record labelled train;
4. a key in several sets has one label;
5. FishWIO and YOLO-BRUV have no training records; YOLO-BRUV all test;
6. every stratum's counts as the rounding rule gives;
7. background in its deployment's partition (compared by partition);
8. every input's sha256 recorded;
9. the standards recounted from the written files equal the draw's;
10. ungrouped exactly as `expected_ungrouped`;
11. held-out flag matches the held-out genera both ways;
12. the same config twice gives identical files;
13. labels rebuilt from the published files alone equal the working files;
14. the record list agrees with dev_v1's on key, source and group.

Each is shown to fail on a deliberately broken split before the real run.