# v3 draws (schedule WP23)

The reference/query draws for the v3 backbone optimisation (*Fish crop
species classification – Backbone optimisation method*): made once, saved,
and shared by every configuration the search scores, so every comparison is
paired. Nothing here reads an embedding or a score; the draws depend only on
the v3 split (WP22), its record list and `spec.yaml`. Decisions and their
evidence: project doc *WP23 config decisions* (3 December 2026), cited here
as decisions 1–7.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is drawn. Committed before any WP23 code. Never edited once the draws are made: a change is a new version (`v3.1`). |
| `run.yaml` | Where from and where to. The only file with machine paths; it never changes what is produced. |
| `README.md` | This file. |
| `make.py` | The run (code in `evaluate/draws.py` and `evaluate/check_draws.py`). |

## What is drawn

Three jobs, each independent (decision 4):

| Job | Partition | Species | Candidates | k |
|---|---|---|---|---|
| `main-validation` | OzFish validation | the fixed set (69, `fixed_species.csv`) | the fixed set, at every k | 1, 5, 20, 50 |
| `main-test` | OzFish test | the fixed set | the fixed set, at every k | 1, 5, 20, 50 |
| `additional-test` | OzFish test | every species usable in test | per k: the species usable at that k; or the 33 `in_k100_set` species at every k | 1, 5, 20, 50, 100 |

- **Main jobs** (decision 1): the score every configuration is chosen on
  (validation) and the same score on test (reported, chooses nothing).
  Species and candidates are the same at every k, so the area under the
  k curve compares k on one task.
- **Additional job** (decision 1): reported only. Each species is drawn once,
  nested to the largest k at which it is usable in test (its `k_max`). Two
  readouts of the same draws: the **per-k all-species scores** (at each k,
  every species with `k_max` ≥ k, assigned among themselves; not compared
  across k, as the species differ) and the **33-species curve** (the
  species usable at k = 100 in both validation and test, assigned among
  themselves at every k: the one paired view of k beyond 50). Usability is
  counted in test alone, because these scores exist only on test.

Within a job, per draw and per species (decision 2):

1. **Fill.** The species' deployments in the partition are put in hash order
   (below) and taken into the references until they hold at least `k_max`
   crops; every other deployment holding the species gives the queries. If
   that leaves fewer than `q_min` (10) query crops, the next attempt's order
   is used. As WP8's `make_draws`.
2. **References at k.** The crops of the reference deployments are put in
   hash order; the first k are the references at k, so references are nested
   (k = 1 within 5 within 20 …) and drawn in proportion to what each
   reference deployment holds. Only the first `k_max` are stored; the rest
   are never used, and never queries.
3. **Queries.** Every crop of the species in the query deployments, the same
   at every k within the draw.
4. **No species is dropped.** If `max_attempts` (10,000) orders all leave
   fewer than 10 queries, the run stops and writes nothing (WP8 dropped the
   species). The fill finds a division whenever `usable_at` passes a species
   (checked against every order on 4,000 cases), so a stop means a bug.

Divisions are per species: in one draw a deployment can give references for
one species and queries for another (decision 2; stated in the methods).

## Fields of `spec.yaml`

| Field | Value | Why |
|---|---|---|
| `spec_format`, `version`, `decided` | 1, v3, 2026-12-03 | Version of this file's layout; the output version; the date the decisions were settled. |
| `inputs.*_sha256` | sha256 of the record list's crops file, `split_crops.csv.gz`, `fixed_species.csv`, `split_manifest.json` | Pinned by content: a different file stops the run before anything is drawn (D1). Taken on the workstation, 3 December. |
| `inputs.split_spec` | `experiments/v3_split/spec.yaml` | The split's own spec: `q_min` and `largest_k` must equal its values, and its rules hash must equal the split manifest's (D1), so the draws cannot drift from the split. |
| `source`, `set` | ozfish, crops | The score is OzFish only (method); the square sets hold the same keys (WP24 verifier), so one set serves every geometry. |
| `species_from` | `species_id` | The accepted AphiaID; records labelled only to genus or family have none and take no part. |
| `deployment_from` | `group` | The OzFish video: the unit references and queries are separated by, as in the split. |
| `crop_from` | `public_id` | OzFish's own crop uid, hashed for the reference order (decision 3). |
| `partition_from` | `partition` | From `split_crops.csv.gz`. |
| `q_min` | 10 | Queries per species and draw, at least; fixed in WP22 decision 1. |
| `largest_k` | 50 | The main score's largest k; set in WP22 decision 2. |
| `n_draws` | 10 | The method's 10 draws, in every job (decision 4). |
| `max_attempts` | 10,000 | Orders tried per draw and species before the run stops (decision 2). |
| `seed` | 12345 | The project's seed (decision 4). The job labels differ from WP22's, so no order repeats the split's. |
| `order.deployments`, `order.references` | sha256 formulas | Decision 3: sorting by sha256 needs no random-number library and is repeatable in any language or version (NumPy promises no stable shuffle across versions). Lowercase hex of the UTF-8 string; exact ties by the item. Only public identifiers are hashed (AphiaID, video id, crop uid), so anyone can rebuild the draws from the published split and the public OzFish release. |
| `jobs.<job>.partition` | validation or test | Separate draws per partition (decision 1). |
| `jobs.<job>.species` | `fixed_set` or `usable_in_partition` | The fixed set from `fixed_species.csv`; or every species usable at the job's smallest k in its partition. |
| `jobs.<job>.k_max` | `largest_k` or `largest_usable` | 50 for every species; or, per species, the largest of the job's ks at which it is usable. |
| `jobs.<job>.ks` | as the table above | The main score's grid (WP22 decision 2); the additional scores add 100 (decision 1). |
| `jobs.additional-test.readouts` | text | How the harness reads the additional draws (decision 1); documentation, not used by `make.py`. |
| `species_by_k.*` | the trial's function, grid and columns | The real split's species-by-k counts (decision 7), comparable line for line with `splits/v3/trial_kgrid/species_by_k.csv`. |

## Output (`run.yaml` `out`)

Written to `<out>.part` and renamed to `<out>` only if every check passes;
otherwise nothing is kept and the reasons go to `<out>.failed.json`. Never
written into once complete (decision 5).

```
draws/v3/
  main-validation/  draws.csv.gz  species.csv
  main-test/        draws.csv.gz  species.csv
  additional-test/  draws.csv.gz  species.csv
  species_by_k.csv
  draws_manifest.json
```

- `draws.csv.gz`: one row per draw, species and crop: `draw, species_id,
  role, rank, key, public_id, deployment`. `role` is `ref` or `query`;
  `rank` is the 1-based position in the reference order (blank for
  queries), so the references at k are the `ref` rows with `rank` ≤ k.
  `key` is the shard key the embeddings are stored under.
- `species.csv`: one row per species: `species_id, species_name, genus,
  heldout_genus, k_max, in_k100_set, deployments, crops`, and the attempt
  accepted in each draw (`attempt_0` … `attempt_9`).
- `species_by_k.csv`: decision 7.
- `draws_manifest.json`: commit and clean-tree flag, spec sha256 and
  `run.yaml`, input hashes, counts per job, attempts, every check's result,
  timings, versions.

Backed up with `scripts/sync_storage.ps1 -Task push-derived -Execute`
(the `draws` step: D: → NAS, nothing ever deleted).

## Checks (decision 6), on the files as written

| Check | What |
|---|---|
| D1 | Inputs as pinned; `q_min` and `largest_k` equal the split spec's; the split manifest's rules hash, limits and file hashes agree. |
| D2 | Main jobs hold exactly the fixed set; the additional job exactly the species usable in test, each `k_max` its largest usable k (recounted by `usable_at`); the 33 have `k_max` 100. |
| D3 | Every row's key is an OzFish crops-set record at species rank, of the stated species, in the job's partition, with matching public id and deployment. |
| D4 | No deployment and no crop on both sides, per draw and species. |
| D5 | Queries are exactly every crop of the species in its query deployments, and at least 10. |
| D6 | Ranks 1 … `k_max` without gaps or repeats; references only from reference deployments; the reference deployments are the shortest run of the order reaching `k_max`. |
| D7 | A second implementation of the order, from public identifiers only, rebuilds every deployment order, reference order and accepted attempt. |
| D8 | `species.csv` and the manifest agree with a recount from `draws.csv.gz`. |
| D9 | Every key drawn is in the `keys.txt` files of every option folder of `embeddings/v3` (key lists only). |
| D10 | Drawing and writing everything a second time gives byte-identical files. |
| D11 | The 33 are within the additional species, each with references to k = 100. |
| D12 | `species_by_k.csv` agrees with `fixed_species.csv` (69 at k = 50, 33 at k = 100) and with the additional job's `k_max` counts at each of its ks. |

Each check is shown to fail, in `tests/test_draws_v3.py`, on draws broken
for it alone.