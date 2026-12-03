# SeaVision v3 split: published files

The split at the level it was drawn, keyed on each source's own public
identifiers, so every label can be rebuilt from the public releases. No
image is included: download each source from its own release.

| File | One row per | Key |
|---|---|---|
| `ozfish_deployments.csv` | OzFish deployment (train 625, validation 468, test 470) | video id: the first field of every OzFish crop file name |
| `fishwio_videos.csv` | FishWIO video (validation 83, test 45, ungrouped 18) | video name, as in FishWIO's metadata; one shooting per video |
| `fathomnet_images.csv.gz` (Zenodo) | FathomNet image (train 369,712, validation 37,962, test 40,148, ungrouped 21,200) | FathomNet image UUID |
| `heldout_genera.csv` | held-out genus | genus name (WoRMS lineage), AphiaID |
| `fixed_species.csv` | species in the fixed set | AphiaID |

YOLO-BRUV has no file: every YOLO-BRUV record is test.

**Rebuilding a label.** Find the record's unit (above) and read its
partition (`train`, `validation`, `test` or `ungrouped`). Its held-out flag
is 1 if its genus in the WoRMS lineage is in `heldout_genera.csv`, in every
partition. Its label is `ungrouped` if the unit is ungrouped, `heldout` if
the record is flagged and the unit is in `train` (never trained on), and
otherwise the unit's partition.

**The fixed species set** (`fixed_species.csv`): the species usable at the
largest k (50) in both validation and test, which the score averages over;
`in_k100_set` marks those also usable at k = 100 (the extra scoring of the
chosen backbones). A species is usable at k in a partition if its
deployments there can be divided so that some hold at least k crops and the
rest at least 10.

How the split was drawn: `experiments/v3_split/` (spec, README) and the
`splits/` module of the code deposit.
