# v3 text embeddings (schedule WP25, decision 2)

The text side of the search: each OzFish species' name, as the image–text
backbones know it, written in three forms, placed in each backbone's prompt
templates and turned into a vector in the same space as its `final` image
embedding. Zero-shot and the post-search blend compare crops with these
vectors. Nothing here reads an image, an image embedding or a score.
Decisions and their evidence, with full references: project doc *WP25 config
decisions*, decision 2 (4 December 2026) and "The text part", points 1–5
(15 December 2026), cited here as 2a–2f and points 1–5.

| File | What it is |
|---|---|
| `spec.yaml` | **What** the text is. Committed before the code that reads it. `names` and `strings` are frozen once the names table is made, the rest once the embeddings are extracted: a change is a new version (`v3.1`). `extraction` is `PENDING`: settled before any extraction code. |
| `run.yaml` | Where from. The only file with machine paths; it never changes what is produced. |
| `worms_names.json` | WoRMS's records and other names for the 16 species whose WoRMS name alone leads to no GBIF species with an English name, as WoRMS gave them (fetched once, 15 December 2026, then pinned). |
| `make_names.py` | Makes the names table (code in `evaluate/names.py`; tests in `tests/test_names.py`). |
| `published/` | `names.csv`, one row per species, and `names_manifest.json`, as made by `make_names.py` and then committed. |

## The names table

    python experiments/v3_text/make_names.py

Refuses uncommitted changes, an input whose sha256 differs from the spec and
an existing table. The table is written to `published.part`, checked (N1–N6;
N3 reads the archive a second time by a separate route) and renamed only if
every check passes; otherwise nothing is kept. Other code reads it only
through `evaluate.names.load()`.

**Why GBIF's names** (2d, point 1). Labels, splits and the tree stay WoRMS.
The text given to the models uses the GBIF Backbone because BioCLIP's
training text does (Gu *et al.*, 2025), in its last edition, a fixed archive
pinned by its hash. By rules alone, no row edited by hand: a deployed
SeaVision must be able to do the same for a new species, from a small names
file cut from the archive.

### `names`

| Field | Value | Why |
|---|---|---|
| `species` | `ozfish` | The 545 OzFish species. No genus, family or order: zero-shot runs on the direct route only, because image–text models are far weaker on a group's name than on its species' names, and walking a taxonomy by its names does worse than choosing among all species (Xu *et al.*, 2024; Tao *et al.*, 2026) (point 4). |
| `match` | `worms_name`, `all_names_in_worms`, `worms_lineage` | GBIF's accepted species of the WoRMS name, or the one it is a synonym of; if that gives no species with an English name, the same look-up for all the species' names in WoRMS, accepted and other; if GBIF has none of them, WoRMS's name and lineage. Exact spellings through recorded synonyms, no fuzzy matching (Grenié *et al.*, 2022) (point 3). |
| `if_several` | `most_names`, `most_english_names`, `lowest_taxon_id` | An old name can also have been given to another fish, a known cause of wrong links between databases (Seah, 2023), so the names vote: the GBIF species most of them lead to. Tried on 22,396 GBIF fish, each looked up by its other names: 0.17% were given another fish's English name, against 1.76% when the species with most English names was taken. Equal votes: the one with most English names, then the lowest GBIF number. |
| `english` | most listed, lower case, ties to the first in the file, over every row of the same name | How TreeOfLife-200M's common names were chosen (TaxonoPy `v0.1.0-beta`); GBIF sometimes files a species' English names under a duplicate row of the same name (*Naso brevirostris*) (points 2 and 3). |

`matched_by` in the table says which step found the species: `gbif_name`,
`gbif_synonym`, `worms_other_name` (by another of its names, one that leads
there being in `via_name`), `gbif_no_english` (by its WoRMS name, GBIF having
no English name for it) or `worms_only` (GBIF has none of its names: WoRMS's
name and lineage, a placeholder order counting as blank).

### `strings`

| Form | Example |
|---|---|
| `scientific` | Lutjanus sebae |
| `common` | emperor red snapper (no English name: the scientific name) |
| `taxonomic_common` | Animalia Chordata Perciformes Lutjanidae Lutjanus sebae with common name emperor red snapper (no English name: the ranks and epithet alone) |

BioCLIP's own wording (Stevens *et al.*, 2024; its evaluation code). A rank
GBIF leaves blank is left out, nothing put in its place, as BioCLIP's
training captions, evaluation code and published vectors do; GBIF gives no
class to bony fish, so this is 520 of the 545 (point 5).

### `templates` and `backbones`

Each model's authors' templates (2c): for CLIP LAION-2B, open_clip's 80
OpenAI ImageNet templates; for BioCLIP 2 and 2.5 Huge, the 81 of BioCLIP's
released evaluation code ("a photo of {}.", the caption it was trained on,
then the same 80); for SigLIP 2, the one in Hugging Face's documentation,
lowercased and padded to 64 tokens. Each template's vector is L2-normalised,
the mean taken and normalised again. A string longer than a model's context
stops the run; none is cut short.

## References

- Grenié, M. *et al.* (2022) 'Harmonizing taxon names in biodiversity data: a
  review of tools, databases and best practices', *Methods in Ecology and
  Evolution*, 14(1), pp. 12–25. https://doi.org/10.1111/2041-210X.13802
- GBIF Secretariat (2023) *GBIF Backbone Taxonomy*, edition of 28 August
  2023. https://doi.org/10.15468/39omei (CC BY 4.0)
- Gu, J. *et al.* (2025) 'BioCLIP 2: emergent properties from scaling
  hierarchical contrastive learning', *NeurIPS*, 38, pp. 113880–113913.
  https://doi.org/10.52202/085713-3436
- Seah, B.K.B. (2023) 'Paying it forward: crowdsourcing the harmonisation and
  linking of taxon names and biodiversity identifiers', *Biodiversity Data
  Journal*, 11, e114076. https://doi.org/10.3897/BDJ.11.e114076
- Stevens, S. *et al.* (2024) 'BioCLIP: a vision foundation model for the
  tree of life', *CVPR*, pp. 19412–19424.
  https://doi.org/10.1109/CVPR52733.2024.01836
- Tao, Z. *et al.* (2026) 'Beyond flat labels: level-restricted contrastive
  learning for hierarchical fine-grained vision classification', *CVPR 2026
  FGVC Workshop*. https://doi.org/10.48550/arXiv.2606.21838
- WoRMS Editorial Board (2026) *World Register of Marine Species*.
  https://www.marinespecies.org (accessed 15 December 2026).
  https://doi.org/10.14284/170
- Xu, Z. *et al.* (2024) 'Benchmarking zero-shot recognition with
  vision-language models: challenges on granularity and specificity', *CVPR
  Workshops*, pp. 1827–1836. https://doi.org/10.1109/CVPRW63382.2024.00189