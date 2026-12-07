# v3 taxonomy tree (schedule WP16)

One consistent tree over every category of the SeaVision collation, built
from each category's WoRMS `lineage`, never from its `name`. Used by the tree
route of the v3 backbone search (WP25b: order → family → genus → species),
by the winners' genus, family and order recall (WP25 decision 5) and by
WP29's monitoring of the held-out genera. Nothing here reads an embedding or
a score. Decisions and their evidence, with full references: project doc
*WP16 config decisions* (7 December 2026), cited here as decisions 1–4.

| File | What it is |
|---|---|
| `spec.yaml` | **What** the tree is. Committed before any WP16 code. Never edited once the tree is built: a change is a new version (`v3.1`). |
| `run.yaml` | Where from and where to. The only file with machine paths; it never changes what is produced. |
| `README.md` | This file. |
| `build.py` | The run (code in `evaluate/taxonomy.py`; tests in `tests/test_tree.py`). |
| `published/` | `nodes.csv` and `categories.csv` as built, copied by `build.py` and then committed, so the tree the results used travels with the code. |

## Running

    python experiments/v3_tree/build.py                  # build, check, publish
    python experiments/v3_tree/build.py --publish-only   # copy an already built tree

`build.py` refuses uncommitted changes, an input whose sha256 differs from
the spec, an existing output (a change is a new version, `v3.1`) and a
non-empty `published/`. The tree is written to `<out>.part`, checked
(T1–T8) and renamed to `<out>` only if every check passes; otherwise the
reasons go to `<out>.failed.json` and nothing is kept. It then copies
`nodes.csv` and `categories.csv` into `published/` and compares their bytes
with the built files; commit them. Other code reads the tree only through
`evaluate.taxonomy.load()`, which checks every file against
`tree_manifest.json` and refuses a tree whose checks did not all pass.

## Why a rule is needed

The collation's lineages hold seven ranks (kingdom, phylum, class, order,
family, genus, species); WoRMS's other ranks are dropped when the collation
is built. Two things break a rank-based tree:

- **Placeholders.** WoRMS places families whose order is unresolved in
  "… incertae sedis" orders. Seven such names occur (357 categories). In
  OzFish three hold 239 of 545 species (44%) and 62% of species-level crops:
  Eupercaria i.s. (186 species: Labridae, Lutjanidae, Lethrinidae and seven
  more families), Ovalentaria i.s. (48: Pomacentridae, Pseudochromidae) and
  Carangaria i.s. (5). They hold 35 of the 69 fixed species and 4 of the 5
  held-out genera. A placeholder asserts no relationship among its families
  (Betancur-R *et al.*, 2017: 30 percomorph families of uncertain order).
- **Genuine gaps.** 20 categories (1,823 crops, none in OzFish) lack a rank
  between two present ones (e.g. Psamminidae has no order).

## Fields of `spec.yaml`

### `inputs`

The two collation files and the split's record list are pinned by the
sha256 of their bytes, the values WP22's and WP23's specs already pin. Repo
files are pinned by the sha256 of their content with line endings normalised
and trailing newlines removed (the repository's file rule), so a CRLF
checkout matches: the 69 fixed species (WP22's published file) and the three
WP6a lineage-audit files (`lineage_rank_substitutions.csv`,
`lineage_rank_unresolved.csv`, `lineage_gaps.csv`, committed `27707ed`).

### `tree`

| Field | Value | Why |
|---|---|---|
| `scope` | `all_categories` | Every category places in the tree (WP16's done-when); the other sources' reported results need the same tree; one tree is one version (decision 2a). |
| `root` | `Biota` | WoRMS's own top node, above the three kingdoms present (Animalia, Chromista, Plantae). |
| `ranks` | the seven, top first | All the lineages hold (decision 2b). BioCLIP's taxonomic labels use the same seven (Stevens *et al.*, 2024). |
| `route_ranks` | order, family, genus, species | The method's tree route; how it uses the tree is WP25b's (probabilities carried down the tree, not a strict descent: Mario's direction, decision 1). |
| `lineage_field`, `rank_field` | `lineage`, `rank` | Never `name`: 6 OzFish species have a binomial genus different from their lineage genus (*Turrum*, *Ferdauia* → *Carangoides*; *Moolgarda* → *Crenimugil*; WP6a) (decision 3a). |
| `placeholder_suffix` | `incertae sedis` | A lineage value ending so is a container, not a taxon: removed and its rank counted as missing, as the Open Tree Taxonomy treats incertae sedis containers (Rees and Cranston, 2017) (decision 1). No other placeholder wording occurs in the collation (searched 7 December). |
| `fill` | `per_child` | A missing rank above a category's finest present rank gets a node of its own for each child, named from the nearest present taxon below: Taxallnomy's rule, which rejects naming from the parent because siblings would then share a node (Sakamoto and Ortega, 2021) (decision 1). Among the 69 fixed species: 13 order-level nodes (7 orders, 6 families standing at order level) in place of 9. |
| `node_id`, `filled_name` | `{rank}:{name}`, `[{rank} of {below}]` | Rank-prefixed names, as Taxallnomy's; square brackets occur in no WoRMS name in the collation, so a filled name cannot collide with a real one. Each filled node records its reason and any placeholder removed, so WoRMS's lineage can be recovered (the flag Open Tree keeps) (decision 3b). |
| `placement` | `finest_rank_present` | A category sits at its own rank's node; one at another rank (subfamily, suborder, subspecies…) at its finest rank present: OzFish's *Scarinae* (subfamily) at Labridae, *Actinopterygii* (gigaclass) at phylum Chordata. A subfamily node would hold only itself, since no other lineage records subfamilies (decision 2c). |
| `on_conflict` | `stop` | A node reached from two parents, a filled node reached with two reasons or placeholders, or two categories of one rank at one node stops the build, listed; nothing is fixed silently (decision 3b). |
| `fault_a` | `report` | The audit's 1 substitution (*Sagmatias* → *Lagenorhynchus*) and 11 unresolved names (none in OzFish) are listed in `fault_a_report.csv`, never applied: changing a lineage is a change to the collation (decision 3a). |

### `expected`

Known answers from the composition counts, confirmed against the collation by
a here-string before this file was committed: node and category counts by
rank, the 41 filled nodes by rank and reason (28 from placeholders, 13 from
gaps), the placeholder names, the fixed set's 13 / 17 / 39 order, family and
genus nodes, OzFish's 38 order-level nodes (14 filled). Any difference stops
the build (T6, T7).

### `checks`

T1–T8 (decision 3c), run on the files as written; each is shown in the tests
to fail on a tree broken for it. T7 recounts from the written files by a
separate route and also requires the gapped categories to equal the WP6a
audit's `lineage_gaps.csv`, an independent cross-check.

### `outputs`

| File | One row per | Columns |
|---|---|---|
| `nodes.csv` | node (about 3,900) | `node_id, rank, name, parent_id, filled, fill_reason, removed_placeholder, aphia_id` (AphiaID where the node is itself a category) |
| `categories.csv` | category (2,841) | `category_id, name, rank, node_id, node_rank` |
| `fault_a_report.csv` | audit name (12) | `status, lineage_rank, name, accepted_name, accepted_aphia, n_categories, n_crops, node_id` |
| `tree_manifest.json` | — | commit, clean-tree flag, spec and input sha256, counts, check results |

`nodes.csv` and `categories.csv` are also committed in `published/`, with a
check that they equal the working files (decision 4): WoRMS revises its
classification, so lineages fetched later could give a different tree, and
the tree the results used must travel with the code to the Zenodo deposit.
In git they are their own backup. WP25b pins `tree_manifest.json` in
`experiments/v3_search/spec.yaml`.

## References

- Betancur-R, R. *et al.* (2017) 'Phylogenetic classification of bony
  fishes', *BMC Evolutionary Biology*, 17, 162.
  https://doi.org/10.1186/s12862-017-0958-3
- Rees, J. and Cranston, K. (2017) 'Automated assembly of a reference
  taxonomy for phylogenetic data synthesis', *Biodiversity Data Journal*, 5,
  e12581. https://doi.org/10.3897/BDJ.5.e12581
- Sakamoto, T. and Ortega, J.M. (2021) 'Taxallnomy: an extension of NCBI
  Taxonomy that produces a hierarchically complete taxonomic tree', *BMC
  Bioinformatics*, 22, 388. https://doi.org/10.1186/s12859-021-04304-3
- Stevens, S. *et al.* (2024) 'BioCLIP: a vision foundation model for the
  tree of life', *CVPR 2024*. https://doi.org/10.1109/cvpr52733.2024.01836