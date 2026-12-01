# v3 extraction (schedule WP24)

Frozen embeddings of every OzFish crop from eight pretrained backbones, for
the v3 backbone optimisation (*Fish crop species classification – Backbone
optimisation method*). Extraction runs once, before the search; the search
only reads the stored arrays.

| File | What it is |
|---|---|
| `spec.yaml` | **What** is extracted and exactly how each input is built. Committed before any WP24 code; its sha256 is in every manifest. Never edited once extraction starts: a change is a new version (`v3.1`) in its own folder. |
| `run.yaml` | Where from, where to, how fast (paths, batch sizes, workers, device). The only file with machine paths; it never changes what is produced. |
| `README.md` | This file: every spec field and the reason for every value. |

## What is extracted

8 backbones × each backbone's geometries (4; SigLIP 2 also `native`) ×
2 enhancements (`none`, `clahe`) × 2 views (`orig`, `mirror`), for all 80,809
OzFish records in the `crops`, `square-m00` and `square-m10` shard sets. Each
forward pass stores every readout: 9 per backbone (CLS and patch mean at four
layers, plus the model's final output), 5 for SigLIP 2 (no CLS); 68 in all.
Stored as float16, unnormalised: about 190 GB.

## Decisions and reasons

Agreed 30 November – 1 December 2026, before any v3 embedding existed.

**Records: all of OzFish**, not only the validation and test splits.
Held-out-genus records in training deployments carry their own split label,
so a validation-and-test extraction would miss material the held-out-genera
analysis needs; the extraction stands if the split is ever redrawn; and a
frozen baseline trained on the training split stays possible.

**Checkpoints and input sizes: each backbone as its authors recommend** —
their recommended checkpoint, at that checkpoint's published input size.
Where the authors' own sources disagree, their repository is followed over
the Hugging Face processor config. Two cases needed that rule:

- *DINOv3 at 256 px.* Meta's repository gives a reference transform with
  `resize_size = 256` for the LVD-1689M weights (Meta AI, 2025); the Hugging
  Face processor says 224. 256 px at patch 16 also gives 256 patch tokens,
  the same as every patch-14 model at 224 px.
- *Bio-DINO: the 252 px checkpoint at 252 px*, which the model card names the
  recommended default (birder-project, n.d.). It sees 324 patch tokens against
  ≤ 256 for the other backbones. Preliminary work (WP8) used the 224 px
  checkpoint, which keeps the registry name `bio_dino`; this one is
  `bio_dino_252`.

Only the size is taken from each model's published preprocessing. Every
model gets the same geometry, the same antialiased bicubic resize and no
centre crop, which would cut letterbox padding off.

**CLAHE** (Zuiderveld, 1994): OpenCV `createCLAHE` on the L\* channel of
8-bit Lab, clip limit 2.0, 8 × 8 tiles, applied **after the resize to the
model's input size**.

- *L\* only*: lightness contrast changes, colour does not, so species colour
  patterns are kept. CLAHE per RGB channel, or mixed RGB and HSV (Hitam et
  al., 2013), also removes colour cast, which would confound contrast with
  colour correction.
- *Clip 2.0, 8 × 8*: the conventional values (OpenCV, n.d.). No published
  evidence identifies better ones for frozen-embedding classification, poor
  choices degrade images (Campos et al., 2019), and tuning them on our data
  would mean choosing before the search on data the search uses. CLAHE is
  an on/off option in the search. OpenCV's own default clip limit is 40, so
  every parameter is set explicitly.
- *After the resize*: OpenCV converts the clip limit to a whole number of
  counts per histogram bin from each tile's pixel count. On OzFish crops at
  their own size (median 121 px, so tiles of about 15 px) the effective
  limit swings with crop size, and CLAHE's strength varied more than twofold
  across crop sizes in a pixel-level check. After the resize every crop gets
  the same tiles and the same effective limit. Crop size is confounded with
  species, so CLAHE's strength must not depend on it.
- *Letterbox padding*: restored to its pre-CLAHE value (the fill colour)
  afterwards, so padding still normalises to zero. A pixel is padding only if
  its value is exactly 0 in a 0/1 crop mask resized the same way; pixels that
  mix crop and padding keep their CLAHE values.
- The 8-bit Lab round trip alone moves pixels by about 0.4 levels on
  average; accepted.

**Mirror view: an exact left–right flip of the final model input** (for
SigLIP 2, before patching). OpenCV's CLAHE is not mirror-symmetric and
letterbox centring is lopsided by a pixel when the padding is odd, so
flipping the crop at the start would make the two views differ by more than
the flip.

**Readouts.** Four layers at 2/3, 3/4, 5/6 and 11/12 of depth L, so that with
the final output they form five evenly spaced points across the final third.
Block (counted from 1) = `(2·p·L + q) // (2·q)` for fraction p/q: exact
integers, halves rounded up. Python's `round()` rounds halves to even and
would get two layers wrong; it is never used. At each layer, the raw block
output (before the final norm): the CLS token and the mean of the patch
tokens (class and register tokens excluded). The final output is each
model's own pooled embedding, stored as `final`.

## Field reference: `spec.yaml`

| Field | Meaning |
|---|---|
| `spec_format`, `version`, `decided` | Format of this file; output version (the folder under `embeddings/`); date agreed. |
| `records.source`, `records.sets` | Which records: every record of this source in these shard sets. |
| `records.expected_records`, `expected_tars`, `tar_pattern` | What the verifier must find. |
| `records.shard_build_manifest_sha256` | Hash of each shard set's build manifest; a mismatch means the shards changed. |
| `geometry_sets` | Which shard set each geometry reads. |
| `preprocessing.order` | Order every input is built in. |
| `preprocessing.geometry`, `resize` | Geometry rules and the resampler. |
| `preprocessing.enhancements`, `clahe` | The two enhancement options and the CLAHE settings, including the letterbox padding rule. |
| `preprocessing.views`, `mirror` | The two views and where the flip happens. |
| `readouts.fractions`, `rule` | Layer fractions and the integer rule (0-based result). |
| `readouts.layer_arrays`, `layer_tokens`, `final` | Which arrays are taken at each layer, and what `final` is. |
| `readouts.count` | Total readouts over all backbones (68). |
| `storage.*` | dtype, layout, files, manifest, and the rule for later extractions. |
| `backbones.<name>.adapter`, `arch`, `checkpoint` | Registry entry and how the model is loaded. |
| `backbones.<name>.hub_repo`, `revision` | Public repository and the pinned Hugging Face commit. |
| `backbones.<name>.weights_file`, `weights_sha256` | For weights not served by revision (birder): file name and sha256. |
| `backbones.<name>.size`, `size_label` | Input size (pixels; SigLIP 2: patch budget) and its folder name. |
| `backbones.<name>.n_layers`, `blocks` | Depth and the four 0-based blocks the rule gives. The code recomputes them from the loaded model and stops on any difference. |
| `backbones.<name>.layer_tokens`, `final`, `arrays` | Tokens per layer, the source of `final`, and the exact list of arrays stored. |
| `backbones.<name>.geometries` | Geometries extracted. |

## Output

```
embeddings/v3/<backbone>/<size_label>/<geometry>/<enhancement>-<view>/<set>/<tar stem>/
    keys.txt                                     record keys, in row order
    cls@15.npy  patch_mean@15.npy  …  final.npy  [rows, d] float16, unnormalised
    done.json                                    written last: rows, sha256 per file,
                                                 self-check, timings
```

One `run_manifest.json` per `<enhancement>-<view>` folder records: this spec's
path and sha256; the commit and whether the tree was clean; the backbone as
loaded (checkpoint, resolved revision or weights hash, size, colour
statistics, whether position embeddings were interpolated); the blocks
computed and the source of `final`; the CLAHE settings and OpenCV version; the
preprocessing order; the view; library versions; the GPU; and the shard
build-manifest hashes.

A folder is complete only when `done.json` exists and the `.part` folder has
been renamed. Later extractions never write into a completed folder: other
sources (winning configurations only) add tar folders under their own spec
file, and extra layers go into a separate version.

## Verification

Nothing is used until the verifier passes and writes
`embeddings/v3/verify_report.json`. It checks completeness against
`records`; keys against the shard tars; that `keys.txt` is identical across a
geometry's four `<enhancement>-<view>` folders (mirror-averaging pairs rows)
and which keys exist in every geometry; arrays, dtype, widths and file
hashes; that the self-check passed on every tar; and provenance (clean tree,
pinned checkpoints). On a sample it also rebuilds inputs and checks: the
mirror input equals the flipped original bit for bit; letterbox padding is
identical with and without CLAHE. Every check has a negative control that
must fail.

## Reproducing elsewhere

Copy `run.yaml` and change its paths. Checkpoints are named by public
identifier and pinned by revision or hash; during a run the Hugging Face hub
is offline and the code stops if the cached revision differs from the pin.
The datasets are not redistributed: the collation is rebuilt from each
source's public release with the repository's build scripts.

## References

birder-project (n.d.) *vit_reg4_so150m_p14_ls_dino-v2-bio* [model card].
Hugging Face. Available at:
https://huggingface.co/birder-project/vit_reg4_so150m_p14_ls_dino-v2-bio
(Accessed: 30 November 2026).

Campos, G.F.C., Mastelini, S.M., Aguiar, G.J., Mantovani, R.G., de Melo, L.F.
and Barbon, S. (2019) 'Machine learning hyperparameter selection for Contrast
Limited Adaptive Histogram Equalization', *EURASIP Journal on Image and Video
Processing*, 2019.

Hitam, M.S., Awalludin, E.A., Wan Yussof, W.N.J.H. and Bachok, Z. (2013)
'Mixture contrast limited adaptive histogram equalization for underwater image
enhancement', *2013 International Conference on Computer Applications
Technology (ICCAT)*. Sousse, Tunisia. IEEE.

Meta AI (2025) *DINOv3* [source code]. GitHub. Available at:
https://github.com/facebookresearch/dinov3 (Accessed: 30 November 2026).

OpenCV (n.d.) *Histograms – 2: Histogram Equalization* [documentation].
Available at: https://docs.opencv.org/5.x/d5/daf/tutorial_py_histogram_equalization.html
(Accessed: 30 November 2026).

Zuiderveld, K. (1994) 'Contrast limited adaptive histogram equalization', in
Heckbert, P.S. (ed.) *Graphics Gems IV*. San Diego: Academic Press,
pp. 474–485.