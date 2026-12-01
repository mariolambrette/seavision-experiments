"""The WP8 readout decision, turned into the arrays WP9 stores.

`configs/extract/wp9_readouts.yaml` names readouts as (token, layer), the
same vocabulary the WP8 sweep was scored in. Storage is per *array*:

  cls@14.npy                 the CLS token after block 14
  patch_mean@19.npy          mean of the raw patch tokens after block 19
  post_projection@pooled.npy one of the model's own pooled outputs

A "+" readout (e.g. cls+patch_mean at 31) is stored as its two halves and
rebuilt at evaluation exactly as WP8 did (L2-normalise each half, then
concatenate), so it is never stored pre-concatenated. `readout_arrays`
makes that expansion, and `select` pulls those arrays out of one batch's
`Readout`, with the per-layer arrays indexed exactly as the sweep's were.
"""
from __future__ import annotations

import yaml

LAYER_TOKENS = ("cls", "patch_mean", "patch_mean_normed")


def load_spec(path, backbone):
    with open(path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)["backbones"]
    if backbone not in spec:
        raise KeyError(f"{backbone} not in {path}; has {sorted(spec)}")
    return spec[backbone]


def array_name(token, layer):
    return f"{token}@{layer}"


def readout_arrays(readouts):
    """[(token, layer)] -> ordered, de-duplicated array names to store."""
    out = []
    for r in readouts:
        tok, layer = r["token"], r["layer"]
        parts = tok.split("+") if "+" in tok else [tok]
        for p in parts:
            n = array_name(p, layer)
            if n not in out:
                out.append(n)
    return out


def check_against(adapter, names):
    """Fail before any work if a requested array cannot exist."""
    for n in names:
        tok, layer = n.split("@")
        if layer == "pooled":
            continue                 # checked on the first batch (see select)
        if tok not in LAYER_TOKENS:
            raise ValueError(f"{n}: unknown token {tok!r}")
        if tok == "cls" and not adapter.has_cls:
            raise ValueError(f"{n}: {adapter.name} has no CLS token")
        if not 0 <= int(layer) < adapter.n_layers:
            raise ValueError(f"{n}: layer out of range 0..{adapter.n_layers-1}")


def select(readout, names):
    """-> {name: tensor [B, d]} for one batch."""
    out = {}
    for n in names:
        tok, layer = n.split("@")
        if layer == "pooled":
            if tok not in readout.pooled:
                raise KeyError(f"{n}: pooled outputs are "
                               f"{sorted(readout.pooled)}")
            out[n] = readout.pooled[tok]
        else:
            out[n] = getattr(readout, tok)[:, int(layer)]
    return out


# ------------------------------------------------------------- v3 (WP24)
# experiments/v3_extract/spec.yaml fixes, per backbone, four layers at
# fractions of depth plus the model's own pooled output, stored as `final`.
# The code does not trust the spec's numbers: it recomputes the blocks from
# the LOADED model's depth and stops on any difference.
V3_LAYER_TOKENS = ("cls", "patch_mean")      # raw block output; never normed


def blocks_for(n_layers, fractions):
    """0-based blocks at fractions p/q of a depth of n_layers blocks.

    Counted from 1, the block is (2*p*L + q) // (2*q): f*L rounded to the
    nearest whole block with halves rounded UP, in exact integers. Python's
    round() rounds halves to even and gets L = 18 and L = 27 wrong; it is
    never used here."""
    L = int(n_layers)
    if L < 1:
        raise ValueError(f"depth must be >= 1, got {n_layers}")
    out = []
    for p, q in fractions:
        p, q = int(p), int(q)
        if not 0 < p <= q:
            raise ValueError(f"fraction {p}/{q} is not in (0, 1]")
        out.append((2 * p * L + q) // (2 * q) - 1)
    if any(not 0 <= k < L for k in out) or len(set(out)) != len(out):
        raise ValueError(f"fractions {fractions} give blocks {out} for "
                         f"depth {L}: out of range or repeated")
    return out


def v3_arrays(blocks, layer_tokens):
    """Array names in storage order: per block, each token; then `final`."""
    return [array_name(t, k) for k in blocks for t in layer_tokens] + ["final"]


def check_v3_backbone(adapter, name, spec_backbone, fractions):
    """Stop unless the loaded model gives exactly the spec's readouts.
    Returns what was computed, for the manifest."""
    b = spec_backbone
    problems = []
    if adapter.n_layers != b["n_layers"]:
        problems.append(f"loaded model has {adapter.n_layers} blocks, spec "
                        f"says {b['n_layers']}")
    blocks = blocks_for(adapter.n_layers, fractions)
    if blocks != list(b["blocks"]):
        problems.append(f"rule gives blocks {blocks}, spec says {b['blocks']}")
    want_tokens = list(V3_LAYER_TOKENS) if adapter.has_cls else ["patch_mean"]
    if list(b["layer_tokens"]) != want_tokens:
        problems.append(f"layer tokens {b['layer_tokens']}, but the model "
                        f"{'has' if adapter.has_cls else 'has no'} CLS token "
                        f"(expected {want_tokens})")
    arrays = v3_arrays(blocks, b["layer_tokens"])
    if arrays != list(b["arrays"]):
        problems.append(f"arrays {b['arrays']}, rule gives {arrays}")
    if problems:
        raise ValueError(f"{name}: " + "; ".join(problems))
    return {"n_layers": adapter.n_layers, "fractions": [list(f) for f in fractions],
            "blocks": blocks, "blocks_from_1": [k + 1 for k in blocks],
            "layer_tokens": list(b["layer_tokens"]), "arrays": arrays,
            "final_source": b["final"]}


def select_v3(readout, arrays, final_source):
    """-> {array name: tensor [B, d]} for one batch, v3 names."""
    out = {}
    for n in arrays:
        if n == "final":
            if final_source not in readout.pooled:
                raise KeyError(f"final: {final_source!r} is not among the "
                               f"model's pooled outputs {sorted(readout.pooled)}")
            out[n] = readout.pooled[final_source]
            continue
        tok, layer = n.split("@")
        if tok not in V3_LAYER_TOKENS:
            raise ValueError(f"{n}: v3 stores only {V3_LAYER_TOKENS} at a layer")
        t = getattr(readout, tok)
        if t is None:
            raise ValueError(f"{n}: the model has no {tok}")
        out[n] = t[:, int(layer)]
    return out