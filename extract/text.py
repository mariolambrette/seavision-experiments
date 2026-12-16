"""Text vectors for the zero-shot rule and the blend (schedule WP25, decision
2; project doc "WP25 config decisions", "The text part").

For each image-text backbone: every OzFish species' three strings (the names
table, read through evaluate.names.load) put into that model's templates,
embedded by its text encoder in full precision, and averaged to one unit
vector per species and string. WHAT is in experiments/v3_text/spec.yaml
(`templates`, `backbones`, `truncation`, `extraction`); a spec this code does
not implement is refused.

Three things the libraries would let pass silently, and this code does not:

  - a string longer than the model's context is cut short by both libraries;
    here it stops the run;
  - SigLIP 2 reads its answer off the LAST position of the token row, and was
    trained on rows padded on the right with no mask, lowercased, without a
    start token (google-research/big_vision, SigLIP2_demo.ipynb). Its
    tokenizer pads so only if its own files say so, so the row is built here;
  - with the tokenizer's files missing from the cache, transformers makes an
    empty tokenizer that turns every string into the same unknown token.

`extract_backbone` makes one backbone's vectors; `verify` checks all of them
as written (V1-V6) and writes the manifest that the search pins.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

from evaluate import names as N
from extract.backbones import REGISTRY
from extract.checkpoints import check_pin, check_registry


class TextError(Exception):
    """An input, a spec or a vector is not what it must be."""


FORMS = ["scientific", "common", "taxonomic_common"]
CHECKS = ["V1", "V2", "V3", "V4", "V5", "V6"]
IMPLEMENTED = {
    "text_forms": FORMS, "precision": "float32", "names_per_batch": 10,
    "equal_strings": "embedded_once", "vector": "projected_text_output",
    "logit_scale": "exp_of_learned_value",
    "siglip2_tokens": {"start": "none", "end_id": 1, "pad_id": 0,
                       "pad_side": "right", "mask": "none"},
    "store": {"output": "embeddings/v3_text/{backbone}/",
              "files": ["vectors.npy", "done.json"], "dtype": "float32",
              "axes": ["species", "text_form", "width"],
              "species_order": "names_table",
              "manifest": "text_manifest.json"}}
SECTION = ["names_table_sha256_normalised", *list(IMPLEMENTED)[:7], "widths",
           "store", "library_tolerance", "checks"]
VECTORS, DONE = IMPLEMENTED["store"]["files"]
MANIFEST = IMPLEMENTED["store"]["manifest"]
MODEL_KEYS = {"open_clip": {"templates", "context"},
              "siglip2": {"templates", "context", "lowercase", "padding"}}


def validate_spec(spec, extract_spec):
    """The spec describes exactly what this code does. Raises TextError."""
    try:
        N.validate_spec(spec)
    except N.NamesError as e:
        raise TextError(str(e)) from e
    ex = spec["extraction"]
    if not isinstance(ex, dict) or list(ex) != SECTION:
        raise TextError(f"extraction must hold {SECTION}")
    bad = [k for k, v in IMPLEMENTED.items() if ex[k] != v]
    if bad:
        raise TextError(f"extraction not implemented as written: {bad}")
    if list(ex["checks"]) != CHECKS or not 0 < ex["library_tolerance"] < 1e-3:
        raise TextError("extraction checks or tolerance not as implemented")
    if spec["templates"].get("combine") != ["l2", "mean", "l2"] or spec[
            "truncation"] != "refuse":
        raise TextError("templates.combine or truncation not implemented")
    if set(ex["widths"]) != set(spec["backbones"]):
        raise TextError("extraction.widths and backbones differ")
    for b, t in spec["backbones"].items():
        e = extract_spec["backbones"].get(b)
        if e is None or e["adapter"] not in MODEL_KEYS:
            raise TextError(f"{b}: no text encoder in the extraction's spec")
        if set(t) != MODEL_KEYS[e["adapter"]] or t.get(
                "lowercase", True) is not True or t.get(
                "padding", "max_length") != "max_length":
            raise TextError(f"{b}: {t} not implemented")
        templates(spec, t["templates"])


def templates(spec, name):
    """A template list of the spec, each with {} for the name, checked."""
    t = spec["templates"].get(name)
    if not isinstance(t, dict):
        raise TextError(f"no templates {name!r}")
    if "list" in t:
        out = list(t["list"])
    elif "first" in t:
        out = [t["first"], *templates(spec, t["then"])]
    elif name == "openai_80":
        from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES
        out = [f("{}") for f in OPENAI_IMAGENET_TEMPLATES]
    else:
        raise TextError(f"templates {name!r}: nothing to build them from")
    sha = hashlib.sha256("\n".join(out).encode()).hexdigest().upper()
    if len(out) != t["n"] or sha != t.get("sha256", sha) or any(
            x.count("{}") != 1 for x in out):
        raise TextError(f"templates {name!r} are not the spec's: {len(out)}, "
                        f"sha256 {sha}")
    return out


# ------------------------------------------------------------------ models
class OpenClipText:
    """An open_clip model's text side, loaded by the adapter that embedded
    the images, so it is the same checkpoint."""

    def __init__(self, adapter, context):
        import open_clip
        self.model = adapter.model.float()
        hub = adapter.checkpoint.startswith("hf-hub:")
        self.tok = open_clip.get_tokenizer(adapter.checkpoint if hub
                                           else adapter.arch)
        # get_tokenizer falls back to another tokenizer with only a warning.
        got = (getattr(self.tok, "context_length", None),
               self.model.context_length)
        if type(self.tok) is not open_clip.SimpleTokenizer or got != (
                context, context):
            raise TextError(f"{adapter.name}: {type(self.tok).__name__}, "
                            f"tokenizer's and model's context {got}, spec "
                            f"{context}")
        self.context = context
        self.scale = float(self.model.logit_scale.detach().exp())

    def tokens(self, texts):
        """-> (token rows, each text's own length, start and end included)."""
        return self.tok(texts), [2 + len(self.tok.encode(t)) for t in texts]

    def encode(self, ids):
        return self.model.encode_text(ids)

    def library(self, names, temps, dev):
        """open_clip's own zero-shot classifier: [names, width]."""
        import open_clip
        return open_clip.build_zero_shot_classifier(
            self.model, self.tok, names, temps, device=dev).T


class Siglip2Text:
    def __init__(self, name, checkpoint, context, rule, dev):
        from transformers import AutoModel, AutoTokenizer
        self.model = AutoModel.from_pretrained(
            checkpoint, dtype=torch.float32).eval().to(dev)
        self.tok = AutoTokenizer.from_pretrained(checkpoint)
        got = (self.model.config.text_config.max_position_embeddings,
               self.tok.eos_token_id, self.tok.pad_token_id)
        if got != (context, rule["end_id"], rule["pad_id"]):
            raise TextError(f"{name}: context, end and pad ids {got}, spec "
                            f"{(context, rule['end_id'], rule['pad_id'])}")
        # Without its files in the cache, transformers makes an EMPTY
        # tokenizer, with no warning: every string becomes "unknown".
        want = self.model.config.text_config.vocab_size
        if len(self.tok) != want:
            raise TextError(f"{name}: the tokenizer knows {len(self.tok)} "
                            f"tokens, the model {want}: its files are not in "
                            "the local cache")
        self.context, self.end, self.pad = got
        self.scale = float(self.model.logit_scale.detach().exp())

    def tokens(self, texts):
        rows = [r + [self.end] for r in self.tok(
            [t.lower() for t in texts], add_special_tokens=False,
            padding=False, truncation=False)["input_ids"]]
        ids = torch.full((len(rows), self.context), self.pad)
        for i, r in enumerate(rows):                # too long: refused after
            ids[i, :len(r)] = torch.tensor(r[:self.context])
        return ids, [len(r) for r in rows]

    def encode(self, ids):
        return self.model.text_model(input_ids=ids).pooler_output

    def library(self, names, temps, dev):
        """transformers' tokenizer, told the side, and its own features."""
        out = []
        for n in names:
            ids = self.tok([t.replace("{}", n).lower() for t in temps],
                           padding="max_length", max_length=self.context,
                           padding_side="right", truncation=True,
                           return_tensors="pt")["input_ids"].to(dev)
            v = self.model.get_text_features(input_ids=ids)
            v = torch.nn.functional.normalize(
                getattr(v, "pooler_output", v), dim=-1).mean(0)
            out.append(v / v.norm())
        return torch.stack(out)


def load_model(name, spec, extract_spec, dev):
    b, context = extract_spec["backbones"][name], spec["backbones"][name][
        "context"]
    adapter = REGISTRY[name]()
    check_registry(name, b, adapter)
    if b["adapter"] == "open_clip":
        m = OpenClipText(adapter.load(dev, b["size"]), context)
    else:
        m = Siglip2Text(name, b["checkpoint"], context,
                        spec["extraction"]["siglip2_tokens"], dev)
    kinds = {p.dtype for p in m.model.parameters()}
    if kinds != {torch.float32}:
        raise TextError(f"{name}: weights in {kinds}, not float32")
    return m


# --------------------------------------------------------------- embedding
@torch.inference_mode()
def embed(model, names, temps, per_batch, dev):
    """-> (unit vectors [names, width] float32, each name's longest string in
    tokens). Equal names are embedded once. Each template's vector is made
    unit length, then averaged, then made unit length again."""
    unique = list(dict.fromkeys(names))
    vectors, longest = [], []
    for i in range(0, len(unique), per_batch):
        batch = unique[i:i + per_batch]
        texts = [t.replace("{}", n) for n in batch for t in temps]
        ids, lengths = model.tokens(texts)
        if max(lengths) > model.context:
            worst = texts[int(np.argmax(lengths))]
            raise TextError(f"{max(lengths)} tokens, the model takes "
                            f"{model.context}: {worst!r}")
        v = model.encode(ids.to(dev)).double()
        v = v / v.norm(dim=-1, keepdim=True)
        v = v.reshape(len(batch), len(temps), -1).mean(1)
        vectors.append((v / v.norm(dim=-1, keepdim=True)).float().cpu())
        longest += [max(lengths[j:j + len(temps)])
                    for j in range(0, len(lengths), len(temps))]
    at = {n: i for i, n in enumerate(unique)}
    order = [at[n] for n in names]
    return torch.cat(vectors)[order].numpy(), [longest[i] for i in order]


def table(root, spec):
    """The names table, equal to the spec's pin."""
    rows = N.load(root)
    got = N.sha256_normalised(os.path.join(N.published_dir(root), N.TABLE))
    if got != spec["extraction"]["names_table_sha256_normalised"]:
        raise TextError(f"names table sha256 {got} is not the spec's")
    return rows


def strings(rows):
    """Every string, species by species, the forms in the spec's order."""
    return [r[f] for r in rows for f in FORMS]


def _make(name, spec, extract_spec, rows, dev):
    """-> (model, vectors [species, forms, width], facts about them)."""
    temps = templates(spec, spec["backbones"][name]["templates"])
    m = load_model(name, spec, extract_spec, dev)
    v, longest = embed(m, strings(rows), temps,
                       spec["extraction"]["names_per_batch"], dev)
    longest = np.reshape(longest, (len(rows), len(FORMS)))
    return m, v.reshape(len(rows), len(FORMS), -1), {
        "logit_scale": m.scale, "context": m.context,
        "longest_tokens": {f: int(longest[:, i].max())
                           for i, f in enumerate(FORMS)}}


def pins(name, spec, extract_spec, root, run):
    """What a backbone's vectors are made from, as checked now."""
    t = templates(spec, spec["backbones"][name]["templates"])
    return {"spec_sha256_normalised": N.sha256_normalised(
                os.path.join(root, run["spec"])),
            "names_table_sha256_normalised": spec["extraction"][
                "names_table_sha256_normalised"],
            "templates": {"name": spec["backbones"][name]["templates"],
                          "n": len(t), "sha256": hashlib.sha256(
                              "\n".join(t).encode()).hexdigest().upper()},
            "checkpoint": check_pin(name, extract_spec["backbones"][name],
                                    root, "models")}


def extract_backbone(name, run, spec, extract_spec, provenance, root, dev,
                     log=print):
    """One backbone's vectors -> its folder, renamed into place complete."""
    validate_spec(spec, extract_spec)
    if name not in spec["backbones"]:
        raise TextError(f"{name}: not one of {list(spec['backbones'])}")
    out = os.path.join(run["embeddings"], "v3_text", name)
    if os.path.exists(out):
        raise TextError(f"{out} exists: vectors are never written over (a "
                        "change is a new version, v3.1)")
    t0 = time.time()
    rows = table(root, spec)
    made_from = pins(name, spec, extract_spec, root, run)
    log(f"{name}: {len(rows)} species x {len(FORMS)} strings x "
        f"{made_from['templates']['n']} templates")
    m, v, facts = _make(name, spec, extract_spec, rows, dev)
    if not np.isfinite(v).all() or v.shape[2] != spec["extraction"][
            "widths"][name]:
        raise TextError(f"{name}: vectors {v.shape} not finite or not the "
                        "spec's width")
    part = out + ".part"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    np.save(os.path.join(part, VECTORS), v)
    done = {"backbone": name, "pins": made_from,
            "species_id": [r["species_id"] for r in rows],
            "text_forms": FORMS, "shape": list(v.shape), **facts,
            "vectors_sha256": N.sha256_file(os.path.join(part, VECTORS)),
            **provenance, "elapsed_s": round(time.time() - t0, 1),
            "written": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(part, DONE), "w", encoding="utf-8") as fh:
        json.dump(done, fh, indent=1)
    os.replace(part, out)
    log(f"  longest string {facts['longest_tokens']} of {facts['context']} "
        f"tokens; logit scale {facts['logit_scale']:.3f}; "
        f"{done['elapsed_s']} s")
    return out


# ------------------------------------------------------------------ checks
def image_width(run, extract_spec, name):
    """The width of the backbone's stored `final` image vectors."""
    base = os.path.join(run["embeddings"], "v3", name,
                        extract_spec["backbones"][name]["size_label"])
    for folder, _, files in sorted(os.walk(base)):
        if "final.npy" in files:
            return np.load(os.path.join(folder, "final.npy"),
                           mmap_mode="r").shape[-1]
    return None


def run_checks(run, spec, extract_spec, root, dev, log=print):
    """V1-V6 on the files as written; every vector made again here."""
    validate_spec(spec, extract_spec)
    rows, ex = table(root, spec), spec["extraction"]
    said = strings(rows)
    bad, facts, kept = {c: [] for c in CHECKS}, {}, {}
    for name in spec["backbones"]:
        folder = os.path.join(run["embeddings"], "v3_text", name)
        try:
            with open(os.path.join(folder, DONE), encoding="utf-8") as fh:
                d = json.load(fh)
            v = np.load(os.path.join(folder, VECTORS))
        except (OSError, ValueError) as e:
            bad["V1"].append(f"{name}: {e}")
            continue
        log(f"{name}: made again and compared")
        now = pins(name, spec, extract_spec, root, run)
        if d["pins"] != now or d["backbone"] != name:
            bad["V1"].append(f"{name}: made from {d['pins']}, pinned {now}")
        if d["vectors_sha256"] != N.sha256_file(
                os.path.join(folder, VECTORS)):
            bad["V1"].append(f"{name}: {VECTORS} differs from its record")
        kept[name] = {k: d.get(k) for k in ("commit", "versions")}

        shape = (len(rows), len(FORMS), ex["widths"][name])
        if v.shape != shape or v.dtype != np.float32:
            bad["V2"].append(f"{name}: {v.shape} {v.dtype}, spec {shape}")
            continue
        if not np.isfinite(v).all() or np.abs(np.linalg.norm(
                v.astype(np.float64), axis=2) - 1).max() > 1e-6:
            bad["V2"].append(f"{name}: not finite or not unit length")
        if d["species_id"] != [r["species_id"] for r in rows] or d[
                "text_forms"] != FORMS:
            bad["V2"].append(f"{name}: species or forms in another order")
        if image_width(run, extract_spec, name) != shape[2]:
            bad["V2"].append(f"{name}: the image vectors are "
                             f"{image_width(run, extract_spec, name)} wide")
        try:
            m, again, f = _make(name, spec, extract_spec, rows, dev)
        except TextError as e:                        # a string too long
            bad["V3"].append(f"{name}: {e}")
            continue
        if d["longest_tokens"] != f["longest_tokens"] or d[
                "context"] != f["context"]:
            bad["V3"].append(f"{name}: longest {d['longest_tokens']}, now "
                             f"{f['longest_tokens']}")
        if not np.array_equal(v, again) or d["logit_scale"] != f[
                "logit_scale"]:
            bad["V4"].append(f"{name}: {int((v != again).any(2).sum())} "
                             "vectors or the logit scale differ when made "
                             "again")
        unique = list(dict.fromkeys(said))
        first = [said.index(u) for u in unique]
        flat = v.reshape(len(said), -1)
        with torch.inference_mode():
            lib = m.library(unique, templates(spec, spec["backbones"][name][
                "templates"]), dev).float().cpu().numpy()
        gap = float(np.abs(lib - flat[first]).max())
        if not gap <= ex["library_tolerance"]:
            bad["V5"].append(f"{name}: largest difference from its library "
                             f"{gap:.2e}")
        same = {}
        for s, x in zip(said, flat):
            same.setdefault(x.tobytes(), set()).add(s)
        if len(same) != len(unique) or any(len(s) > 1 for s in same.values()):
            bad["V6"].append(f"{name}: {len(same)} different vectors for "
                             f"{len(unique)} different strings")
        facts[name] = {"vectors_sha256": d["vectors_sha256"],
                       "done_sha256": N.sha256_file(
                           os.path.join(folder, DONE)),
                       "width": shape[2], "logit_scale": d["logit_scale"],
                       "longest_tokens": d["longest_tokens"],
                       "context": d["context"], "library_gap": gap,
                       "pins": d["pins"]}
        del m
    if len({json.dumps(k, sort_keys=True) for k in kept.values()}) > 1:
        bad["V1"].append("backbones made at different commits or versions")
    return bad, facts, kept


def verify(run, spec, extract_spec, provenance, root, dev, log=print):
    """Checks every backbone and writes the manifest the search pins; a
    failure is written to its own file and raises."""
    out = os.path.join(run["embeddings"], "v3_text")
    path = os.path.join(out, MANIFEST)
    if os.path.exists(path):
        raise TextError(f"{path} exists: already verified")
    t0 = time.time()
    bad, facts, kept = run_checks(run, spec, extract_spec, root, dev, log)
    for c in CHECKS:
        log(f"  {'ok  ' if not bad[c] else 'FAIL'}  {c}  "
            f"{spec['extraction']['checks'][c]}")
        for p in bad[c]:
            log(f"        {p[:400]}")
    man = {"version": spec["version"],
           "checks": {c: not bad[c] for c in CHECKS}, "problems": bad,
           "species": len(table(root, spec)), "text_forms": FORMS,
           "backbones": facts, "made_at": kept, **provenance,
           "elapsed_s": round(time.time() - t0, 1),
           "written": datetime.datetime.now().isoformat(timespec="seconds")}
    ok = all(man["checks"].values())
    path = path if ok else path.replace(".json", ".failed.json")
    with open(path + ".part", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(man, fh, indent=1)
    os.replace(path + ".part", path)
    if not ok:
        raise TextError("checks failed: " + ", ".join(
            c for c in CHECKS if bad[c]) + f" ({path})")
    return path
