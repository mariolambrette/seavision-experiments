#!/usr/bin/env python3
"""Checks of the text vectors (extract/text.py; schedule WP25, the text part;
project doc "WP25 config decisions", "The text part"), on tiny random models
kept under the real names and revisions in a made-up Hugging Face cache, so
that the real loading code runs. Reads nothing from the real cache.

  1  spec       the committed spec is accepted and pins the published table;
                every field changed is refused
  2  averaging  the vectors by hand; equal names once; too long refused
  3  token rows SigLIP 2's by hand; every model's own lengths; a tokenizer
                that is not the model's refused
  4  making     four backbones end to end; refusals; nothing left behind
  5  checks     V1-V6 each fail on vectors or records broken for them
  6  GPU        if there is one: each backbone's vectors, twice

    python tests/test_text.py
"""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
import logging
import os
import shutil
import sys
import tempfile
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
HUB = tempfile.mkdtemp(prefix="hub_")           # before anything imports hf
os.environ.update(HF_HUB_CACHE=HUB, HF_HUB_OFFLINE="1",
                  TRANSFORMERS_VERBOSITY="error",
                  HF_HUB_DISABLE_PROGRESS_BARS="1")
logging.disable(logging.WARNING)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from evaluate import names as N  # noqa: E402
from evaluate.classify import deterministic  # noqa: E402
from extract import text as T  # noqa: E402
from extract.backbones import OpenClipAdapter, Siglip2Adapter  # noqa: E402
from extract.checkpoints import PinError  # noqa: E402
from splits.spec import load_yaml_strict  # noqa: E402

from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.disable_progress_bar()
deterministic()
CPU = torch.device("cpu")
FAILS = []
EXP = os.path.join(ROOT, "experiments")
REAL = load_yaml_strict(os.path.join(EXP, "v3_text", "spec.yaml"))
EXTRACT = load_yaml_strict(os.path.join(EXP, "v3_extract", "spec.yaml"))
FOUR = ["clip_laion2b", "bioclip2", "bioclip25_huge", "siglip2_naflex"]
WIDTHS = {"clip_laion2b": 16, "bioclip2": 32, "bioclip25_huge": 48,
          "siglip2_naflex": 24}


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, text=None, kind=T.TextError):
    """True if fn raises `kind` (with text in its message); any other
    exception counts as False, not as a crash of the test file."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return isinstance(e, kind) and (text is None or text in str(e))
    return False


def group(title, fn):
    """A group that crashes is a failed check, not a stopped test file."""
    print(title)
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        check(f"{title}: ran to the end", False, repr(e)[:300])


def quiet(*_):
    pass


# ------------------------------------------------------- the made-up cache
LETTERS = {c: i + 5 for i, c in enumerate(
    "abcdefghijklmnopqrstuvwxyz.▁")}        # a = 5 ... z = 30, . = 31,
                                                 # space (written _) = 32


def snapshot(b):
    d = os.path.join(HUB, "models--" + b["hub_repo"].replace("/", "--"))
    os.makedirs(os.path.join(d, "refs"), exist_ok=True)
    with open(os.path.join(d, "refs", "main"), "w") as fh:
        fh.write(b["revision"])
    s = os.path.join(d, "snapshots", b["revision"])
    os.makedirs(s, exist_ok=True)
    return s


def make_hub():
    """Tiny random models. -> (the extraction spec with CLIP LAION-2B loaded
    from its hub name like the other two, the registry for it)."""
    import open_clip
    from safetensors.torch import save_file
    from tokenizers import processors
    from transformers import Siglip2Config, Siglip2Model
    from transformers.models.siglip2.tokenization_siglip2 import (
        Siglip2Tokenizer)
    es = copy.deepcopy(EXTRACT)
    clip = es["backbones"]["clip_laion2b"]
    clip["checkpoint"] = "hf-hub:" + clip["hub_repo"]
    reg = dict(T.REGISTRY)
    reg["clip_laion2b"] = lambda: OpenClipAdapter(
        "clip_laion2b", "ViT-L-14", clip["checkpoint"])
    for seed, name in enumerate(FOUR[:3]):
        cfg = {"embed_dim": WIDTHS[name],
               "vision_cfg": {"image_size": 28, "layers": 1, "width": 32,
                              "head_width": 16, "patch_size": 14},
               "text_cfg": {"context_length": 77, "vocab_size": 49408,
                            "width": 32, "heads": 2, "layers": 1}}
        torch.manual_seed(seed)
        s = snapshot(es["backbones"][name])
        save_file({k: v.contiguous().clone() for k, v in open_clip.CLIP(
            **cfg).state_dict().items()},
            os.path.join(s, "open_clip_model.safetensors"))
        with open(os.path.join(s, "open_clip_config.json"), "w") as fh:
            json.dump({"model_cfg": cfg, "preprocess_cfg": {
                "mean": [.5] * 3, "std": [.5] * 3}}, fh)
    s = snapshot(es["backbones"]["siglip2_naflex"])
    tok = Siglip2Tokenizer(vocab={"<pad>": 0, "<eos>": 1, "<bos>": 2,
                                  "<unk>": 3, "<mask>": 4, **LETTERS},
                           merges=[])
    tok._tokenizer.post_processor = processors.TemplateProcessing(
        single="$A <eos>", special_tokens=[("<eos>", 1)])
    tok.save_pretrained(s)
    size = dict(hidden_size=24, intermediate_size=32, num_hidden_layers=1,
                num_attention_heads=2)
    torch.manual_seed(9)
    m = Siglip2Model(Siglip2Config(
        text_config={**size, "vocab_size": 33, "projection_size": 24,
                     "max_position_embeddings": 64, "bos_token_id": 2,
                     "eos_token_id": 1},
        vision_config={**size, "num_patches": 256, "patch_size": 16}))
    with torch.no_grad():
        m.logit_scale.fill_(2.0)                 # learned value: e^2 = 7.389
    m.save_pretrained(s)
    return es, reg


# (species_id, scientific, common, taxonomic_common): 12 and 13 share a
# common name; 14 has none, so its common form is its scientific name.
SPECIES = [(11, "Naso la", "horn", "Naso la with horn"),
           (12, "Naso mi", "tang", "Naso mi with tang"),
           (13, "Zebra so", "tang", "Zebra so with tang"),
           (14, "Pica re", "Pica re", "Pica re only")]


def hashed(path):
    return N.sha256_file(path)


class World:
    """A made-up repository and embeddings folder, and a spec pinned to
    them; the four tiny backbones' vectors made unless told otherwise."""

    def __init__(self, tmp, es, make=FOUR):
        self.root, self.es = os.path.join(tmp, "repo"), copy.deepcopy(es)
        d = N.published_dir(self.root)
        os.makedirs(d)
        buf = io.StringIO()
        w = csv.DictWriter(buf, N.COLUMNS, restval="x", lineterminator="\n")
        w.writeheader()
        for i, a, b, c in SPECIES:
            w.writerow({"species_id": i, "scientific": a, "common": b,
                        "taxonomic_common": c})
        data = buf.getvalue().encode()
        with open(os.path.join(d, N.TABLE), "wb") as fh:
            fh.write(data)
        with open(os.path.join(d, N.MANIFEST), "w") as fh:
            json.dump({"checks": {c: True for c in N.CHECKS},
                       "files_sha256": {N.TABLE: hashlib.sha256(
                           data).hexdigest().upper()}}, fh)
        with open(os.path.join(self.root, "experiments", "v3_text",
                               "spec.yaml"), "w") as fh:
            fh.write("a stand-in\n")
        self.spec = copy.deepcopy(REAL)
        ex = self.spec["extraction"]
        ex["names_table_sha256_normalised"] = N.sha256_normalised(
            os.path.join(d, N.TABLE))
        ex["widths"] = dict(WIDTHS)
        self.emb = os.path.join(tmp, "embeddings")
        self.run = {"spec": "experiments/v3_text/spec.yaml",
                    "embeddings": self.emb}
        for b in FOUR:
            f = os.path.join(self.emb, "v3", b, es["backbones"][b][
                "size_label"], "letterbox", "none-orig", "crops", "t")
            os.makedirs(f)
            np.save(os.path.join(f, "final.npy"),
                    np.zeros((2, WIDTHS[b]), np.float16))
        for b in make:
            self.make(b)

    def make(self, b, log=quiet, **prov):
        return T.extract_backbone(b, self.run, self.spec, self.es, {
            "commit": "c", "versions": {"torch": "x"}, **prov}, self.root,
            CPU, log)

    def verify(self, log=quiet):
        return T.verify(self.run, self.spec, self.es, {"commit": "c"},
                        self.root, CPU, log)

    def path(self, b, f=""):
        return os.path.join(self.emb, "v3_text", b, f)

    def left(self):
        d = os.path.join(self.emb, "v3_text")
        return sorted(os.listdir(d)) if os.path.isdir(d) else []

    def edit(self, b, vectors=None, resign=True, **done):
        """Change a backbone's files, its recorded sha256 brought into line
        unless resign is False."""
        if vectors is not None:
            np.save(self.path(b, T.VECTORS), vectors(np.load(
                self.path(b, T.VECTORS))))
        with open(self.path(b, T.DONE), encoding="utf-8") as fh:
            d = json.load(fh)
        for k, v in done.items():
            d[k] = v(d[k]) if callable(v) else v
        if resign:
            d["vectors_sha256"] = hashed(self.path(b, T.VECTORS))
        with open(self.path(b, T.DONE), "w", encoding="utf-8") as fh:
            json.dump(d, fh)


class Tmp:
    def __enter__(self):
        self.d = tempfile.mkdtemp()
        return self.d

    def __exit__(self, *_):
        """Windows cannot delete a file that is still open or mapped; where
        the system lists this process's (Linux), the same rule is applied."""
        inside, held = os.path.realpath(self.d) + os.sep, []
        if os.path.isdir("/proc/self/fd"):
            for f in os.listdir("/proc/self/fd"):
                held.append(os.path.realpath(f"/proc/self/fd/{f}"))
            with open("/proc/self/maps") as fh:
                held += [ln.split(None, 5)[-1].strip() for ln in fh]
        held = [p for p in held if p.startswith(inside)]
        shutil.rmtree(self.d)
        if held:
            raise PermissionError(f"left open: {held}")


@contextlib.contextmanager
def patched(obj, name, value):
    old = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, old)


# ------------------------------------------------------------------ 1 spec
def test_spec():
    check("the committed spec is accepted", T.validate_spec(
        REAL, EXTRACT) is None)
    ex = REAL["extraction"]
    check("it pins the published names table", N.sha256_normalised(
        os.path.join(N.published_dir(ROOT), N.TABLE))
        == ex["names_table_sha256_normalised"]
        and len(T.table(ROOT, REAL)) == 545)
    said = T.strings(T.table(ROOT, REAL))
    check("1,635 strings, 1,627 of them different: seven pairs of species "
          "share a common name, one has none", (len(said), len(set(said)))
          == (1635, 1627))
    check("its templates: 80, 81, 1, the 81 'a photo of {}.' and the 80",
          [len(T.templates(REAL, t)) for t in (
              "openai_80", "bioclip_81", "siglip2_1")] == [80, 81, 1]
          and T.templates(REAL, "bioclip_81")[0] == "a photo of {}."
          and T.templates(REAL, "bioclip_81")[1:]
          == T.templates(REAL, "openai_80")
          and T.templates(REAL, "siglip2_1") == ["This is a photo of {}."])

    def broken(fn):
        s, e = copy.deepcopy(REAL), copy.deepcopy(EXTRACT)
        fn(s, e)
        return raises(lambda: T.validate_spec(s, e))
    fields = list(T.IMPLEMENTED)
    check("every extraction rule changed or missing is refused", all(
        broken(lambda s, e: s["extraction"].update({k: "other"}))
        and broken(lambda s, e: s["extraction"].pop(k)) for k in fields),
        f"{len(fields)} rules")
    check("so are a pending section, another field, check, tolerance or "
          "width", all(broken(f) for f in (
              lambda s, e: s.update(extraction="PENDING"),
              lambda s, e: s["extraction"].update(more=1),
              lambda s, e: s["extraction"]["checks"].pop("V4"),
              lambda s, e: s["extraction"].update(library_tolerance=0),
              lambda s, e: s["extraction"].update(library_tolerance=0.1),
              lambda s, e: s["extraction"]["widths"].pop("bioclip2"),
              lambda s, e: s["names"].update(if_several="first"))))
    check("and templates, truncation or a model this code does not carry out",
          all(broken(f) for f in (
              lambda s, e: s["templates"].update(combine=["mean", "l2"]),
              lambda s, e: s.update(truncation="cut"),
              lambda s, e: s["templates"]["bioclip_81"].update(first="{}"),
              lambda s, e: s["templates"]["bioclip_81"].update(n=80),
              lambda s, e: s["templates"]["siglip2_1"].update(list=["no"]),
              lambda s, e: s["templates"].update(openai_80=3),
              lambda s, e: s["templates"].update(
                  siglip2_1={"n": 1}),
              lambda s, e: s["backbones"]["bioclip2"].update(
                  templates="none"),
              lambda s, e: s["backbones"]["bioclip2"].update(lowercase=True),
              lambda s, e: s["backbones"]["siglip2_naflex"].update(
                  lowercase=False),
              lambda s, e: s["backbones"]["siglip2_naflex"].update(
                  padding="longest"),
              lambda s, e: e["backbones"].pop("bioclip2"),
              lambda s, e: e["backbones"]["bioclip2"].update(
                  adapter="dinov2"))))


# ------------------------------------------------------------- 2 averaging
class ByHand:
    """A model whose vectors are written down: one per string."""
    context, seen = 4, []
    given = {"a 22": (2, 0), "a 1": (3, 4), "a 2": (2, 0), "b 1": (0, 5), "b 2": (0, 1),
             "c 1": (1, 0), "c 2": (-3, 0.0)}

    def tokens(self, texts):
        self.seen = self.seen + [list(texts)]
        self.now = texts
        return torch.zeros(len(texts), 4), [
            9 if "long" in t else len(t) for t in texts]

    def encode(self, ids):
        return torch.tensor([self.given[t] for t in self.now],
                            dtype=torch.float32)


def test_averaging():
    m = ByHand()
    v, longest = T.embed(m, ["b", "a", "b"], ["{} 1", "{} 2"], 10, CPU)
    # a: (3,4)/5 = (.6,.8) and (1,0): mean (.8,.4), length sqrt(.8)
    r = 0.8 ** 0.5
    want = np.array([(0, 1), (.8 / r, .4 / r), (0, 1)], np.float32)
    check("each template made unit length, averaged, made unit length again",
          v.dtype == np.float32 and np.abs(v - want).max() < 1e-7, str(v[1]))
    check("equal names embedded once, in the order first seen", m.seen
          == [["b 1", "b 2", "a 1", "a 2"]] and (v[0] == v[2]).all()
          and longest == [3, 3, 3])
    m = ByHand()
    w, _ = T.embed(m, ["b", "a", "b"], ["{} 1", "{} 2"], 1, CPU)
    check("a batch is a number of names, not of strings", m.seen
          == [["b 1", "b 2"], ["a 1", "a 2"]] and (w == v).all())
    check("a string longer than the model takes is refused, and named",
          raises(lambda: T.embed(ByHand(), ["a", "long"], ["{} 1"], 10, CPU),
                 "9 tokens, the model takes 4: 'long 1'"))
    check("a name's length is its longest string's, whichever template", [
        T.embed(ByHand(), ["a"], t, 10, CPU)[1] for t in (
            ["{} 1", "{} 22"], ["{} 22", "{} 1"])] == [[4], [4]])
    with patched(ByHand, "context", 3):
        check("one exactly as long as it takes is not", T.embed(
            ByHand(), ["a"], ["{} 1"], 10, CPU)[1] == [3])


# ------------------------------------------------------------ 3 token rows
def test_rows(es):
    with Tmp() as tmp:
        w = World(tmp, es, make=[])
        s = T.load_model("siglip2_naflex", w.spec, es, CPU)
        ids, n = s.tokens(["Naso a.", "b"])
        # n a s o _ a .  = 18 5 23 19 32 5 31, then end 1, then padding 0
        check("SigLIP 2's row by hand: lowercased, no start, end, padded on "
              "the right to 64", ids[0].tolist()
              == [18, 5, 23, 19, 32, 5, 31, 1] + [0] * 56
              and ids[1].tolist() == [6, 1] + [0] * 62 and n == [8, 2])
        with torch.inference_mode():
            right = s.encode(ids[:1])
            left = s.encode(torch.tensor([[0] * 56 + ids[0, :8].tolist()]))
            mask = s.model.text_model(input_ids=ids[:1], attention_mask=(
                ids[:1] > 0).long()).pooler_output
        check("the side and the mask do change the vector", (right - left
              ).abs().max() > 1e-3 and (right - mask).abs().max() > 1e-3)
        check("the row does not follow the tokenizer's own settings, which "
              "here are left and a mask", s.tok.padding_side == "left"
              and "attention_mask" in s.tok.model_input_names)
        check("63 letters fit with the end token; 64 are refused",
              s.tokens(["a" * 63])[1] == [64] and raises(lambda: T.embed(
                  s, ["a" * 64], ["{}"], 1, CPU), "65 tokens"))
        c = T.load_model("bioclip2", w.spec, es, CPU)
        ids, n = c.tokens(["a photo of a tang.", "tang"])
        check("CLIP's rows: start, end, then zeros; their lengths counted",
              [int((r != 0).sum()) for r in ids] == n and ids.shape[1] == 77
              and (ids[:, 0] == 49406).all() and all(
                  ids[i, k - 1] == 49407 for i, k in enumerate(n))
              and n[1] >= 3)
        check("a string CLIP's library would cut short is refused",
              raises(lambda: T.embed(c, ["tang " * 80], ["{}"], 1, CPU),
                     "the model takes 77"))
        check("weights in full precision, logit scales the exponential of "
              "the learned value", abs(s.scale - 7.389056) < 1e-5
              and abs(c.scale - 1 / 0.07) < 1e-4 and all(
                  p.dtype == torch.float32 for m in (c, s)
                  for p in m.model.parameters()))
        check("another context than the spec's is refused, for both kinds",
              all(raises(lambda: (w.spec["backbones"][b].update(context=70),
                                  T.load_model(b, w.spec, es, CPU)),
                         "context") for b in ("bioclip2", "siglip2_naflex")))
        import open_clip
        w = World(os.path.join(tmp, "2"), es, make=[])
        with patched(open_clip, "get_tokenizer", lambda *_: s.tok):
            check("open_clip falling back to another tokenizer is refused",
                  raises(lambda: T.load_model("bioclip2", w.spec, es, CPU),
                         "Siglip2Tokenizer"))
        with patched(open_clip, "get_tokenizer",
                     lambda *_: types.SimpleNamespace(context_length=77)):
            check("even one of the right length", raises(
                lambda: T.load_model("bioclip2", w.spec, es, CPU),
                "SimpleNamespace"))
        w.spec["extraction"]["siglip2_tokens"] = {
            **w.spec["extraction"]["siglip2_tokens"], "pad_id": 1}
        check("so are other end or padding tokens", raises(
            lambda: T.load_model("siglip2_naflex", w.spec, es, CPU),
            "pad ids"))
        w = World(os.path.join(tmp, "3"), es, make=[])
        f = os.path.join(snapshot(es["backbones"]["siglip2_naflex"]),
                         "tokenizer")
        files = [f + ".json", f + "_config.json"]
        for x in files:
            os.rename(x, x + ".away")
        try:
            from transformers import AutoTokenizer
            t = AutoTokenizer.from_pretrained(
                es["backbones"]["siglip2_naflex"]["checkpoint"])
            check("without the tokenizer's files transformers gives an empty "
                  "one, every string the same", t(["naso", "zebra"],
                  add_special_tokens=False)["input_ids"] == [[3], [3]])
            check("which is refused", raises(lambda: w.make(
                "siglip2_naflex"), "not in the local cache")
                and w.left() == [])
        finally:
            for x in files:
                os.rename(x + ".away", x)


# ---------------------------------------------------------------- 4 making
def test_making(es):
    with Tmp() as tmp:
        w = World(tmp, es)
        check("four folders, each with its two files", w.left() == sorted(
            FOUR) and all(sorted(os.listdir(w.path(b))) == [
                "done.json", "vectors.npy"] for b in FOUR))
        ok = {}
        for b in FOUR:
            v = np.load(w.path(b, T.VECTORS))
            d = json.load(open(w.path(b, T.DONE), encoding="utf-8"))
            ok[b] = (v.shape == (4, 3, WIDTHS[b]) and v.dtype == np.float32
                     and d["species_id"] == [11, 12, 13, 14]
                     and d["shape"] == [4, 3, WIDTHS[b]]
                     and d["vectors_sha256"] == hashed(w.path(b, T.VECTORS))
                     and d["commit"] == "c" and d["logit_scale"] > 1
                     and (v[1, 1] == v[2, 1]).all()      # "tang"
                     and (v[3, 0] == v[3, 1]).all()      # no common name
                     and not (v[0, 0] == v[1, 0]).all())
        check("shape, species, sha256, commit; equal names, equal vectors",
              all(ok.values()), str(ok))
        d = json.load(open(w.path("siglip2_naflex", T.DONE)))
        # "this is a photo of " 19, the name, "." 1, end 1
        check("the longest strings, by hand for SigLIP 2", d[
            "longest_tokens"] == {f: 21 + max(len(s[i]) for s in SPECIES)
                                  for i, f in enumerate(T.FORMS, 1)}
              and d["context"] == 64, str(d["longest_tokens"]))
        m = T.load_model("bioclip2", w.spec, es, CPU)
        with torch.inference_mode():
            e = torch.stack([m.model.encode_text(m.tok(t.replace(
                "{}", "Naso la")), normalize=True)[0]
                for t in T.templates(REAL, "bioclip_81")]).mean(0)
        check("one vector made the long way, a string at a time", np.abs(
            (e / e.norm()).numpy() - np.load(w.path(
                "bioclip2", T.VECTORS))[0, 0]).max() < 1e-6)
        check("a made backbone is never written over", raises(
            lambda: w.make("bioclip2"), "exists"))
        v = open(w.path("bioclip2", T.VECTORS), "rb").read()
        shutil.rmtree(w.path("bioclip2"))
        os.makedirs(w.path("bioclip2.part", "old"))
        w.make("bioclip2")
        check("what a killed run left is cleared, and the vectors are the "
              "same bytes", sorted(os.listdir(w.path("bioclip2"))) == [
                  "done.json", "vectors.npy"] and w.left() == sorted(FOUR)
              and open(w.path("bioclip2", T.VECTORS), "rb").read() == v)

    def refused(text, change, kind=T.TextError, b="bioclip2"):
        with Tmp() as tmp:
            w = World(tmp, es, make=[])
            change(w)
            return raises(lambda: w.make(b), text, kind) and w.left() == []
    check("refused, nothing left: a backbone without text", refused(
        "not one of", lambda w: None, b="dinov2_vitl14_reg"))
    check("a names table other than the spec's", refused(
        "not the spec's", lambda w: w.spec["extraction"].update(
            names_table_sha256_normalised="0" * 64)))
    check("a checkpoint other than the pinned revision", refused(
        "spec pins", lambda w: w.es["backbones"]["bioclip2"].update(
            revision="f" * 40), PinError))
    check("a registry entry that loads something else", refused(
        "registry", lambda w: w.es["backbones"]["bioclip2"].update(
            arch="ViT-H-14"), PinError))
    check("another width than the spec's", refused(
        "width", lambda w: w.spec["extraction"]["widths"].update(
            bioclip2=31)))

    def half(adapter):
        load = adapter.load

        def halved(*a):
            load(*a).model.half().float = lambda: adapter.model
            return adapter
        adapter.load = halved
        return adapter
    with Tmp() as tmp:
        w, old = World(tmp, es, make=[]), T.REGISTRY["bioclip2"]
        with patched(T, "REGISTRY", {**T.REGISTRY,
                                     "bioclip2": lambda: half(old())}):
            check("weights left in half precision", raises(
                lambda: w.make("bioclip2"), "not float32")
                and w.left() == [])


# ---------------------------------------------------------------- 5 checks
def test_checks(es):
    with Tmp() as tmp:
        w = World(tmp, es)
        said = []
        path = w.verify(lambda *a: said.append(str(a[0])))
        man = json.load(open(path, encoding="utf-8"))
        check("all pass: the manifest, with every backbone's sha256, scale "
              "and pins", os.path.basename(path) == "text_manifest.json"
              and man["checks"] == {c: True for c in T.CHECKS}
              and list(man["backbones"]) == FOUR and all(
                  f["vectors_sha256"] == hashed(w.path(b, T.VECTORS))
                  and f["done_sha256"] == hashed(w.path(b, T.DONE))
                  and f["library_gap"] < 1e-5 and f["logit_scale"] > 1
                  for b, f in man["backbones"].items())
              and sum(s.startswith("  ok    V") for s in said) == 6)
        check("verified once only", raises(w.verify, "exists"))
        keep = os.path.join(tmp, "kept")
        os.remove(path)
        shutil.copytree(os.path.join(w.emb, "v3_text"), keep)

        def failing(change, spec=None):
            """Which checks fail once the files are changed."""
            shutil.rmtree(os.path.join(w.emb, "v3_text"))
            shutil.copytree(keep, os.path.join(w.emb, "v3_text"))
            change()
            bad = T.run_checks(w.run, w.spec, w.es, w.root, CPU, quiet)[0]
            return {c for c in T.CHECKS if bad[c]}
        check("control: nothing fails on the files as made",
              failing(lambda: None) == set())

        def bump(v):
            v[2, 2, 0] = np.nextafter(v[2, 2, 0], 1)
            return v

        def swap(v):
            return v[[1, 0, 2, 3]]

        def turn(v):
            """One species' unit vector, its first two numbers exchanged."""
            v[0, 0, [0, 1]] = v[0, 0, [1, 0]]
            return v
        b = "bioclip2"
        check("V1: a file changed after it was recorded", "V1" in failing(
            lambda: w.edit(b, bump, resign=False)))
        check("V1: a backbone missing, or without its record", failing(
            lambda: shutil.rmtree(w.path(b))) == {"V1"} and failing(
                lambda: os.remove(w.path(b, T.DONE))) == {"V1"})
        check("V1: made from another spec, table, template list or "
              "checkpoint", all(failing(lambda: w.edit(
                  b, pins=lambda p: {**p, k: "other"})) == {"V1"} for k in (
                      "spec_sha256_normalised", "templates", "checkpoint",
                      "names_table_sha256_normalised")))
        check("V1: another backbone's record", failing(
            lambda: w.edit(b, backbone="clip_laion2b")) == {"V1"})
        check("V1: one made at another commit, or with other versions",
              failing(lambda: w.edit(b, commit="d")) == {"V1"} and failing(
                  lambda: w.edit(b, versions={"torch": "y"})) == {"V1"})
        check("V2: a species short, half precision, not unit length, not "
              "finite", all("V2" in failing(lambda: w.edit(b, f)) for f in (
                  lambda v: v[:3], lambda v: v.astype(np.float16),
                  lambda v: v * 1.001, lambda v: v * np.nan)))
        check("V2: the same numbers kept in double precision", failing(
            lambda: w.edit(b, lambda v: v.astype(np.float64))) == {"V2"})
        check("V2: species or forms recorded in another order", failing(
            lambda: w.edit(b, species_id=[12, 11, 13, 14])) == {"V2"}
            and failing(lambda: w.edit(b, text_forms=T.FORMS[::-1]))
            == {"V2"})
        img = os.path.join(w.emb, "v3", b, "224px")
        os.rename(img, img + "x")
        check("V2: no image vectors to compare the width with", failing(
            lambda: None) == {"V2"})
        os.rename(img + "x", img)
        f = os.path.join(img, "letterbox", "none-orig", "crops", "t",
                         "final.npy")
        np.save(f, np.zeros((2, 33), np.float16))
        check("V2: image vectors of another width", failing(
            lambda: None) == {"V2"})
        np.save(f, np.zeros((2, 32), np.float16))
        check("V3: other lengths than recorded", failing(lambda: w.edit(
            b, longest_tokens=lambda t: {**t, "common": 5})) == {"V3"}
            and failing(lambda: w.edit(b, context=76)) == {"V3"})
        with patched(T.OpenClipText, "tokens", lambda self, t: (
                self.tok(t), [78] * len(t))):
            check("V3: a string longer than the model takes", failing(
                lambda: None) == {"V3"})
        check("V4: one number of one vector a single step away; nothing "
              "else notices", failing(lambda: w.edit(b, bump)) == {"V4"})
        check("V4: another logit scale", failing(lambda: w.edit(
            b, logit_scale=lambda x: x + 1e-6)) == {"V4"})
        check("V4 and V5: two species exchanged", {"V4", "V5"} <= failing(
            lambda: w.edit(b, swap)))

        def wrong_side(self, texts, right=T.Siglip2Text.tokens):
            ids, n = right(self, texts)
            return torch.stack([r.roll(64 - k) for r, k in zip(ids, n)]), n

        def remade():
            shutil.rmtree(w.path("siglip2_naflex"))
            w.make("siglip2_naflex")
        with patched(T.Siglip2Text, "tokens", wrong_side):
            check("V5 alone: SigLIP 2 padded on the left, made and checked "
                  "by the same wrong code", failing(remade) == {"V5"})

        def one_short(m, names, temps, *a, embed=T.embed):
            return embed(m, names, temps[:-1] or temps, *a)
        with patched(T, "embed", one_short):
            check("V5 alone: one template of the 81 left out", failing(
                lambda: [(shutil.rmtree(w.path(x)), w.make(x))
                         for x in FOUR[:3]]) == {"V5"})
        check("V6: two names sharing a vector; one name with two",
              {"V6", "V4"} <= failing(lambda: w.edit(b, lambda v: (
                  v.__setitem__((0, 0), v[1, 0]), v)[1])) and {"V6", "V4"}
              <= failing(lambda: w.edit(b, lambda v: (v.__setitem__(
                  (1, 1), v[0, 1]), v)[1])))
        shutil.rmtree(os.path.join(w.emb, "v3_text"))
        shutil.copytree(keep, os.path.join(w.emb, "v3_text"))
        w.edit(b, turn)
        said = []
        check("a failure: no manifest, its own file, and why", raises(
            lambda: w.verify(lambda *a: said.append(str(a[0]))),
            "checks failed: V4, V5") and "text_manifest.json" not in w.left()
            and "text_manifest.failed.json" in w.left()
            and any("made again" in s for s in said))


# ------------------------------------------------------------------- 6 GPU
def test_gpu(es, dev=None):
    """As embed.py and verify.py run: deterministic mode set before CUDA
    starts (nothing above touches it), every backbone made twice, then its
    library's route."""
    if dev is None and not torch.cuda.is_available():
        print("  skipped: no GPU here")
        return
    dev = dev or torch.device("cuda:0")
    said = [x for s in SPECIES for x in s[1:]]
    with Tmp() as tmp:
        w = World(tmp, es, make=[])
        for b in FOUR:
            temps = T.templates(w.spec, w.spec["backbones"][b]["templates"])
            m = T.load_model(b, w.spec, es, dev)
            v, _ = T.embed(m, said, temps, 10, dev)
            again, _ = T.embed(m, said, temps, 10, dev)
            with torch.inference_mode():
                lib = m.library(said, temps, dev).cpu().numpy()
            cpu, _ = T.embed(T.load_model(b, w.spec, es, CPU), said, temps,
                             10, CPU)
            gaps = [float(np.abs(v - x).max()) for x in (lib, cpu)]
            check(f"{b} on {dev}: the same bytes twice, its library and the "
                  "CPU agree", (v == again).all() and max(gaps) < 1e-4,
                  f"{gaps[0]:.1e}, {gaps[1]:.1e}")


def main():
    try:
        es, reg = make_hub()
        T.REGISTRY = reg
        assert isinstance(reg["siglip2_naflex"](), Siglip2Adapter)
        for title, fn in (("1 spec", test_spec),
                          ("2 averaging", test_averaging),
                          ("3 token rows", lambda: test_rows(es)),
                          ("4 making", lambda: test_making(es)),
                          ("5 checks", lambda: test_checks(es)),
                          ("6 GPU", lambda: test_gpu(es))):
            group(title, fn)
    finally:
        shutil.rmtree(HUB, ignore_errors=True)   # weights may be mapped
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
