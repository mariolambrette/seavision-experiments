"""Load and check the v3 split spec (experiments/v3_split/spec.yaml).

`rules` is fixed before the trial run; `limits` is filled in from the trial
and committed before the real draw. The trial records `rules_hash`; the real
draw refuses to run if it has changed, or if any limit is still null. The
hash is of the PARSED rules (canonical JSON), never the file's bytes, so line
endings and comments cannot change it.
"""
from __future__ import annotations

import hashlib
import json

import yaml

LIMIT_KEYS = ["largest_k", "fixed_set_min", "unseen_min", "share_band_points",
              "heldout_cap_percent", "fixed_set_includes_heldout"]


class _Strict(yaml.SafeLoader):
    pass


def _no_duplicates(loader, node, deep=False):
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    dup = sorted({str(k) for k in keys if keys.count(k) > 1})
    if dup:
        raise ValueError(f"duplicate keys in spec: {dup}")
    return yaml.SafeLoader.construct_mapping(loader, node, deep)


_Strict.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
                        _no_duplicates)


def load_yaml_strict(path):
    """Any YAML file (e.g. run.yaml) with duplicate keys refused."""
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh.read(), Loader=_Strict)


def load_spec_text(text):
    spec = yaml.load(text, Loader=_Strict)
    validate(spec)
    return spec


def load_spec(path):
    with open(path, encoding="utf-8") as fh:
        return load_spec_text(fh.read())


def rules_hash(spec):
    blob = json.dumps(spec["rules"], sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True)
    return hashlib.sha256(blob.encode("ascii")).hexdigest()


def validate(spec):
    """Internal consistency of the spec. Raises ValueError."""
    for top in ("spec_format", "version", "rules", "limits"):
        if top not in spec:
            raise ValueError(f"spec has no `{top}`")
    r = spec["rules"]
    parts = r["partitions"]
    if parts != ["train", "validation", "test"]:
        raise ValueError(f"partitions must be train, validation, test: {parts}")
    if sorted(r["take_order"]) != sorted(parts):
        raise ValueError("take_order must name each partition once")
    for src, cfg in r["sources"].items():
        sh = cfg["shares_percent"]
        if (len(sh) != len(parts) or sum(sh) != 100
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 0
                       for x in sh)):
            raise ValueError(f"{src}: shares_percent must be {len(parts)} "
                             f"non-negative integers summing to 100: {sh}")
    if r["rounding"] != "largest_remainder":
        raise ValueError("rounding must be largest_remainder")
    if r.get("rounding_ties") != "hash_order":
        raise ValueError("rounding_ties must be hash_order")
    for src, cfg in r["sources"].items():
        sc = cfg.get("stratum_conflicts")
        if not isinstance(sc, dict) or not all(
                isinstance(g, str) and isinstance(st, str) and st
                for g, st in sc.items()):
            raise ValueError(f"{src}: stratum_conflicts must map group ids to "
                             "strata (an empty mapping if there are none)")
    u = r["usable"]
    if u["function"] != "evaluate.draws.usable_at":
        raise ValueError("usable.function must be evaluate.draws.usable_at")
    if r["standards"]["unseen_k"] not in u["ks"]:
        raise ValueError("standards.unseen_k must be one of usable.ks")
    if r["heldout_genera"]["eligible_k"] not in u["ks"]:
        raise ValueError("heldout_genera.eligible_k must be one of usable.ks")
    for key in ("seed", "max_attempts"):
        v = r[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    lim = spec["limits"]
    if sorted(lim) != sorted(LIMIT_KEYS):
        raise ValueError(f"limits must hold exactly {LIMIT_KEYS}")
    if lim["largest_k"] is not None and lim["largest_k"] not in u["ks"]:
        raise ValueError("limits.largest_k must be one of usable.ks")
    for key in ("fixed_set_min", "unseen_min"):
        v = lim[key]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int)
                              or v < 0):
            raise ValueError(f"limits.{key} must be a non-negative integer")
    for key in ("share_band_points", "heldout_cap_percent"):
        v = lim[key]
        if v is not None and (isinstance(v, bool)
                              or not isinstance(v, (int, float)) or v <= 0):
            raise ValueError(f"limits.{key} must be a positive number")
    v = lim["fixed_set_includes_heldout"]
    if v is not None and not isinstance(v, bool):
        raise ValueError("limits.fixed_set_includes_heldout must be true or false")
    return True


def missing_limits(spec):
    return [k for k in LIMIT_KEYS if spec["limits"][k] is None]


def require_limits(spec):
    miss = missing_limits(spec)
    if miss:
        raise ValueError(f"limits not yet set from the trial run: {miss}")
    return spec["limits"]
