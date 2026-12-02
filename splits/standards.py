"""What a draw holds, and which standards it misses (WP22 decisions 3-5).

Counted on OzFish, crops set, species-level crops only, by deployment (a
held-out-genus crop in a training deployment counts towards training's
share, as it sits in a training deployment). Shares and the held-out cap are
exact fractions, so a limit is never missed or met by rounding.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction

from evaluate.draws import usable_at

STANDARDS = ["fixed_set", "unseen", "shares", "heldout_cap"]


def measure(species_groups, genus_of, partition_of, heldout, *, partitions,
            nominal_percent, ks, q_min, unseen_k):
    """species_groups: {species: {group: crops}}, OzFish, species-level.
    partition_of: {group: partition}. heldout: set of genera.
    -> values (see keys below). Species lists are sorted."""
    held = {sp for sp in species_groups if genus_of.get(sp) in heldout}
    ks_all = sorted(set(ks) | {unseen_k})
    by_p = {p: defaultdict(dict) for p in partitions}
    crops = {p: 0 for p in partitions}
    held_crops = {p: 0 for p in partitions}
    for sp, deps in species_groups.items():
        for g, n in deps.items():
            p = partition_of[g]
            by_p[p][sp][g] = n
            crops[p] += n
            if sp in held:
                held_crops[p] += n
    usable_sp = {p: {k: [] for k in ks_all} for p in partitions}
    for p in partitions:
        for sp in sorted(by_p[p]):
            ok = usable_at(by_p[p][sp].values(), ks_all, q_min=q_min)
            for k in ks_all:
                if ok[k]:
                    usable_sp[p][k].append(sp)
    fixed = {k: sorted(set(usable_sp["validation"][k])
                       & set(usable_sp["test"][k])) for k in ks}
    total = sum(crops.values())
    share = {p: Fraction(100 * crops[p], total) if total else Fraction(0)
             for p in partitions}
    nom = dict(zip(partitions, nominal_percent))
    return {
        "usable": {p: {k: len(usable_sp[p][k]) for k in ks} for p in partitions},
        "fixed_set": {k: len(fixed[k]) for k in ks},
        "fixed_set_no_heldout": {k: sum(1 for s in fixed[k] if s not in held)
                                 for k in ks},
        "fixed_species": fixed,
        # unseen-genus species usable at unseen_k in each partition's
        # deployments; the standard is `test` (new survey); `train` is the
        # held-out records in training deployments (familiar place), reported
        "unseen": {p: sum(1 for s in usable_sp[p][unseen_k] if s in held)
                   for p in partitions},
        "unseen_species_test": [s for s in usable_sp["test"][unseen_k]
                                if s in held],
        "species_crops": dict(crops),
        "share": share,
        "share_dev": {p: share[p] - nom[p] for p in partitions},
        "heldout_cap": (Fraction(100 * held_crops["train"], crops["train"])
                        if crops["train"] else Fraction(0)),
    }


def failed(values, limits):
    """Standards the draw misses, in STANDARDS order. Every limit must be
    set (the real draw refuses to run otherwise)."""
    miss = [k for k, v in limits.items() if v is None]
    if miss:
        raise ValueError(f"limits not set: {miss}")
    k = limits["largest_k"]
    key = "fixed_set" if limits["fixed_set_includes_heldout"] \
        else "fixed_set_no_heldout"
    band = Fraction(str(limits["share_band_points"]))
    cap = Fraction(str(limits["heldout_cap_percent"]))
    out = []
    if values[key][k] < limits["fixed_set_min"]:
        out.append("fixed_set")
    if values["unseen"]["test"] < limits["unseen_min"]:
        out.append("unseen")
    if any(abs(d) > band for d in values["share_dev"].values()):
        out.append("shares")
    if values["heldout_cap"] > cap:
        out.append("heldout_cap")
    return out


def as_json(values, digits=4):
    """values with exact fractions as rounded floats and k keys as strings,
    for writing (comparisons always use the exact values)."""
    def conv(v):
        if isinstance(v, Fraction):
            return round(float(v), digits)
        if isinstance(v, dict):
            return {str(a): conv(b) for a, b in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        return v
    return conv(values)
