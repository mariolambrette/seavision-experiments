"""One draw, the real draw's attempts, and the trial run (WP22 decisions 6, 7d).

A draw divides every source's groups (stratum by stratum) and picks the
held-out genera, all from one seed label, then measures the standards. The
real draw tries seed, seed + 1, ... up to max_attempts and keeps the first
that meets every standard; a failed draw is redrawn whole, never patched.
The trial run makes draws "trial-1" ... "trial-N" under the same rules and
keeps only their measurements.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from splits import allocate, standards


@dataclass
class DrawInput:
    """Everything a draw needs, built by the record loader.

    strata:          {source: {stratum: [group ids]}}, grouped records only
    species_groups:  {species: {group: crops}}, OzFish crops set,
                     species-level records
    genus_of:        {species: genus}, from the WoRMS lineage
    eligible:        genera that may be held out (computed over all OzFish
                     before any division)
    """
    strata: dict
    species_groups: dict
    genus_of: dict
    eligible: list
    meta: dict = field(default_factory=dict)


def draw_once(inp, rules, seed_label):
    parts, take = rules["partitions"], rules["take_order"]
    partition_of, counts = {}, {}
    for source in sorted(rules["sources"]):
        cfg = rules["sources"][source]
        pof, cnt = allocate.allocate(inp.strata.get(source, {}),
                                     cfg["shares_percent"], parts, take,
                                     seed_label, source)
        partition_of.update({(source, g): p for g, p in pof.items()})
        counts[source] = cnt
    genera = allocate.pick_genera(inp.eligible, rules["heldout_genera"]["n"],
                                  seed_label)
    oz_part = {g: p for (s, g), p in partition_of.items() if s == "ozfish"}
    u = rules["usable"]
    values = standards.measure(
        inp.species_groups, inp.genus_of, oz_part, set(genera),
        partitions=parts,
        nominal_percent=rules["sources"]["ozfish"]["shares_percent"],
        ks=u["ks"], q_min=u["q_min"],
        unseen_k=rules["standards"]["unseen_k"])
    return {"seed": seed_label, "partition_of": partition_of,
            "counts": counts, "genera": genera, "values": values}


def real_draw(inp, rules, limits):
    """-> (chosen draw or None, attempt log)."""
    log = []
    for a in range(rules["max_attempts"]):
        seed = str(rules["seed"] + a)
        d = draw_once(inp, rules, seed)
        miss = standards.failed(d["values"], limits)
        log.append({"attempt": a, "seed": seed, "failed": miss,
                    "genera": d["genera"],
                    "values": standards.as_json(
                        {k: v for k, v in d["values"].items()
                         if k not in ("fixed_species",)})})
        if not miss:
            return d, log
    return None, log


def trial(inp, rules):
    """-> one row per trial draw: seed label, genera, measurements."""
    t = rules["trial"]
    out = []
    for i in range(1, t["n_draws"] + 1):
        seed = f"{t['seed_prefix']}{i}"
        d = draw_once(inp, rules, seed)
        out.append({"seed": seed, "genera": d["genera"],
                    "values": d["values"]})
    return out
