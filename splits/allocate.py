"""Groups to partitions, and the held-out genera (WP22 decisions 7a, 7b, 7d).

No random-number library: items are put in hash order, sorted by
sha256("{seed}|{job}|{stratum}|{item}") as lowercase hex (ties, never
expected, by the item). Repeatable in any language or version.
"""
from __future__ import annotations

import hashlib
from collections import Counter

from evaluate.draws import usable


def hash_key(seed, job, stratum, item):
    s = f"{seed}|{job}|{'' if stratum is None else stratum}|{item}"
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def hash_order(items, seed, job, stratum):
    items = list(items)
    if len(set(items)) != len(items):
        raise ValueError(f"{job}/{stratum}: duplicate items")
    return sorted(items, key=lambda x: (hash_key(seed, job, stratum, x), x))


def largest_remainder(n, shares_percent, tie_keys=None):
    """Counts per partition summing exactly to n. Each partition gets
    floor(n * share / 100); the leftover go to the largest remainders.
    Exact ties go in the order of tie_keys (one sortable key per partition;
    `allocate` passes each partition's sha256 key, so ties fall at random but
    repeatably, D7a as corrected 3 December). Without tie_keys, partition
    order. Integer arithmetic only."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError(f"n must be a non-negative integer, got {n!r}")
    if sum(shares_percent) != 100 or any(s < 0 for s in shares_percent):
        raise ValueError(f"shares must be non-negative and sum to 100: "
                         f"{shares_percent}")
    quota = [n * s for s in shares_percent]           # in hundredths
    out = [q // 100 for q in quota]
    rem = [q % 100 for q in quota]
    left = n - sum(out)
    tk = list(range(len(out))) if tie_keys is None else list(tie_keys)
    if len(tk) != len(out):
        raise ValueError("one tie key per partition")
    for i in sorted(range(len(out)), key=lambda i: (-rem[i], tk[i], i))[:left]:
        out[i] += 1
    return out


def tie_keys(seed, job, stratum, partitions):
    """Each partition's sha256 key for breaking exact ties in a stratum."""
    return [hash_key(seed, job, stratum, p) for p in partitions]


def allocate(groups_by_stratum, shares_percent, partitions, take_order,
             seed, job):
    """groups_by_stratum: {stratum: iterable of group ids}.
    -> (partition_of {group: partition},
        counts {stratum: {partition: n}})
    Within each stratum the counts are fixed first (largest remainder, exact
    ties by sha256), then the groups are taken in hash order: take_order[0]
    first, and so on."""
    seen = Counter(g for gs in groups_by_stratum.values() for g in set(gs))
    multi = sorted(g for g, n in seen.items() if n > 1)
    if multi:
        raise ValueError(f"{job}: groups in more than one stratum: {multi[:5]}")
    partition_of, counts = {}, {}
    for stratum in sorted(groups_by_stratum, key=str):
        groups = sorted(set(groups_by_stratum[stratum]))
        n_of = dict(zip(partitions, largest_remainder(
            len(groups), shares_percent,
            tie_keys(seed, job, stratum, partitions))))
        order = hash_order(groups, seed, job, stratum)
        i = 0
        for p in take_order:
            for g in order[i:i + n_of[p]]:
                partition_of[g] = p
            i += n_of[p]
        counts[stratum] = n_of
    return partition_of, counts


def eligible_genera(species_groups, genus_of, *, k, min_species, q_min):
    """species_groups: {species: {group: crops}} over ALL OzFish deployments.
    -> sorted genera with at least min_species species usable at k."""
    n = Counter(genus_of.get(sp) for sp, deps in species_groups.items()
                if genus_of.get(sp) and usable(deps.values(), k, q_min=q_min))
    return sorted(g for g, c in n.items() if c >= min_species)


def pick_genera(eligible, n, seed):
    """The first n eligible genera in hash order (job `genera`), sorted."""
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible genera, need {n}")
    return sorted(hash_order(eligible, seed, "genera", "")[:n])
