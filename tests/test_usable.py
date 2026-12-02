#!/usr/bin/env python3
"""Checks of the "usable at k" rule (evaluate/draws.py; WP22 decision 1).

A species is usable at k if its deployments can be divided so that some hold
at least k crops (references) and the rest at least q_min (queries).

  1  example     the 90/9/9/9 case is not usable at k = 100; the old WP8 /
                 lock_v1 rule passes it (so the check can tell them apart)
  2  boundaries  exact edges: 100+10 yes, 100+9 no, 99+11 no, one
                 deployment never, nothing never
  3  brute force the rule equals enumeration of every set of deployments, on
                 4,000 random cases; three deliberately broken rules must
                 disagree with enumeration somewhere
  4  properties  order does not matter; usable at k implies usable at any
                 smaller k; usable_at agrees with usable; usable_species
                 picks the right species
  5  inputs      zero, negative, fractional or true/false counts, k < 1 and
                 q_min < 1 are refused
  6  draws       make_draws (the WP8 draw code) succeeds for a species
                 exactly when the rule says it is usable, on 1,500 random
                 cases; and make_draws' output is unchanged by this edit
                 (fingerprint taken from the code before it)

Every check has negative controls that must fail.

    python tests/test_usable.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate.draws import (make_draws, usable, usable_at,  # noqa: E402
                            usable_species)

FAILS = []
Q = 10
KS = [1, 5, 20, 50, 100]

# make_draws on the fixed input built by fingerprint_input(), computed from
# evaluate/draws.py at 4badbe4, before `usable` was added.
MAKE_DRAWS_SHA256 = \
    "f1273a8c7d3971e72999395e7e7c3625b90f3688160702dd666cf0337c6351e1"


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


def enumerate_rule(counts, k, q_min):
    """Reference answer: try every set of deployments."""
    total = sum(counts)
    return any(k <= sum(s) <= total - q_min
               for r in range(len(counts) + 1)
               for s in itertools.combinations(counts, r))


def old_rule(counts, k, q_min):
    """WP8 / lock_v1 (wp8_profile.py, lock_cut_split.py): an approximation."""
    if not counts:
        return False
    total = sum(counts)
    return total >= k + q_min and total - max(counts) >= q_min


def broken_upper(counts, k, q_min):
    """Mutation: queries must be MORE than q_min (off by one)."""
    total = sum(counts)
    return any(k <= sum(s) < total - q_min
               for r in range(len(counts) + 1)
               for s in itertools.combinations(counts, r))


def broken_lower(counts, k, q_min):
    """Mutation: references must be MORE than k (off by one)."""
    total = sum(counts)
    return any(k < sum(s) <= total - q_min
               for r in range(len(counts) + 1)
               for s in itertools.combinations(counts, r))


def random_cases(n, seed):
    r = random.Random(seed)
    for _ in range(n):
        m = r.randint(1, 9)
        # a mix of small and large deployments, as in OzFish
        counts = [r.choice([r.randint(1, 15), r.randint(1, 130)])
                  for _ in range(m)]
        yield counts, r.choice(KS), r.choice([1, 5, 10])


def test_example():
    print("1. the 90/9/9/9 example")
    c = [90, 9, 9, 9]
    check("not usable at k = 100", usable(c, 100, q_min=Q) is False)
    check("control: the old rule passes it", old_rule(c, 100, Q) is True)
    check("usable at k = 90 (90 refs, 27 queries)", usable(c, 90, q_min=Q))
    check("usable at k = 99 (90 + 9 refs, 18 queries)", usable(c, 99, q_min=Q))


def test_boundaries():
    print("2. boundaries")
    check("100 + 10 usable at 100", usable([100, 10], 100, q_min=Q))
    check("100 + 9 not usable at 100", not usable([100, 9], 100, q_min=Q))
    check("99 + 11 not usable at 100", not usable([99, 11], 100, q_min=Q))
    check("one deployment never usable", not any(
        usable([c], k, q_min=Q) for c in (1, 50, 10_000) for k in KS))
    check("no deployments never usable", not any(
        usable([], k, q_min=Q) for k in KS))
    check("1 + 1 usable at k = 1 with q_min = 1", usable([1, 1], 1, q_min=1))
    check("1 + 1 not usable at k = 1 with q_min = 2",
          not usable([1, 1], 1, q_min=2))


def test_brute_force():
    print("3. against enumeration")
    cases = list(random_cases(4000, seed=20261202))
    bad = [(c, k, q) for c, k, q in cases
           if usable(c, k, q_min=q) != enumerate_rule(c, k, q)]
    n_yes = sum(enumerate_rule(c, k, q) for c, k, q in cases)
    check("equals enumeration on 4,000 random cases", not bad,
          f"{len(bad)} disagree, e.g. {bad[:2]}" if bad
          else f"({n_yes} usable, {len(cases) - n_yes} not)")
    for name, fn in (("old WP8 / lock_v1 rule", old_rule),
                     ("queries > q_min (off by one)", broken_upper),
                     ("references > k (off by one)", broken_lower)):
        n = sum(fn(c, k, q) != enumerate_rule(c, k, q) for c, k, q in cases)
        check(f"control: {name} disagrees with enumeration", n > 0,
              f"{n} cases")


def test_properties():
    print("4. properties")
    r = random.Random(5)
    cases = list(random_cases(1500, seed=11))
    order = all(usable(c, k, q_min=q)
                == usable(r.sample(c, len(c)), k, q_min=q)
                for c, k, q in cases)
    check("order of deployments does not matter", order)
    mono = all(not usable(c, k, q_min=q) or all(
        usable(c, j, q_min=q) for j in range(1, k))
        for c, k, q in cases[:300])
    check("usable at k implies usable at every smaller k", mono)
    agree = all(usable_at(c, KS, q_min=q)
                == {k: usable(c, k, q_min=q) for k in KS}
                for c, _, q in cases)
    check("usable_at agrees with usable at every k", agree)
    sd = {"a": {"d1": 90, "d2": 9, "d3": 9, "d4": 9},
          "b": {"d1": 100, "d2": 10},
          "c": {"d1": 500}}
    check("usable_species at 100 picks only b",
          usable_species(sd, 100, q_min=Q) == ["b"])
    check("usable_species at 90 picks a and b",
          usable_species(sd, 90, q_min=Q) == ["a", "b"])


def test_inputs():
    print("5. inputs refused")
    for name, fn in (
            ("a zero count", lambda: usable([5, 0], 1, q_min=Q)),
            ("a negative count", lambda: usable([5, -1], 1, q_min=Q)),
            ("a fractional count", lambda: usable([5, 2.5], 1, q_min=Q)),
            ("a true/false count", lambda: usable([5, True], 1, q_min=Q)),
            ("k = 0", lambda: usable([50, 50], 0, q_min=Q)),
            ("q_min = 0", lambda: usable([50, 50], 5, q_min=0)),
            ("q_min not given", lambda: usable([50, 50], 5))):
        check(f"refuses {name}", raises(fn, (ValueError, TypeError)))
    check("control: a valid call is not refused",
          not raises(lambda: usable([50, 50], 5, q_min=Q), (ValueError, TypeError)))


def species_input(counts_by_species):
    labels, sd = [], {}
    for sp, counts in counts_by_species.items():
        sd[sp] = {}
        for d, n in enumerate(counts):
            sd[sp][("src", f"{sp}_D{d}")] = n
            labels += [{"key": f"{sp}-{d}-{i}", "species": sp, "source": "src",
                        "deployment": f"{sp}_D{d}"} for i in range(n)]
    return labels, sd


def fingerprint_input():
    r = random.Random(7)
    labels, sd = [], {}
    for s in range(12):
        sp = f"sp{s}"
        sd[sp] = {}
        for d in range(r.randint(2, 7)):
            n = r.randint(1, 60)
            sd[sp][("oz", f"D{s}_{d}")] = n
            labels += [{"key": f"{sp}-{d}-{i}", "species": sp, "source": "oz",
                        "deployment": f"D{s}_{d}"} for i in range(n)]
    return labels, sd


def test_draws():
    print("6. agreement with make_draws")
    cases = list(random_cases(1500, seed=3))
    by_case = {f"s{i}": c for i, (c, _, _) in enumerate(cases)}
    labels, sd = species_input(by_case)
    disagree, n_yes = [], 0
    for k in KS:
        out = make_draws(labels, sd, n_draws=1, k_max=k, q_min=Q,
                         seed=20261202, max_tries=1000)
        failed = set(out["failed"])
        for sp, c in by_case.items():
            u = usable(c, k, q_min=Q)
            n_yes += u
            if u == (sp in failed):
                disagree.append((c, k, u))
    check("make_draws succeeds exactly for the usable species "
          f"({len(cases)} cases x {len(KS)} k)", not disagree,
          f"{len(disagree)} disagree, e.g. {disagree[:2]}" if disagree
          else f"({n_yes} usable)")
    old_dis = sum(old_rule(c, k, Q) == (f"s{i}" in set(
        make_draws(labels, {f"s{i}": sd[f"s{i}"]}, n_draws=1, k_max=k,
                   q_min=Q, seed=20261202)["failed"]))
        for i, (c, k, _) in enumerate(cases[:400]))
    check("control: the old rule disagrees with make_draws", old_dis > 0,
          f"{old_dis} of 400 cases")
    labels, sd = fingerprint_input()
    out = make_draws(labels, sd, n_draws=4, k_max=20, q_min=10,
                     seed=20261005)
    got = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
    check("make_draws output unchanged by this edit", got == MAKE_DRAWS_SHA256,
          "" if got == MAKE_DRAWS_SHA256 else f"got {got[:12]}")
    out2 = make_draws(labels, sd, n_draws=4, k_max=20, q_min=10,
                      seed=20261006)
    got2 = hashlib.sha256(json.dumps(out2, sort_keys=True).encode()).hexdigest()
    check("control: another seed changes the fingerprint",
          got2 != MAKE_DRAWS_SHA256)


if __name__ == "__main__":
    test_example()
    test_boundaries()
    test_brute_force()
    test_properties()
    test_inputs()
    test_draws()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
