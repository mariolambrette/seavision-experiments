#!/usr/bin/env python3
"""Checks of the v3 split core (splits/; schedule WP22), on made-up data.

  1  spec        the real spec loads; rules fingerprint ignores line endings,
                 comments and limits but not rules; broken specs refused
  2  rounding    largest remainder: exact sums, matches a reference built
                 from exact fractions, hand-worked cases, empty shares stay
                 empty; exact ties follow the sha256 tie keys, so validation
                 and test share them about evenly (a fixed order would give
                 validation every one)
  3  order       sha256 hash order: the documented string, a permutation,
                 independent of input order, roughly uniform
  4  allocate    per-stratum counts, every group once, take order, groups in
                 two strata refused, seed changes the result
  5  genera      eligibility by the exact usable rule; the pick is the first
                 n in hash order, roughly uniform
  6  standards   a hand-worked example: usable counts, the shared fixed set,
                 unseen species in TEST only, shares and the held-out cap as
                 exact fractions, which limits are missed
  7  labels      ungrouped, heldout, flags, unknown groups refused
  8  draws       deterministic; real-draw attempts redraw whole and keep the
                 first draw meeting every limit; impossible limits give none;
                 null limits refused; trial seeds never equal real ones

Every check has negative controls that must fail.

    python tests/test_splits_v3.py
"""
from __future__ import annotations

import copy
import hashlib
import os
import random
import sys
from collections import Counter
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from splits import allocate as A  # noqa: E402
from splits import draw as D  # noqa: E402
from splits import spec as S  # noqa: E402
from splits import standards as ST  # noqa: E402
from splits.label import label_record  # noqa: E402

SPEC_PATH = os.path.join(ROOT, "experiments", "v3_split", "spec.yaml")
PARTS = ["train", "validation", "test"]
TAKE = ["validation", "test", "train"]
FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=(ValueError, KeyError)):
    try:
        fn()
    except exc:
        return True
    return False


def spec_text():
    with open(SPEC_PATH, encoding="utf-8") as fh:
        return fh.read()


def filled(spec, **kw):
    s = copy.deepcopy(spec)
    s["limits"].update({"largest_k": 100, "fixed_set_min": 1, "unseen_min": 1,
                        "share_band_points": 50, "heldout_cap_percent": 100,
                        "fixed_set_includes_heldout": True})
    s["limits"].update(kw)
    return s


# ----------------------------------------------------------------- 1 spec
def test_spec():
    print("1. spec")
    text = spec_text()
    spec = S.load_spec_text(text)
    check("the real spec loads and validates", spec["rules"]["seed"] == 12345)
    check("limits set from the trial (3 December): none null, values as decided",
          not S.missing_limits(spec) and spec["limits"] == {
              "largest_k": 50, "fixed_set_min": 61, "unseen_min": 6,
              "share_band_points": 3.1, "heldout_cap_percent": 26.0,
              "fixed_set_includes_heldout": True})
    check("require_limits accepts the spec as it stands",
          S.require_limits(spec) == spec["limits"])
    blank = text
    for key in ("largest_k: 50", "fixed_set_min: 61", "unseen_min: 6 ",
                "share_band_points: 3.1", "heldout_cap_percent: 26.0"):
        blank = blank.replace(key, key.split(":")[0] + ": null ", 1)
    bspec = S.load_spec_text(blank)
    check("null limits still load (before a trial) and are listed as missing",
          sorted(S.missing_limits(bspec)) == sorted(
              ["largest_k", "fixed_set_min", "unseen_min", "share_band_points",
               "heldout_cap_percent"]) and raises(lambda: S.require_limits(bspec)))
    h = S.rules_hash(spec)
    crlf = S.load_spec_text(text.replace("\n", "\r\n").rstrip("\r\n"))
    check("fingerprint unchanged by CRLF and no final newline",
          S.rules_hash(crlf) == h)
    noted = S.load_spec_text(text.replace("rules:\n", "rules:  # a note\n", 1))
    check("fingerprint unchanged by a comment", S.rules_hash(noted) == h)
    check("fingerprint unchanged by filling the limits",
          S.rules_hash(filled(spec)) == h)
    t = copy.deepcopy(spec)
    t["rules"]["usable"]["q_min"] = 9
    check("control: fingerprint changes when a rule changes",
          S.rules_hash(t) != h)
    for name, a, b in (
            ("a duplicate key", "spec_format: 1", "spec_format: 1\nspec_format: 1"),
            ("shares summing to 101", "[40, 30, 30]", "[40, 30, 31]"),
            ("partitions out of order", "partitions: [train, validation, test]",
             "partitions: [validation, train, test]"),
            ("unseen_k not among ks", "unseen_k: 20", "unseen_k: 25"),
            ("a missing (misspelt) limit", "  heldout_cap_percent: 26.0",
             "  heldout_cap: 26.0"),
            ("largest_k not among ks", "largest_k: 50", "largest_k: 30"),
            ("a fractional unseen_min", "unseen_min: 6 ", "unseen_min: 6.5 "),
            ("a negative unseen_min", "unseen_min: 6 ", "unseen_min: -6 "),
            ("true as fixed_set_min", "fixed_set_min: 61", "fixed_set_min: true"),
            ("a negative share band", "share_band_points: 3.1",
             "share_band_points: -3.1"),
            ("a zero held-out cap", "heldout_cap_percent: 26.0",
             "heldout_cap_percent: 0"),
            ("a number as fixed_set_includes_heldout",
             "fixed_set_includes_heldout: true", "fixed_set_includes_heldout: 1"),
            ("another usable function", "evaluate.draws.usable_at",
             "evaluate.draws.old_rule"),
            ("a fixed tie order", "rounding_ties: hash_order",
             "rounding_ties: partition_order"),
            ("a pinned conflict with no stratum",
             '"20160305_E045.0400_S12.6700": "Ilot Mtsamboro (Mayotte)"',
             '"20160305_E045.0400_S12.6700": ""'),
            ("a source with no stratum_conflicts entry",
             "      shares_percent: [70, 15, 15]\n      stratum_conflicts: {}\n",
             "      shares_percent: [70, 15, 15]\n")):
        bad = text.replace(a, b, 1)
        check(f"refuses {name}", bad != text and raises(
            lambda: S.load_spec_text(bad)))
    check("control: the unbroken text is accepted",
          not raises(lambda: S.load_spec_text(text)))


# -------------------------------------------------------------- 2 rounding
def reference_lr(n, shares):
    q = [Fraction(n * s, 100) for s in shares]
    base = [int(x) for x in q]
    left = n - sum(base)
    order = sorted(range(len(q)), key=lambda i: (-(q[i] - base[i]), i))
    for i in order[:left]:
        base[i] += 1
    return base


def test_rounding():
    print("2. largest remainder")
    sets = [[40, 30, 30], [0, 50, 50], [70, 15, 15], [0, 0, 100], [34, 33, 33]]
    sums = all(sum(A.largest_remainder(n, s)) == n
               for n in range(301) for s in sets)
    check("sums exactly, n = 0..300, five share sets", sums)
    ref = all(A.largest_remainder(n, s) == reference_lr(n, s)
              for n in range(301) for s in sets)
    check("equals a reference built from exact fractions", ref)
    near = all(abs(c - Fraction(n * s, 100)) < 1
               for n in range(301) for s in sets
               for c, s in zip(A.largest_remainder(n, s), s))
    check("every partition within one group of its exact quota", near)
    cases = {(2, (40, 30, 30)): [1, 1, 0], (1, (40, 30, 30)): [1, 0, 0],
             (10, (40, 30, 30)): [4, 3, 3], (7, (70, 15, 15)): [5, 1, 1],
             (3, (70, 15, 15)): [2, 1, 0], (1, (0, 50, 50)): [0, 1, 0],
             (5, (0, 0, 100)): [0, 0, 5], (0, (40, 30, 30)): [0, 0, 0]}
    bad = {k: A.largest_remainder(k[0], list(k[1])) for k in cases
           if A.largest_remainder(k[0], list(k[1])) != cases[k]}
    check("hand-worked cases (no tie keys: ties in partition order)", not bad,
          str(bad) if bad else "")
    check("a 0% partition never gets a group",
          all(A.largest_remainder(n, [0, 50, 50])[0] == 0
              and A.largest_remainder(n, [0, 0, 100])[:2] == [0, 0]
              for n in range(301)))
    plain = [round(2 * s / 100) for s in (40, 30, 30)]
    check("control: plain rounding of 2 groups gives 3", sum(plain) == 3,
          str(plain))
    check("refuses shares not summing to 100",
          raises(lambda: A.largest_remainder(5, [40, 30, 31])))
    check("refuses a negative count", raises(lambda: A.largest_remainder(-1, [40, 30, 30])))
    check("a tie goes by the tie keys",
          A.largest_remainder(1, [0, 50, 50], ["b", "a", "c"]) == [0, 1, 0]
          and A.largest_remainder(1, [0, 50, 50], ["b", "c", "a"]) == [0, 0, 1])
    check("tie keys never beat a larger remainder (train keeps its group)",
          all(A.largest_remainder(2, [40, 30, 30], k)[0] == 1
              for k in (["z", "a", "b"], ["z", "b", "a"])))
    check("refuses the wrong number of tie keys",
          raises(lambda: A.largest_remainder(1, [0, 50, 50], ["a", "b"])))
    one = {f"site{i:04d}": [f"sh{i:04d}"] for i in range(1000)}
    pof, _ = A.allocate(one, [0, 50, 50], PARTS, TAKE, "12345", "fishwio")
    n_val = sum(1 for p in pof.values() if p == "validation")
    check("1,000 one-shooting sites at 0/50/50: validation 500 +/- 60",
          abs(n_val - 500) <= 60 and set(pof.values()) <= {"validation", "test"},
          f"validation {n_val}")
    fixed = sum(A.largest_remainder(1, [0, 50, 50])[1] for _ in range(1000))
    check("control: a fixed tie order gives validation all 1,000", fixed == 1000)
    check("tie keys are the partitions' sha256 keys for the stratum",
          A.tie_keys("12345", "fishwio", "S1", PARTS)
          == [hashlib.sha256(f"12345|fishwio|S1|{p}".encode()).hexdigest()
              for p in PARTS])


# ----------------------------------------------------------------- 3 order
def test_order():
    print("3. hash order")
    want = hashlib.sha256(b"12345|ozfish|A|A000001").hexdigest()
    check("hash of the documented string '12345|ozfish|A|A000001'",
          A.hash_key("12345", "ozfish", "A", "A000001") == want)
    check("an empty stratum is written as nothing between the bars",
          A.hash_key("12345", "genera", "", "Chromis")
          == hashlib.sha256(b"12345|genera||Chromis").hexdigest()
          == A.hash_key("12345", "genera", None, "Chromis"))
    items = [f"G{i:04d}" for i in range(200)]
    o = A.hash_order(items, "12345", "ozfish", "A")
    check("a permutation of the items", sorted(o) == items and len(o) == 200)
    check("independent of input order",
          A.hash_order(list(reversed(items)), "12345", "ozfish", "A") == o)
    check("by sha256 of each item's string",
          o == sorted(items, key=lambda x: hashlib.sha256(
              f"12345|ozfish|A|{x}".encode()).hexdigest()))
    diff = [A.hash_order(items, *a) != o for a in (
        ("12346", "ozfish", "A"), ("12345", "fishwio", "A"),
        ("12345", "ozfish", "B"))]
    check("seed, job and stratum each change the order", all(diff))
    five = ["a", "b", "c", "d", "e"]
    first = Counter(A.hash_order(five, str(s), "j", "")[0] for s in range(5000))
    check("roughly uniform: each of 5 items first 1000 +/- 150 times in 5,000",
          all(abs(first[x] - 1000) <= 150 for x in five), str(dict(first)))
    plain = Counter(sorted(five)[0] for _ in range(5000))
    check("control: plain sorting is not uniform",
          not all(abs(plain[x] - 1000) <= 150 for x in five))
    check("refuses duplicate items",
          raises(lambda: A.hash_order(["x", "x"], "1", "j", "")))


# -------------------------------------------------------------- 4 allocate
def strata_example():
    r = random.Random(4)
    return {s: [f"{s}{i:04d}" for i in range(n)]
            for s, n in (("A", r.randint(80, 120)), ("B", 37), ("E", 2),
                         ("G", 1))}


def test_allocate():
    print("4. allocate")
    st = strata_example()
    pof, cnt = A.allocate(st, [40, 30, 30], PARTS, TAKE, "12345", "ozfish")
    check("every group allocated once",
          sorted(pof) == sorted(g for gs in st.values() for g in gs))
    lr = {s: A.largest_remainder(len(st[s]), [40, 30, 30],
                                 A.tie_keys("12345", "ozfish", s, PARTS))
          for s in st}
    ok = all(Counter(pof[g] for g in st[s])
             == Counter({p: n for p, n in zip(PARTS, lr[s]) if n})
             and [cnt[s][p] for p in PARTS] == lr[s] for s in st)
    check("each stratum's counts are the largest-remainder counts", ok)
    oA = A.hash_order(sorted(st["A"]), "12345", "ozfish", "A")
    nv, nt = cnt["A"]["validation"], cnt["A"]["test"]
    check("taken in hash order: validation first, then test, then train",
          all(pof[g] == "validation" for g in oA[:nv])
          and all(pof[g] == "test" for g in oA[nv:nv + nt])
          and all(pof[g] == "train" for g in oA[nv + nt:]))
    e = Counter(pof[g] for g in st["E"])
    check("a 2-group stratum: one train, one of validation or test",
          e["train"] == 1 and e["validation"] + e["test"] == 1)
    again, _ = A.allocate(st, [40, 30, 30], PARTS, TAKE, "12345", "ozfish")
    other, _ = A.allocate(st, [40, 30, 30], PARTS, TAKE, "12346", "ozfish")
    check("same seed, same allocation", again == pof)
    check("control: another seed, another allocation", other != pof)
    pooled, _ = A.allocate({"all": [g for gs in st.values() for g in gs]},
                           [40, 30, 30], PARTS, TAKE, "12345", "ozfish")
    check("control: pooling the strata misses the per-stratum counts",
          any(Counter(pooled[g] for g in st[s]) != Counter(
              pof[g] for g in st[s]) for s in st))
    check("refuses a group in two strata", raises(lambda: A.allocate(
        {"A": ["x", "y"], "B": ["y"]}, [40, 30, 30], PARTS, TAKE, "1", "j")))
    yb, _ = A.allocate({"": ["d1", "d2", "d3"]}, [0, 0, 100], PARTS, TAKE,
                       "12345", "yolo-bruv")
    check("all test at 0/0/100", set(yb.values()) == {"test"})


# ---------------------------------------------------------------- 5 genera
def old_rule(counts, k, q):
    return bool(counts) and sum(counts) >= k + q and sum(counts) - max(counts) >= q


def test_genera():
    print("5. held-out genera")
    sg = {"s1": {"d1": 30, "d2": 15}, "s2": {"d1": 25, "d3": 10},
          "s3": {"d1": 30, "d2": 15}, "s4": {"d1": 19, "d2": 9, "d3": 9},
          "s5": {"d1": 500}}
    gof = {"s1": "Ga", "s2": "Ga", "s3": "Gb", "s4": "Gb", "s5": "Gc"}
    el = A.eligible_genera(sg, gof, k=20, min_species=2, q_min=10)
    check("eligible: only the genus with two usable species", el == ["Ga"])
    n_old = Counter(gof[s] for s, d in sg.items()
                    if old_rule(list(d.values()), 20, 10))
    check("control: the old rule would also admit Gb (19+9+9 at k = 20)",
          n_old["Gb"] >= 2)
    gen = [f"Genus{i:02d}" for i in range(20)]
    pick = A.pick_genera(gen, 5, "12345")
    check("five, sorted, from the list", len(pick) == 5 and pick == sorted(pick)
          and set(pick) <= set(gen))
    check("the first five in hash order",
          pick == sorted(A.hash_order(gen, "12345", "genera", "")[:5]))
    check("another seed, another pick", A.pick_genera(gen, 5, "12346") != pick)
    ten = gen[:10]
    freq = Counter(g for s in range(4000) for g in A.pick_genera(ten, 5, str(s)))
    check("roughly uniform: each of 10 picked 2000 +/- 200 times in 4,000",
          all(abs(freq[g] - 2000) <= 200 for g in ten))
    check("refuses picking more genera than are eligible",
          raises(lambda: A.pick_genera(gen[:3], 5, "1")))


# ------------------------------------------------------------- 6 standards
def toy():
    sg = {"a": {"T1": 30, "V1": 15, "V2": 10, "S1": 15, "S2": 10},
          "b": {"S1": 25, "S2": 10},
          "c": {"T1": 40, "T2": 12},
          "d": {"V1": 100, "V2": 10, "S1": 100, "S2": 10}}
    gof = {"a": "Ga", "b": "Gb", "c": "Gb", "d": "Gc"}
    pof = {"T1": "train", "T2": "train", "V1": "validation",
           "V2": "validation", "S1": "test", "S2": "test"}
    return sg, gof, pof


def measure_toy(held=("Gb",)):
    sg, gof, pof = toy()
    return ST.measure(sg, gof, pof, set(held), partitions=PARTS,
                      nominal_percent=[40, 30, 30], ks=[1, 5, 20, 50, 100],
                      q_min=10, unseen_k=20)


def test_standards():
    print("6. standards (hand-worked example)")
    v = measure_toy()
    check("usable in validation: 2, 2, 1, 1, 1 at k = 1, 5, 20, 50, 100",
          [v["usable"]["validation"][k] for k in (1, 5, 20, 50, 100)]
          == [2, 2, 1, 1, 1])
    check("usable in test: 3, 3, 2, 1, 1",
          [v["usable"]["test"][k] for k in (1, 5, 20, 50, 100)]
          == [3, 3, 2, 1, 1])
    check("shared fixed set: {a, d} at k <= 5, {d} above",
          v["fixed_species"][5] == ["a", "d"] and v["fixed_species"][20] == ["d"]
          and [v["fixed_set"][k] for k in (1, 5, 20, 50, 100)] == [2, 2, 1, 1, 1])
    check("control: test alone would give 3 at k = 5", v["usable"]["test"][5] == 3)
    check("unseen in test: 1 (b); train (familiar place) 1 (c); validation 0",
          v["unseen"] == {"train": 1, "validation": 0, "test": 1}
          and v["unseen_species_test"] == ["b"])
    check("control: lock_v1's way (test + train records) would count 2",
          v["unseen"]["test"] + v["unseen"]["train"] == 2)
    check("species-level crops: train 82, validation 135, test 170",
          v["species_crops"] == {"train": 82, "validation": 135, "test": 170})
    check("shares exact: train 8200/387 %",
          v["share"]["train"] == Fraction(8200, 387)
          and v["share_dev"]["train"] == Fraction(8200, 387) - 40)
    check("held-out cap exact: 5200/82 %", v["heldout_cap"] == Fraction(5200, 82))
    v2 = measure_toy(held=("Gc",))
    check("fixed set without held-out species drops d when Gc is held",
          v2["fixed_set"][100] == 1 and v2["fixed_set_no_heldout"][100] == 0)
    lim = {"largest_k": 100, "fixed_set_min": 1, "unseen_min": 1,
           "share_band_points": 20, "heldout_cap_percent": 70,
           "fixed_set_includes_heldout": True}
    check("meets every limit in a passing set", ST.failed(v, lim) == [])
    for key, val, want in (("fixed_set_min", 2, "fixed_set"),
                           ("unseen_min", 2, "unseen"),
                           ("share_band_points", 18, "shares"),
                           ("heldout_cap_percent", 60, "heldout_cap")):
        check(f"misses {want} when {key} = {val}",
              ST.failed(v, {**lim, key: val}) == [want])
    check("fixed set without held-out species is used when asked",
          ST.failed(v2, {**lim, "fixed_set_includes_heldout": False})
          == ["fixed_set"] and ST.failed(v2, lim) == [])
    edge = {**v, "share_dev": {"train": Fraction(5, 2), "validation": 0, "test": 0}}
    check("a share exactly on the band passes (2.5 against 2.5)",
          "shares" not in ST.failed(edge, {**lim, "share_band_points": 2.5}))
    check("control: just inside the band fails (2.5 against 2.4999)",
          "shares" in ST.failed(edge, {**lim, "share_band_points": 2.4999}))
    check("refuses a null limit",
          raises(lambda: ST.failed(v, {**lim, "fixed_set_min": None})))
    j = ST.as_json(v)
    check("as_json: fractions to rounded floats, k keys to strings",
          j["share"]["train"] == round(8200 / 387, 4) and "100" in j["fixed_set"])


# ---------------------------------------------------------------- 7 labels
def test_labels():
    print("7. labels")
    pof = {("ozfish", "T1"): "train", ("ozfish", "V1"): "validation",
           ("ozfish", "S1"): "test"}
    held = {"Gb"}
    cases = [(("ozfish", "T1", "Ga"), ("train", 0)),
             (("ozfish", "T1", "Gb"), ("heldout", 1)),
             (("ozfish", "V1", "Gb"), ("validation", 1)),
             (("ozfish", "S1", "Gb"), ("test", 1)),
             (("ozfish", "T1", ""), ("train", 0)),
             (("fathomnet", "", "Gb"), ("ungrouped", 1)),
             (("fishwio", "", ""), ("ungrouped", 0))]
    bad = [(a, label_record(*a, pof, held), w) for a, w in cases
           if label_record(*a, pof, held) != w]
    check("each case labelled as expected", not bad, str(bad) if bad else "")
    check("never a held-out record labelled train",
          all(label_record("ozfish", "T1", g, pof, held)[0] != "train"
              for g in held))
    check("refuses a group with no partition",
          raises(lambda: label_record("ozfish", "X9", "Ga", pof, held)))
    check("control: the same group under another source is refused",
          raises(lambda: label_record("fishwio", "T1", "Ga", pof, held)))


# ----------------------------------------------------------------- 8 draws
def synthetic_input(seed=8):
    r = random.Random(seed)
    strata = {"ozfish": {s: [f"{s}{i:04d}" for i in range(n)]
                         for s, n in (("A", 60), ("B", 40), ("E", 30), ("G", 70))},
              "fishwio": {f"site{i}": [f"sh{i}_{j}" for j in range(r.randint(1, 5))]
                          for i in range(6)},
              "fathomnet": {inst: [f"{inst}-{j}" for j in range(n)]
                            for inst, n in (("MBARI", 50), ("SEFSC", 12), ("ONC", 2))},
              "yolo-bruv": {"": [f"Y{j}" for j in range(9)]}}
    groups = [g for gs in strata["ozfish"].values() for g in gs]
    species_groups, genus_of = {}, {}
    for i in range(120):
        sp = f"sp{i:03d}"
        genus_of[sp] = f"Genus{i % 25:02d}"
        deps = r.sample(groups, r.randint(1, 30))
        species_groups[sp] = {g: max(1, int(r.paretovariate(1.2) * 4))
                              for g in deps}
    eligible = A.eligible_genera(species_groups, genus_of, k=20,
                                 min_species=2, q_min=10)
    return D.DrawInput(strata, species_groups, genus_of, eligible)


def test_draws():
    print("8. draws")
    spec = S.load_spec_text(spec_text())
    rules = spec["rules"]
    inp = synthetic_input()
    check(f"synthetic input has enough eligible genera ({len(inp.eligible)})",
          len(inp.eligible) >= 10)
    d1 = D.draw_once(inp, rules, "12345")
    d2 = D.draw_once(inp, rules, "12345")
    check("same seed, identical draw",
          d1["partition_of"] == d2["partition_of"] and d1["genera"] == d2["genera"]
          and d1["values"] == d2["values"])
    every = {(s, g) for s, st in inp.strata.items() for gs in st.values()
             for g in gs}
    check("every group of every source allocated", set(d1["partition_of"]) == every)
    check("no FishWIO or YOLO-BRUV group in train",
          not any(p == "train" for (s, _g), p in d1["partition_of"].items()
                  if s in ("fishwio", "yolo-bruv")))
    check("YOLO-BRUV all test",
          {p for (s, _g), p in d1["partition_of"].items() if s == "yolo-bruv"}
          == {"test"})
    ok = all([d1["counts"][src][st][p] for p in PARTS] == A.largest_remainder(
        len(gs), rules["sources"][src]["shares_percent"],
        A.tie_keys("12345", src, st, PARTS))
        for src, sts in inp.strata.items() for st, gs in sts.items())
    check("every stratum's counts are the largest-remainder counts", ok)
    check("genera are the first five in hash order",
          d1["genera"] == A.pick_genera(inp.eligible, 5, "12345"))
    d3 = D.draw_once(inp, rules, "12346")
    check("the next seed redraws both groups and genera",
          d3["partition_of"] != d1["partition_of"] and d3["genera"] != d1["genera"])

    caps = [D.draw_once(inp, rules, str(12345 + a))["values"]["heldout_cap"]
            for a in range(rules["max_attempts"])]
    best = caps.index(min(caps))
    lim = filled(spec, heldout_cap_percent=float(min(caps)) + 1e-9)["limits"]
    chosen, log = D.real_draw(inp, rules, lim)
    check(f"keeps the first draw meeting every limit (attempt {best})",
          chosen is not None and chosen["seed"] == str(12345 + best)
          and len(log) == best + 1)
    check("every earlier attempt logged with what it missed",
          all(e["failed"] for e in log[:-1]) and log[-1]["failed"] == [])
    none, log = D.real_draw(inp, rules, filled(spec, fixed_set_min=10**6)["limits"])
    check("impossible limits: no draw kept, all 10 attempts logged",
          none is None and len(log) == 10
          and all("fixed_set" in e["failed"] for e in log))
    check("refuses null limits",
          raises(lambda: D.real_draw(inp, rules,
                                     dict(spec["limits"], fixed_set_min=None))))
    r20 = copy.deepcopy(rules)
    r20["trial"]["n_draws"] = 20
    tr = D.trial(inp, r20)
    seeds = [t["seed"] for t in tr]
    check("trial seeds are trial-1 ... trial-20",
          seeds == [f"trial-{i}" for i in range(1, 21)])
    real = {str(12345 + a) for a in range(10)}
    check("no trial seed is a real seed", not set(seeds) & real)
    check("trial is deterministic", [t["values"] for t in D.trial(inp, r20)]
          == [t["values"] for t in tr])
    check("control: trial draws differ from each other",
          len({tuple(t["genera"]) for t in tr}) > 1)


if __name__ == "__main__":
    test_spec()
    test_rounding()
    test_order()
    test_allocate()
    test_genera()
    test_standards()
    test_labels()
    test_draws()
    print(f"\n{'ALL PASSED' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)
