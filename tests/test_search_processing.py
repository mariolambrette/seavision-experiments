#!/usr/bin/env python3
"""Checks of reading and processing for the v3 search (evaluate/wp9_store.py
v3 layout, evaluate/processing.py; schedule WP25, code part 2; project doc
"WP25 config decisions", decision 3), on made-up data with known answers.

  1  reading      the v3 layout read by key, in any order, exactly; .part
                  folders ignored; missing keys, incomplete folders and
                  duplicate keys refused; the WP9 layout read as before
  2  options      the (geometry, option) folders of a configuration:
                  average = the four geometries, never native; mirror adds
                  the mirror view; anything else refused
  3  views        each view L2-normalised, then the equal-weight mean, by hand
  4  processing   none/none is L2 only; survey centring by hand; labels and
                  row order play no part; whitening equals Ledoit-Wolf's
                  shrunk covariance to the power -1/2 and whitens it; ZCA and
                  PCA whitening give the same cosines; float32 out; refusals
  5  text side    the view-averaged final vector, L2, never processed
  6  pool         every crop of the partition at any rank, source only,
                  surveys from the stratum; refusals
  7  end to end   survey offsets planted on identical species vectors are
                  removed by survey centring and kept without it

    python tests/test_search_processing.py
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import processing as P  # noqa: E402
from evaluate.draws import RECORD_COLUMNS, SPLIT_COLUMNS  # noqa: E402
from evaluate.wp9_store import Store  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}"
          f"{('  ' + detail) if detail else ''}")
    if not ok:
        FAILS.append(name)


def raises(fn, exc=Exception, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e)
    return False


def close(a, b, tol=1e-6):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.allclose(a, b, atol=tol, rtol=0))


# ------------------------------------------------------------- 1 reading
def tar_folder(d, keys, arrays, done=True):
    os.makedirs(d)
    with open(os.path.join(d, "keys.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(keys) + "\n")
    for n, a in arrays.items():
        np.save(os.path.join(d, f"{n}.npy"), np.asarray(a, np.float16))
    if done:
        with open(os.path.join(d, "done.json"), "w", encoding="utf-8") as fh:
            json.dump({"rows": len(keys)}, fh)


def value(tar, i):
    # exactly representable in float16
    return [tar * 100 + i, 0.5 * i, -2.0]


def test_reading(tmp):
    print("1 reading")
    root = os.path.join(tmp, "emb")
    base = os.path.join(root, "bb", "224px", "letterbox", "none-orig", "crops")
    keys = {0: [f"k{i}" for i in range(5)], 1: [f"k{i}" for i in range(5, 9)]}
    for t, ks in keys.items():
        rows = [value(t, i) for i in range(len(ks))]
        tar_folder(os.path.join(base, f"crops-ozfish-00000{t}"), ks,
                   {"final": rows, "cls@3": np.asarray(rows) * 2})
    tar_folder(os.path.join(base, "crops-ozfish-000009.part"), ["junk"],
               {"final": [[9, 9, 9]]}, done=False)
    st = Store(root, "bb", "224px", "letterbox", option="none-orig")
    want = ["k7", "k0", "k4", "k5", "k2"]
    got = st.array(want, "final")
    exp = [value(1, 2), value(0, 0), value(0, 4), value(1, 0), value(0, 2)]
    check("rows by key in any order, exactly", got.dtype == np.float32
          and np.array_equal(got, np.asarray(exp, np.float32)))
    check("another array by name", np.array_equal(
        st.array(["k6"], "cls@3"), np.asarray([value(1, 1)], np.float32) * 2))
    check(".part folder ignored", not st.has("junk") and len(st.loc) == 9)
    check("missing key refused", raises(lambda: st.array(["k1", "nope"], "final"),
                                        KeyError))
    check("no keys refused", raises(lambda: st.array([], "final"), ValueError))
    sq = os.path.join(root, "bb", "224px", "square_m10", "none-orig",
                      "square-m10", "square-m10-ozfish-000000")
    tar_folder(sq, ["k0"], {"final": [[1, 2, 3]]})
    st2 = Store(root, "bb", "224px", "square_m10", option="none-orig")
    check("square_m10 reads the square-m10 set",
          np.array_equal(st2.array(["k0"], "final"), [[1, 2, 3]]))
    bad = os.path.join(root, "bb", "224px", "distort", "none-orig", "crops")
    tar_folder(os.path.join(bad, "crops-ozfish-000000"), ["k0"],
               {"final": [[1, 1, 1]]}, done=False)
    check("folder without done.json refused", raises(
        lambda: Store(root, "bb", "224px", "distort", option="none-orig"),
        RuntimeError, "done.json"))
    dup = os.path.join(root, "bb", "224px", "letterbox", "clahe-orig", "crops")
    tar_folder(os.path.join(dup, "crops-ozfish-000000"), ["a", "b"],
               {"final": [[1, 1, 1], [2, 2, 2]]})
    tar_folder(os.path.join(dup, "crops-ozfish-000001"), ["b"],
               {"final": [[3, 3, 3]]})
    check("duplicate key refused", raises(
        lambda: Store(root, "bb", "224px", "letterbox", option="clahe-orig"),
        RuntimeError, "duplicate"))
    check("missing option folder refused", raises(
        lambda: Store(root, "bb", "224px", "letterbox", option="none-mirror"),
        FileNotFoundError))
    w9 = os.path.join(root, "w9", "448px", "letterbox", "crops",
                      "crops-ozfish-000000")
    tar_folder(w9, ["x", "y"], {"cls@31": [[1, 0, 0], [0, 2, 0]],
                                "patch_mean@31": [[0, 0, 3], [4, 0, 0]]})
    s9 = Store(root, "w9", 448, "letterbox")
    check("WP9 layout read as before", np.array_equal(
        s9.matrix(["y", "x"], "cls", 31), [[0, 2, 0], [1, 0, 0]]))
    check("WP9 '+' readout as before", close(
        s9.matrix(["x", "y"], "cls+patch_mean", 31),
        [[1, 0, 0, 0, 0, 1], [0, 1, 0, 1, 0, 0]]))


# ------------------------------------------------------------- 2 options
def test_options():
    print("2 options")
    g4 = ["letterbox", "distort", "square_m00", "square_m10"]
    g5 = ["letterbox", "distort", "native", "square_m00", "square_m10"]
    check("single geometry, original view",
          P.option_folders("letterbox", "none", "none", g4)
          == [("letterbox", "none-orig")])
    check("mirror adds the mirror view",
          P.option_folders("native", "clahe", "mirror", g5)
          == [("native", "clahe-orig"), ("native", "clahe-mirror")])
    av = P.option_folders("average", "clahe", "mirror", g5)
    check("average = the four geometries x views, never native",
          av == [(g, f"clahe-{v}") for g in g4 for v in ("orig", "mirror")]
          and all(g != "native" for g, _ in av))
    check("native refused where the backbone has none",
          raises(lambda: P.option_folders("native", "none", "none", g4),
                 P.ProcessingError))
    check("average refused without the four geometries",
          raises(lambda: P.option_folders("average", "none", "none",
                                          ["letterbox", "native"]),
                 P.ProcessingError))
    check("bad enhancement or tta refused",
          raises(lambda: P.option_folders("letterbox", "CLAHE", "none", g4),
                 P.ProcessingError)
          and raises(lambda: P.option_folders("letterbox", "none", "flip", g4),
                     P.ProcessingError))


# --------------------------------------------------------------- 3 views
def test_views():
    print("3 views")
    a = np.array([[3.0, 4.0], [1.0, 0.0]], np.float32)
    b = np.array([[0.0, 5.0], [0.0, 2.0]], np.float32)
    check("L2 each view, then the mean (by hand)",
          close(P.average_views([a, b]), [[0.3, 0.9], [0.5, 0.5]]))
    check("one view: its L2", close(P.average_views([a]), [[0.6, 0.8], [1, 0]]))
    check("float32 out", P.average_views([a, b]).dtype == np.float32)
    check("views of different shapes refused",
          raises(lambda: P.average_views([a, b[:1]]), P.ProcessingError))
    check("no views refused", raises(lambda: P.average_views([]),
                                     P.ProcessingError))


# ---------------------------------------------------------- 4 processing
def lw_reference(x):
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(x)
    vals, vecs = np.linalg.eigh(lw.covariance_)
    return lw, vals, vecs


def test_processing():
    print("4 processing")
    rng = np.random.default_rng(0)
    # correlated columns of unequal variance: isotropic noise would make
    # Ledoit-Wolf shrink fully (shrinkage 1), and whitening a mere scale
    mix = rng.normal(size=(6, 6)) * np.array([5, 3, 2, 1, 0.5, 0.2])
    x = rng.normal(size=(40, 6)) @ mix
    sv = np.array(["A"] * 20 + ["B"] * 20)
    pr = P.Processor("none", "none").fit(x, sv)
    check("none/none: L2 only", close(pr.transform(x, sv), P.l2(x)))
    pool = np.array([[1.0, 0], [3, 0], [0, 2], [0, 4]])
    psv = np.array(["A", "A", "B", "B"])
    pc = P.Processor("survey", "none").fit(pool, psv)
    check("survey means by hand", close(pc.means["A"], [2, 0])
          and close(pc.means["B"], [0, 3]))
    check("centred then L2 by hand", close(
        pc.transform(np.array([[2.0, 1], [1, 3]]), np.array(["A", "B"])),
        [[0, 1], [1, 0]]))
    perm = rng.permutation(40)
    a = P.Processor("survey", "whitening").fit(x, sv)
    b = P.Processor("survey", "whitening").fit(x[perm], sv[perm])
    check("row order plays no part", close(a.means["A"], b.means["A"])
          and close(a.whitener, b.whitener, 1e-9))
    # whitening against Ledoit-Wolf done here, on the survey-centred pool
    xc = x - np.where((sv == "A")[:, None], x[sv == "A"].mean(0),
                      x[sv == "B"].mean(0))
    lw, vals, vecs = lw_reference(xc)
    want = (vecs / np.sqrt(vals)) @ vecs.T
    check("whitener = shrunk covariance ^ -1/2", close(a.whitener, want, 1e-9))
    check("it whitens the shrunk covariance", close(
        a.whitener @ lw.covariance_ @ a.whitener, np.eye(6), 1e-9))
    check("shrinkage recorded", a.shrinkage == float(lw.shrinkage_)
          and 0 < a.shrinkage < 1)
    t = rng.normal(size=(7, 6))
    tsv = np.array(list("ABABABA"))
    tc = t - np.stack([a.means[s] for s in tsv])
    check("transform by hand", close(a.transform(t, tsv),
                                     P.l2((tc - lw.location_) @ want), 1e-6))
    pca = np.diag(1 / np.sqrt(vals)) @ vecs.T
    zca_out = P.l2((tc - lw.location_) @ a.whitener)
    pca_out = P.l2((tc - lw.location_) @ pca.T)
    check("ZCA and PCA whitening give the same cosines",
          close(zca_out @ zca_out.T, pca_out @ pca_out.T, 1e-9)
          and not close(zca_out, pca_out, 1e-3))
    g = P.Processor("none", "whitening").fit(x, sv)
    lw2, v2, e2 = lw_reference(x)
    w2 = (e2 / np.sqrt(v2)) @ e2.T
    check("whitening without centring: the pool's mean, then shrunk ^ -1/2",
          close(g.location, x.mean(0)) and close(g.whitener, w2, 1e-9))
    check("its transform by hand", close(g.transform(t, tsv),
                                         P.l2((t - x.mean(0)) @ w2), 1e-6))
    check("float32 out, deterministic", a.transform(t, tsv).dtype == np.float32
          and np.array_equal(a.transform(t, tsv), a.transform(t, tsv)))
    check("unknown survey refused", raises(
        lambda: a.transform(t[:1], np.array(["Z"])), P.ProcessingError))
    check("unfitted refused", raises(
        lambda: P.Processor("survey", "none").transform(t, tsv),
        P.ProcessingError))
    check("bad options refused", raises(lambda: P.Processor("deployment", "none"),
                                        P.ProcessingError)
          and raises(lambda: P.Processor("none", "pca"), P.ProcessingError))
    check("pool and survey of different lengths refused", raises(
        lambda: P.Processor("survey", "none").fit(x, sv[:5]), P.ProcessingError))


# ---------------------------------------------------------- 5 text side
def test_text_side():
    print("5 text side")
    a = np.array([[3.0, 4.0]], np.float32)
    b = np.array([[0.0, 5.0]], np.float32)
    check("view-averaged final, L2", close(P.text_side([a, b]),
                                           P.l2(np.array([[0.3, 0.9]]))))
    check("unit length", close(np.linalg.norm(P.text_side([a, b]), axis=1), [1]))


# ---------------------------------------------------------------- 6 pool
def write_gz(path, header, rows):
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def test_pool(tmp):
    print("6 pool")
    rec = os.path.join(tmp, "records_crops.csv.gz")
    spl = os.path.join(tmp, "split_crops.csv.gz")
    recs = [  # key, source, group, stratum, species_id, name, genus, public_id
        ["o1", "ozfish", "A001", "A", "111", "Sp one", "Gen", "u1"],
        ["o2", "ozfish", "B002", "B", "", "", "Gen", "u2"],         # genus only
        ["o3", "ozfish", "A003", "A", "111", "Sp one", "Gen", "u3"],  # train
        ["f1", "fathomnet", "g9", "inst", "111", "Sp one", "Gen", "u4"],
        ["o4", "ozfish", "G004", "G", "222", "Sp two", "Gen", "u5"],
    ]
    part = {"o1": "validation", "o2": "validation", "o3": "train",
            "f1": "validation", "o4": "validation"}
    write_gz(rec, RECORD_COLUMNS, recs)
    write_gz(spl, SPLIT_COLUMNS, [[k, "fathomnet" if k == "f1" else "ozfish",
                                   part[k], "g", "0", part[k], "p"] for k in part])
    keys, sv = P.partition_pool(rec, spl, "validation")
    check("every crop of the partition at any rank, OzFish only, in order",
          keys == ["o1", "o2", "o4"] and sv == ["A", "B", "G"])
    check("training partition", P.partition_pool(rec, spl, "train")
          == (["o3"], ["A"]))
    write_gz(rec, RECORD_COLUMNS, recs + [["o5", "ozfish", "A005", "", "111",
                                           "Sp one", "Gen", "u6"]])
    write_gz(spl, SPLIT_COLUMNS, [[k, "ozfish", "validation", "g", "0",
                                   "validation", "p"]
                                  for k in ["o1", "o2", "o3", "o4", "o5"]])
    check("no survey refused", raises(
        lambda: P.partition_pool(rec, spl, "validation"), P.ProcessingError,
        "o5"))
    write_gz(rec, RECORD_COLUMNS, recs)
    write_gz(spl, SPLIT_COLUMNS, [[k, "ozfish", "validation", "g", "0",
                                   "validation", "p"] for k in ["o1", "o2"]])
    check("no partition refused", raises(
        lambda: P.partition_pool(rec, spl, "validation"), P.ProcessingError,
        "no partition"))
    write_gz(spl, SPLIT_COLUMNS, [[k, "ozfish", "train", "g", "0", "train", "p"]
                                  for k in ["o1", "o2", "o3", "o4"]])
    check("empty partition refused", raises(
        lambda: P.partition_pool(rec, spl, "test"), P.ProcessingError))


# ---------------------------------------------------------- 7 end to end
def test_end_to_end():
    print("7 end to end")
    rng = np.random.default_rng(1)
    species = P.l2(rng.normal(size=(3, 8)))
    offset = {"A": 3 * rng.normal(size=8), "B": 3 * rng.normal(size=8)}
    # each survey holds each species equally often, so its mean is the
    # species mean plus its offset, and centring removes the offset exactly
    rows, sv, sp = [], [], []
    for s in ("A", "B"):
        for j in range(3):
            for _ in range(4):
                rows.append(species[j] + offset[s])
                sv.append(s)
                sp.append(j)
    pool = np.array(rows)
    sv = np.array(sv)
    pc = P.Processor("survey", "none").fit(pool, sv)
    out = pc.transform(pool, sv)
    same = [(i, j) for i in range(len(sp)) for j in range(len(sp))
            if sp[i] == sp[j] and sv[i] != sv[j]]
    check("centring removes planted survey offsets (same species, cos 1)",
          all(abs(out[i] @ out[j] - 1) < 1e-5 for i, j in same))
    raw = P.Processor("none", "none").fit(pool, sv).transform(pool, sv)
    check("without centring they remain (cos < 0.99)",
          all(raw[i] @ raw[j] < 0.99 for i, j in same))


def main():
    tmp = tempfile.mkdtemp(prefix="search_proc_")
    try:
        test_reading(tmp)
        test_options()
        test_views()
        test_processing()
        test_text_side()
        test_pool(tmp)
        test_end_to_end()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{'ALL PASS' if not FAILS else f'{len(FAILS)} FAILED: {FAILS}'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
