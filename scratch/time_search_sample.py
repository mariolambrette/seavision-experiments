"""
time_search_sample.py -- a timed sample for the backbone optimisation method.

Measures what the method document currently estimates, so the numbers in
Procedure steps 4, 5 and 7 can be replaced with measured ones:

  A  Scoring: seconds per fit for every classifier setting in the search grid
     (23 settings), at each k, by both routes (direct and down the tree),
     plus the embedding-processing options. From these: seconds per
     configuration (5 k values x 10 draws) and the GPU-hours for the search.
  B  Extraction (optional, --extract): images per second for ViT models of
     each backbone's size, and CPU throughput for resize + CLAHE, so the
     32 passes per backbone can be costed.

Standalone: no repo code, no real data. It builds synthetic embeddings of the
real shape (crops, dimension, species, surveys), so the timings reflect the
cost of the maths, not the accuracy. Recall numbers it prints are meaningless.
If you pass --emb/--labels (a .npy of embeddings and a .npy of integer species
labels) it times on those instead.

Writes everything to a new temporary folder (printed at the start and end):
  fits.csv         one row per (rule, setting, route, k): seconds per fit
  configs.csv      one row per (rule, setting, route): seconds per configuration
  extract.csv      models' images/s and preprocessing crops/s (with --extract)
  summary.txt      the numbers to put in the method document

Usage (PowerShell, conda env seavision-experiments):
  python time_search_sample.py                      # scoring only, ~30-60 min
  python time_search_sample.py --extract            # + extraction throughput
  python time_search_sample.py --quick              # 2-minute smoke test

Needs: torch (CUDA), numpy, scikit-learn. Optional: timm (--extract),
opencv-python (CLAHE timing).
"""

import argparse
import csv
import math
import os
import platform
import tempfile
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- settings
K_VALUES = [1, 5, 20, 50, 100]
N_DRAWS = 10                    # draws per configuration in the real search
TRIALS_PER_BACKBONE = 500
N_BACKBONES = 8
N_TEXT_BACKBONES = 4            # image-text backbones that get text rules
N_GPUS = 2

# The classifier grid in the method document (23 settings; 17 without text)
GRID = (
    [("nearest_prototype", {})]
    + [("soft_knn", {"temperature": t}) for t in (0.02, 0.05, 0.1)]
    + [("shrinkage_lda", {})]
    + [("linear_probe", {"weight_decay": w}) for w in (1e-4, 1e-3, 1e-2)]
    + [("mlp", {"width": h, "weight_decay": w})
       for h in (256, 1024) for w in (1e-4, 1e-3, 1e-2)]
    + [("label_propagation", {"n_neighbours": n}) for n in (10, 20, 50)]
    + [("zero_shot_text", {"text_form": f}) for f in ("scientific", "common", "taxonomy")]
    + [("text_blend", {"weight": w}) for w in (0.25, 0.5, 0.75)]
)
TEXT_RULES = {"zero_shot_text", "text_blend"}
PROCESSING = [("none", "none"), ("survey", "none"),
              ("none", "shrinkage_whitening"), ("survey", "shrinkage_whitening")]


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def timed(fn, dev, reps):
    """Median wall time of fn() over reps runs, after one warm-up run."""
    fn()
    sync(dev)
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        sync(dev)
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


# ---------------------------------------------------------------- data
def synthetic(n_species, n_queries, dim, n_surveys, seed=0):
    """Clustered unit vectors: one centre per species, crops scattered round it,
    plus a per-survey offset. Shape is what matters for timing."""
    g = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(n_species, dim, generator=g), dim=1)
    survey_shift = 0.3 * F.normalize(torch.randn(n_surveys, dim, generator=g), dim=1)
    n_ref = 100 * n_species
    lab_ref = torch.arange(n_species).repeat_interleave(100)
    lab_q = torch.randint(0, n_species, (n_queries,), generator=g)
    sv_ref = torch.randint(0, n_surveys, (n_ref,), generator=g)
    sv_q = torch.randint(0, n_surveys, (n_queries,), generator=g)

    def make(lab, sv):
        x = centres[lab] + survey_shift[sv] + 0.8 * torch.randn(len(lab), dim, generator=g) / math.sqrt(dim) * 8
        return F.normalize(x, dim=1)
    return make(lab_ref, sv_ref), lab_ref, sv_ref, make(lab_q, sv_q), lab_q, sv_q


def from_files(emb_path, lab_path, n_queries, seed=0):
    x = torch.from_numpy(np.load(emb_path)).float()
    y = torch.from_numpy(np.load(lab_path)).long()
    _, y = torch.unique(y, return_inverse=True)
    g = torch.Generator().manual_seed(seed)
    ref_idx, q_idx = [], []
    for c in torch.unique(y):
        idx = torch.nonzero(y == c).flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        if len(idx) < 110:
            continue
        ref_idx.append(idx[:100])
        q_idx.append(idx[100:])
    ref_idx = torch.cat(ref_idx)
    q_idx = torch.cat(q_idx)[:n_queries]
    keep = torch.unique(y[ref_idx], return_inverse=True)[1]
    remap = {int(a): int(b) for a, b in zip(y[ref_idx], keep)}
    lab_ref = keep
    lab_q = torch.tensor([remap.get(int(v), -1) for v in y[q_idx]])
    ok = lab_q >= 0
    q_idx, lab_q = q_idx[ok], lab_q[ok]
    sv = torch.zeros(len(y), dtype=torch.long)   # no survey ids in this mode
    return (F.normalize(x[ref_idx], dim=1), lab_ref, sv[ref_idx],
            F.normalize(x[q_idx], dim=1), lab_q, sv[q_idx])


def taxonomy(n_species, seed=0):
    """Synthetic tree: about 3 species per genus, 2 genera per family,
    3 families per order. Returns parent arrays per level."""
    rng = np.random.default_rng(seed)
    genus = np.arange(n_species) // 3
    family = genus // 2
    order = family // 3
    rng.shuffle(order)          # irrelevant to timing, keeps it unsorted
    return {"genus": torch.tensor(genus), "family": torch.tensor(family),
            "order": torch.tensor(order)}


# ---------------------------------------------------------------- processing
def process(xr, xq, svr, svq, centring, scaling):
    if centring == "survey":
        for s in torch.unique(torch.cat([svr, svq])):
            pool = torch.cat([xr[svr == s], xq[svq == s]])
            mu = pool.mean(0, keepdim=True)
            xr[svr == s] -= mu
            xq[svq == s] -= mu
    if scaling == "shrinkage_whitening":
        mu = xr.mean(0, keepdim=True)
        xc = xr - mu
        cov = xc.T @ xc / max(1, len(xr) - 1)
        lam = 0.1
        cov = (1 - lam) * cov + lam * torch.eye(cov.shape[0], device=cov.device) * cov.diagonal().mean()
        evals, evecs = torch.linalg.eigh(cov)
        W = evecs @ torch.diag(evals.clamp_min(1e-6).rsqrt()) @ evecs.T
        xr = (xr - mu) @ W
        xq = (xq - mu) @ W
    return F.normalize(xr, dim=1), F.normalize(xq, dim=1)


# ---------------------------------------------------------------- classifiers
# Each takes (refs, ref_labels, queries, n_classes, setting, text) and returns
# predicted labels for the queries. Implementations are plain and standard;
# the aim is a realistic cost, not a tuned pipeline.

def prototypes(xr, yr, C):
    P = torch.zeros(C, xr.shape[1], device=xr.device).index_add_(0, yr, xr)
    return F.normalize(P, dim=1)


def nearest_prototype(xr, yr, xq, C, s, text):
    return (xq @ prototypes(xr, yr, C).T).argmax(1)


def soft_knn(xr, yr, xq, C, s, text, chunk=8192):
    out = []
    onehot = F.one_hot(yr, C).float()
    for i in range(0, len(xq), chunk):
        w = torch.softmax((xq[i:i + chunk] @ xr.T) / s["temperature"], dim=1)
        out.append((w @ onehot).argmax(1))
    return torch.cat(out)


def shrinkage_lda(xr, yr, xq, C, s, text):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    if len(xr) <= C:            # needs more than one example per class
        return None
    m = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    m.fit(xr.cpu().numpy(), yr.cpu().numpy())
    return torch.from_numpy(m.predict(xq.cpu().numpy())).to(xq.device)


def _logreg(xr, yr, C, wd, max_iter=100):
    W = torch.zeros(xr.shape[1], C, device=xr.device, requires_grad=True)
    b = torch.zeros(C, device=xr.device, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(xr @ W + b, yr) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()


def linear_probe(xr, yr, xq, C, s, text):
    W, b = _logreg(xr, yr, C, s["weight_decay"])
    return (xq @ W + b).argmax(1)


def mlp(xr, yr, xq, C, s, text, steps=300):
    W, b = _logreg(xr, yr, C, s["weight_decay"])
    d, h = xr.shape[1], s["width"]
    net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(),
                              torch.nn.Dropout(0.1), torch.nn.Linear(h, C)).to(xr.device)
    torch.nn.init.zeros_(net[-1].weight)
    torch.nn.init.zeros_(net[-1].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=s["weight_decay"])
    net.train()
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(xr @ W + b + net(xr), yr).backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return (xq @ W + b + net(xq)).argmax(1)


def label_propagation(xr, yr, xq, C, s, text, alpha=0.99, iters=20, chunk=4096):
    X = torch.cat([xr, xq])
    n, kn = len(X), s["n_neighbours"]
    rows, cols, vals = [], [], []
    for i in range(0, n, chunk):
        sim = X[i:i + chunk] @ X.T
        sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])] = -1
        v, j = sim.topk(kn, dim=1)
        rows.append(torch.arange(i, i + sim.shape[0], device=X.device).repeat_interleave(kn))
        cols.append(j.flatten())
        vals.append(v.clamp_min(0).flatten() ** 3)
    r, c, v = torch.cat(rows), torch.cat(cols), torch.cat(vals)
    Wm = torch.sparse_coo_tensor(torch.stack([torch.cat([r, c]), torch.cat([c, r])]),
                                 torch.cat([v, v]), (n, n)).coalesce()
    deg = torch.sparse.sum(Wm, 1).to_dense().clamp_min(1e-8)
    dinv = deg.rsqrt()
    idx = Wm.indices()
    S = torch.sparse_coo_tensor(idx, Wm.values() * dinv[idx[0]] * dinv[idx[1]], (n, n))
    Y = torch.zeros(n, C, device=X.device)
    Y[torch.arange(len(xr)), yr] = 1
    Fm = Y.clone()
    for _ in range(iters):
        Fm = alpha * torch.sparse.mm(S, Fm) + (1 - alpha) * Y
    return Fm[len(xr):].argmax(1)


def zero_shot_text(xr, yr, xq, C, s, text):
    return (xq @ text.T).argmax(1)


def text_blend(xr, yr, xq, C, s, text):
    # blended into nearest prototype here; the real "best rule" may cost more
    logits = (1 - s["weight"]) * (xq @ prototypes(xr, yr, C).T) + s["weight"] * (xq @ text.T)
    return logits.argmax(1)


RULES = {f.__name__: f for f in (nearest_prototype, soft_knn, shrinkage_lda, linear_probe,
                                 mlp, label_propagation, zero_shot_text, text_blend)}


def tree_route(rule, xr, yr, xq, C, s, text, tax):
    """order -> family -> genus -> species, one classifier per internal node.
    Same rule and setting at every node."""
    levels = ["order", "family", "genus"]
    # node membership of each species at each level
    sp_level = {lv: tax[lv].to(xr.device) for lv in levels}
    pred = torch.full((len(xq),), -1, device=xq.device, dtype=torch.long)
    # level 1: order over all queries
    lab = sp_level["order"][yr]
    u, lab_i = torch.unique(lab, return_inverse=True)
    if len(u) == 1:
        cur = u[0].repeat(len(xq))
    else:
        p = RULES[rule](xr, lab_i, xq, len(u), s, _text_for(text, sp_level["order"], u))
        cur = u[p] if p is not None else u[0].repeat(len(xq))
    cur_level = "order"
    for lv in ["family", "genus", "species"]:
        new = torch.zeros_like(cur)
        for node in torch.unique(cur):
            qm = cur == node
            sp_in = torch.nonzero(sp_level[cur_level] == node).flatten()
            rm = torch.isin(yr, sp_in)
            child = yr[rm] if lv == "species" else sp_level[lv][yr[rm]]
            u, ci = torch.unique(child, return_inverse=True)
            if len(u) == 1:
                new[qm] = u[0]
                continue
            tsub = _text_for(text, sp_level[lv] if lv != "species" else None, u)
            p = RULES[rule](xr[rm], ci, xq[qm], len(u), s, tsub)
            new[qm] = u[p] if p is not None else u[0]
        cur, cur_level = new, lv
    return cur


def _text_for(text, level_of_species, nodes):
    if text is None:
        return None
    if level_of_species is None:
        return text[nodes]
    # mean text embedding of each node's species (stands in for the node's name)
    return F.normalize(torch.stack([text[level_of_species == n].mean(0) for n in nodes]), dim=1)


# ---------------------------------------------------------------- extraction
def time_extraction(dev, out_dir, dtype, batch):
    rows = []
    try:
        import timm
    except ImportError:
        print("  timm not installed: skipping model throughput")
        timm = None
    # random-weight stand-ins of the right size; no weights are downloaded
    proxies = [
        ("Bio-DINO (~ViT-B)", "vit_base_patch16_224", 224),
        ("ViT-L/14 at 224 (BioCLIP 2, CLIP, DINOv2)", "vit_large_patch14_clip_224", 224),
        ("ViT-L/16 at 224 (DINOv3 L)", "vit_large_patch16_224", 224),
        ("SO400M at 256 (SigLIP 2, 256 tokens)", "vit_so400m_patch16_siglip_256", 256),
        ("ViT-H/14 at 224 (BioCLIP 2.5 Huge)", "vit_huge_patch14_clip_224", 224),
        ("ViT-H/16 at 224 (DINOv3 H+, approx.)", "vit_huge_patch16_gap_448", 224),
    ]
    if timm is not None:
        for label, name, size in proxies:
            try:
                m = timm.create_model(name, pretrained=False, num_classes=0, img_size=size).to(dev).eval()
            except Exception as e:  # model name not in this timm version
                print(f"  {label}: skipped ({e.__class__.__name__})")
                continue
            x = torch.randn(batch, 3, size, size, device=dev)
            amp = dev.type == "cuda" and dtype != "fp32"
            adt = torch.bfloat16 if dtype == "bf16" else torch.float16

            def run():
                with torch.no_grad(), torch.autocast(dev.type, dtype=adt, enabled=amp):
                    m(x)
            t = timed(run, dev, reps=5)
            ips = batch / t
            rows.append({"what": label, "timm_model": name, "input": size, "batch": batch,
                         "per_second": round(ips, 1)})
            print(f"  {label:45s} {ips:8.0f} images/s")
            del m, x
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    try:
        import cv2
        rng = np.random.default_rng(0)
        crops = [rng.integers(0, 255, (int(h), int(w), 3), dtype=np.uint8)
                 for h, w in rng.integers(40, 200, (400, 2))]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        def prep(with_clahe):
            for c in crops:
                if with_clahe:
                    lab = cv2.cvtColor(c, cv2.COLOR_RGB2LAB)
                    lab[..., 0] = clahe.apply(lab[..., 0])
                    c = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
                cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC)
        for with_clahe in (False, True):
            t0 = time.perf_counter()
            prep(with_clahe)
            cps = len(crops) / (time.perf_counter() - t0)
            label = "CPU resize" + (" + CLAHE" if with_clahe else "") + " (one core)"
            rows.append({"what": label, "timm_model": "", "input": 224, "batch": 1,
                         "per_second": round(cps, 1)})
            print(f"  {label:45s} {cps:8.0f} crops/s")
    except ImportError:
        print("  opencv not installed: skipping CLAHE timing")
    with open(os.path.join(out_dir, "extract.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["what", "timm_model", "input", "batch", "per_second"])
        w.writeheader()
        w.writerows(rows)
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-species", type=int, default=60,
                    help="species in the fixed set (enough crops for k = 100)")
    ap.add_argument("--n-queries", type=int, default=24000, help="query crops per draw")
    ap.add_argument("--dim", type=int, default=1024, help="embedding dimension")
    ap.add_argument("--n-surveys", type=int, default=4)
    ap.add_argument("--emb", help="optional .npy of real embeddings (N x dim)")
    ap.add_argument("--labels", help="optional .npy of species labels (N)")
    ap.add_argument("--reps", type=int, default=2, help="timed repeats per fit (median taken)")
    ap.add_argument("--extract", action="store_true", help="also time extraction throughput")
    ap.add_argument("--extract-crops", type=int, default=48000,
                    help="crops per pass for the extraction estimate (OzFish val + test)")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--quick", action="store_true", help="tiny sizes, for a smoke test")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", help="output folder (default: a new temp folder)")
    a = ap.parse_args()
    if a.quick:
        a.n_species, a.n_queries, a.reps, a.batch = 12, 1500, 1, 8

    out_dir = a.out or tempfile.mkdtemp(prefix="seavision_timing_")
    os.makedirs(out_dir, exist_ok=True)
    dev = torch.device(a.device)
    print(f"Writing to {out_dir}")
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU only"
    print(f"Device: {gpu}; torch {torch.__version__}")
    if dev.type != "cuda":
        print("WARNING: no GPU, so these timings will not match the real search.")

    # data
    if a.emb and a.labels:
        xr, yr, svr, xq, yq, svq = from_files(a.emb, a.labels, a.n_queries)
        source = f"real embeddings ({a.emb})"
    else:
        xr, yr, svr, xq, yq, svq = synthetic(a.n_species, a.n_queries, a.dim, a.n_surveys)
        source = "synthetic embeddings"
    C = int(yr.max()) + 1
    xr, yr, svr, xq, yq, svq = (t.to(dev) for t in (xr, yr, svr, xq, yq, svq))
    text = F.normalize(torch.randn(C, xr.shape[1], device=dev), dim=1)
    tax = taxonomy(C)
    print(f"Data: {source}; {C} species, {len(xq)} queries, dim {xr.shape[1]}")

    # nested reference sets for one draw: the first k of each species' 100
    order = torch.argsort(yr, stable=True)
    xr, yr, svr = xr[order], yr[order], svr[order]
    pos = torch.arange(len(yr), device=dev) - torch.searchsorted(yr, yr)
    refs = {k: pos < k for k in K_VALUES}

    # A0 processing cost (per fit)
    print("\nA0  Embedding processing (seconds per fit, at k = 100)")
    proc_rows, proc_cost = [], {}
    m = refs[100]
    for cen, sca in PROCESSING:
        t = timed(lambda: process(xr[m].clone(), xq.clone(), svr[m], svq, cen, sca), dev, a.reps)
        proc_cost[(cen, sca)] = t
        print(f"  centring={cen:7s} scaling={sca:20s} {t:7.3f} s")
    mean_proc = float(np.mean(list(proc_cost.values())))

    # A1 classifier fits
    print("\nA1  Classifier fits (seconds per fit)")
    fit_rows = []
    t_start = time.perf_counter()
    tree_cache = {}   # tree-route cost barely depends on the setting: time one per rule
    for rule, s in GRID:
        for route in ("direct", "tree"):
            per_k = {}
            ckey = (rule, s.get("width"))
            if route == "tree" and ckey in tree_cache:
                per_k = dict(tree_cache[ckey])
                for k, t in per_k.items():
                    if t is not None:
                        fit_rows.append({"rule": rule, "setting": ";".join(f"{kk}={vv}" for kk, vv in s.items()),
                                         "route": route, "k": k, "seconds_per_fit": round(t, 4)})
                print(f"  {rule:18s} {str(s):38s} {route:6s} (as first setting of this rule)")
                continue
            for k in K_VALUES:
                mk = refs[k]
                a_r, a_y = xr[mk], yr[mk]
                if rule == "shrinkage_lda" and k == 1:
                    per_k[k] = None
                    continue
                if route == "direct":
                    fn = lambda: RULES[rule](a_r, a_y, xq, C, s, text)
                else:
                    fn = lambda: tree_route(rule, a_r, a_y, xq, C, s, text, tax)
                with torch.no_grad() if rule not in ("linear_probe", "mlp", "text_blend") else torch.enable_grad():
                    t = timed(fn, dev, a.reps)
                per_k[k] = t
                fit_rows.append({"rule": rule, "setting": ";".join(f"{kk}={vv}" for kk, vv in s.items()),
                                 "route": route, "k": k, "seconds_per_fit": round(t, 4)})
            if route == "tree":
                tree_cache[ckey] = per_k
            print(f"  {rule:18s} {str(s):38s} {route:6s} " +
                  " ".join(f"k{k}={v:6.3f}" if v is not None else f"k{k}=   n/a" for k, v in per_k.items()))
    print(f"  (A1 took {time.perf_counter() - t_start:.0f} s)")

    with open(os.path.join(out_dir, "fits.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule", "setting", "route", "k", "seconds_per_fit"])
        w.writeheader()
        w.writerows(fit_rows)

    # per configuration = sum over k of (fit + processing) x 10 draws
    configs = {}
    for r in fit_rows:
        key = (r["rule"], r["setting"], r["route"])
        configs[key] = configs.get(key, 0.0) + (r["seconds_per_fit"] + mean_proc) * N_DRAWS
    with open(os.path.join(out_dir, "configs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "setting", "route", "seconds_per_configuration"])
        for (rule, s, route), v in sorted(configs.items()):
            w.writerow([rule, s, route, round(v, 2)])

    all_cfg = list(configs.values())
    no_text = [v for (rule, _, _), v in configs.items() if rule not in TEXT_RULES]
    mean_all, mean_nt = float(np.mean(all_cfg)), float(np.mean(no_text))
    mean_cfg = (N_TEXT_BACKBONES * mean_all + (N_BACKBONES - N_TEXT_BACKBONES) * mean_nt) / N_BACKBONES

    # search size, as in the method document
    image_opts, readouts_kept, proc_opts, routes = 30, 3, 4, 2
    n_cfg = (N_TEXT_BACKBONES * image_opts * readouts_kept * proc_opts * 23 * routes
             + (N_BACKBONES - N_TEXT_BACKBONES) * image_opts * readouts_kept * proc_opts * 17 * routes)
    exhaustive_h = n_cfg * mean_cfg / 3600
    search_h = N_BACKBONES * TRIALS_PER_BACKBONE * mean_cfg / 3600

    lines = [
        f"Timed sample, {datetime.now():%Y-%m-%d %H:%M}",
        f"Device: {gpu}; {platform.platform()}; torch {torch.__version__}",
        f"Data: {source}; {C} species, {len(xq)} queries per draw, dim {xr.shape[1]}",
        "",
        "Scoring (Procedure steps 4-5)",
        f"  Mean seconds per configuration (5 k x {N_DRAWS} draws, both routes, all settings): "
        f"{mean_cfg:.1f} s",
        f"    image-text backbones {mean_all:.1f} s; others {mean_nt:.1f} s",
        f"    fastest {min(all_cfg):.1f} s, slowest {max(all_cfg):.1f} s (see configs.csv)",
        f"  Processing adds {mean_proc:.3f} s per fit on average",
        f"  Exhaustive search: {n_cfg:,} configurations -> {exhaustive_h:,.0f} GPU-hours, "
        f"{exhaustive_h / N_GPUS / 24:.1f} days on {N_GPUS} GPUs",
        f"  Bayesian search: {TRIALS_PER_BACKBONE} trials x {N_BACKBONES} backbones -> "
        f"{search_h:.1f} GPU-hours, {search_h / N_GPUS:.1f} hours on {N_GPUS} GPUs",
    ]

    if a.extract:
        print("\nB   Extraction throughput")
        ex = time_extraction(dev, out_dir, a.dtype, a.batch)
        model_rows = [r for r in ex if r["timm_model"]]
        if model_rows:
            passes = 32
            total_s = sum(passes * a.extract_crops / r["per_second"]
                          for r in model_rows[:N_BACKBONES])
            # map six proxies onto eight backbones: the ViT-L/14 proxy covers three
            l14 = next((r for r in model_rows if "patch14_clip_224" in r["timm_model"]), None)
            if l14:
                total_s += 2 * passes * a.extract_crops / l14["per_second"]
            gb = (N_BACKBONES * passes * readouts_kept * a.extract_crops * a.dim * 2) / 1e9
            lines += [
                "",
                "Extraction (Procedure step 7, part 1)",
                f"  GPU forward passes only, {passes} passes x {a.extract_crops:,} crops x 8 backbones: "
                f"{total_s / 3600:.1f} GPU-hours",
                "  Excludes reading and decoding images; compare with real WP9 extraction logs.",
                f"  Embeddings stored (3 readouts, float16, dim {a.dim}): about {gb:.0f} GB",
            ]
            cpu = [r for r in ex if not r["timm_model"]]
            for r in cpu:
                lines.append(f"  {r['what']}: {r['per_second']:.0f} crops/s")

    lines += ["", "Notes",
              "  Timings use synthetic data unless --emb/--labels were given; accuracy is meaningless.",
              "  Classifier code here is a plain stand-in for the real pipeline; treat as +/- 2x.",
              f"  Files: {out_dir}"]
    summary = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    print("\n" + summary)


if __name__ == "__main__":
    main()
