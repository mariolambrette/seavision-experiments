"""Classifiers. Every rule returns a score matrix [queries, species];
everything about taxonomic levels happens afterwards, in metrics.py, from
that matrix.

WP8 (below, unchanged): nearest prototype by cosine and a linear probe.
v3 (schedule WP25; the section "v3 rules" further down): the search's rules.

Nearest prototype (the primary rule): features L2-normalised, a species'
prototype is the normalised mean of its normalised references, score =
cosine. At k = 1 the prototype is the single reference.

Linear probe (the decision-rule stability check, plan section 5.4: "must be
implemented properly"): multinomial logistic regression on L2-normalised
features, initialised from the prototypes, L2 penalty fixed in advance (not
tuned on the queries), full-batch L-BFGS. It answers one question in WP8 --
does the readout ranking survive a change of decision rule -- so it is run at
k = 5 and 20 only (at k = 1 it collapses to the prototype).
"""
from __future__ import annotations

import numpy as np
import torch

PROBE_L2 = 1e-3          # fixed before any score was seen
PROBE_SCALE = 10.0       # logit scale for the prototype initialisation
PROBE_ITERS = 100


def _t(x, dev):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32,
                           device=dev)


def normalise(x):
    return x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)


def prototypes(ref, ref_y, n_classes):
    """ref [n, d] (normalised), ref_y [n] ints -> [n_classes, d] normalised"""
    p = torch.zeros(n_classes, ref.shape[1], device=ref.device)
    p.index_add_(0, ref_y, ref)
    return normalise(p)


def prototype_scores(ref, ref_y, query, n_classes, dev):
    r, q = normalise(_t(ref, dev)), normalise(_t(query, dev))
    y = torch.as_tensor(ref_y, device=dev)
    return (q @ prototypes(r, y, n_classes).T).cpu().numpy()


def probe_scores(ref, ref_y, query, n_classes, dev):
    r, q = normalise(_t(ref, dev)), normalise(_t(query, dev))
    y = torch.as_tensor(ref_y, device=dev)
    w = (PROBE_SCALE * prototypes(r, y, n_classes)).clone().requires_grad_()
    b = torch.zeros(n_classes, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=PROBE_ITERS,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(r @ w.T + b, y) + \
            PROBE_L2 * (w * w).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    with torch.no_grad():
        return (q @ w.T + b).cpu().numpy()


# =============================================================== v3 rules
# Schedule WP25; project doc "WP25 config decisions", decision 4;
# experiments/v3_search/spec.yaml `rules`, `blend`, `seeds`, `determinism`.
#
# Inputs are processed vectors (evaluate/processing.py: L2-normalised last).
# Labels are class indices 0 .. C-1, the classes in ascending AphiaID order
# (the caller's job), so "lowest index" below is "lowest AphiaID". Torch
# arithmetic is float32 on the given device; scikit-learn's LDA is float64 on
# the CPU. Every rule returns a numpy score matrix [queries, C], higher
# better; `probabilities` turns a rule's scores into probabilities for the
# blend, and `ranked` orders the classes with the spec's tie rule.

import hashlib
import os

RULES = ("prototype", "lda", "probe", "mlp", "knn", "labelprop", "zeroshot")


class ClassifyError(Exception):
    pass


def deterministic():
    """Deterministic algorithms, TF32 off (spec `determinism`). Call once per
    process, before any CUDA work: cuBLAS reads its workspace setting when
    CUDA starts."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.fp32_precision = "ieee"
    torch.backends.cudnn.benchmark = False


def _f32(x, dev):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32,
                           device=dev)


def _labels(y, C):
    """Check labels; -> (int64 array, counts per class)."""
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0 or not np.issubdtype(y.dtype, np.integer):
        raise ClassifyError("labels must be a non-empty 1-d integer array")
    if y.min() < 0 or y.max() >= C:
        raise ClassifyError(f"labels outside 0..{C - 1}")
    counts = np.bincount(y, minlength=C)
    if (counts == 0).any():
        raise ClassifyError(f"classes without references: "
                            f"{np.flatnonzero(counts == 0).tolist()}")
    return y.astype(np.int64), counts


def _onehot(y, C, dev, dtype=torch.float32):
    """[n, C] one-hot (matrix products instead of scatter or index_add,
    which have no deterministic CUDA version)."""
    eye = torch.eye(C, dtype=dtype, device=dev)
    return eye[torch.as_tensor(y, dtype=torch.int64, device=dev)]


def nearest_prototype(ref, y, query, C, dev="cpu"):
    """Minus the squared Euclidean distance from each query to each class
    mean (spec rules.prototype; SimpleShot, BioCLIP's few-shot code, Snell
    et al. 2017). Not WP8's rule (cosine to the re-normalised mean)."""
    y, counts = _labels(y, C)
    R, Q = _f32(ref, dev), _f32(query, dev)
    M = (_onehot(y, C, dev).T @ R) / _f32(counts, dev)[:, None]
    d2 = ((Q * Q).sum(1, keepdim=True) - 2.0 * (Q @ M.T)
          + (M * M).sum(1)[None, :])
    return (-d2).cpu().numpy()


def shrinkage_lda(ref, y, query, C, dev="cpu", priors=None):
    """scikit-learn's LinearDiscriminantAnalysis, lsqr, Ledoit-Wolf
    shrinkage, equal priors (spec rules.lda); decision function out. With one
    reference per class there is no within-class spread: nearest prototype
    (decision 4a). `priors` (the tree route's node priors, decision 9b) are
    passed to scikit-learn explicitly; None is equal priors, as before."""
    y, counts = _labels(y, C)
    if (counts == 1).all():
        return nearest_prototype(ref, y, query, C, dev)
    if (counts < 2).any():
        raise ClassifyError("LDA needs one reference per class throughout, "
                            "or at least two per class")
    if priors is None:
        priors = np.full(C, 1.0 / C)
    priors = np.asarray(priors, np.float64)
    if priors.shape != (C,) or (priors <= 0).any() or \
            abs(priors.sum() - 1) > 1e-12:
        raise ClassifyError("priors must be C positive numbers summing to 1")
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto",
                                     priors=priors)
    lda.fit(np.asarray(ref, np.float64), y)
    s = lda.decision_function(np.asarray(query, np.float64))
    if s.ndim == 1:                      # two classes: log-odds of class 1
        s = np.stack([np.zeros_like(s), s], 1)
    return s


def probe_fit(ref, y, C, penalty, dev="cpu", max_iter=1000, tol=1e-4):
    """Multinomial logistic regression in scikit-learn's form (spec
    rules.probe): minimises mean cross-entropy + ||W||^2 / (2 * penalty * n)
    (scikit-learn 1.9.1's scaled objective; the intercept unpenalised), by
    full-batch L-BFGS from zero, stopping when max |gradient| <= tol, after
    max_iter iterations, or when the loss stops changing (torch's
    tolerance_change, 1e-9). -> (W [d, C], b [C]) torch float32."""
    y, _ = _labels(y, C)
    R = _f32(ref, dev)
    Y = _onehot(y, C, dev)
    n, d = R.shape
    lam = 1.0 / (penalty * n)
    W = torch.zeros(d, C, device=dev, requires_grad=True)
    b = torch.zeros(C, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter,
                            tolerance_grad=tol, history_size=10,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logp = torch.log_softmax(R @ W + b, 1)
        loss = -(Y * logp).sum() / n + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    return W.detach(), b.detach()


def linear_probe(ref, y, query, C, penalty, dev="cpu"):
    """Logits of the probe at one penalty (C = 0.1, 1, 10)."""
    W, b = probe_fit(ref, y, C, penalty, dev)
    return (_f32(query, dev) @ W + b).cpu().numpy()


def mlp_seed(seed, job, draw, k, node=None):
    """The MLP's seed (spec seeds.mlp): the first 8 bytes of
    sha256('{seed}|mlp|{job}|{draw}|{k}'), big-endian. The same for every
    configuration at a given draw and k (decision 4d). On the tree route the
    node is appended, sha256('{seed}|mlp|{job}|{draw}|{k}|{node}') (spec
    search_space.tree_route.mlp_seed; decision 9c); without a node the
    direct route's seed is unchanged."""
    text = f"{seed}|mlp|{job}|{draw}|{k}" + ("" if node is None
                                             else f"|{node}")
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _mlp_train(ref, y, C, probe, width, alpha, seed, dev="cpu",
               dtype=torch.float32, *, init=None, next_perm=None,
               probe_term=True, zero_start=True, max_passes=200, lr=1e-3,
               beta1=0.9, beta2=0.999, eps=1e-8, tol=1e-4,
               n_iter_no_change=10):
    """Train the network added to the probe. -> (params, passes).

    scikit-learn MLPClassifier's training, reproduced (1.9.1): Glorot-uniform
    first layer and intercept; minibatches of min(200, n) over an order
    reshuffled each pass (the new order is the old one permuted); Adam as
    scikit-learn writes it (epsilon outside the bias correction, unlike
    torch.optim.Adam); per batch, mean cross-entropy + alpha/2 * ||W||^2 /
    batch size, weights only; a pass's loss is the batch losses (with
    scikit-learn's clipped probabilities) weighted by batch size; stop after
    max_passes, or once the loss has failed to fall by tol for more than
    n_iter_no_change passes. Randomness from one CPU generator seeded with
    `seed` (identical on any device): first-layer weights, then intercept,
    then one permutation per pass.

    `init`, `next_perm`, `probe_term=False` and `zero_start=False` exist for
    the tests (reproducing MLPClassifier); the search uses the defaults."""
    y, _ = _labels(y, C)
    R = torch.as_tensor(np.ascontiguousarray(ref), dtype=dtype, device=dev)
    Y = _onehot(y, C, dev, dtype)
    n, d = R.shape
    if probe_term:
        Wp, bp = probe
        base = R @ Wp.to(dtype) + bp.to(dtype)
    else:
        base = torch.zeros(n, C, dtype=dtype, device=dev)
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)

    def uniform(shape, bound):
        return (torch.rand(shape, generator=g, dtype=torch.float64) * 2 - 1
                ) * bound

    if init is not None:
        P = [torch.as_tensor(init[k], dtype=dtype, device=dev).clone()
             for k in ("W1", "b1", "W2", "b2")]
    else:
        b1 = float(np.sqrt(6.0 / (d + width)))
        P = [uniform((d, width), b1), uniform((width,), b1)]
        if zero_start:
            P += [torch.zeros(width, C, dtype=torch.float64),
                  torch.zeros(C, dtype=torch.float64)]
        else:
            b2 = float(np.sqrt(6.0 / (width + C)))
            P += [uniform((width, C), b2), uniform((C,), b2)]
        P = [p.to(dtype=dtype, device=dev) for p in P]
    m = [torch.zeros_like(p) for p in P]
    v = [torch.zeros_like(p) for p in P]
    batch = min(200, n)
    clip = float(torch.finfo(dtype).eps)
    order = torch.arange(n, device=dev)
    best, count, t, passes = float("inf"), 0, 0, 0
    for _ in range(max_passes):
        perm = (torch.as_tensor(next_perm(n), dtype=torch.int64)
                if next_perm else torch.randperm(n, generator=g))
        order = order[perm.to(dev)]
        acc = torch.zeros((), dtype=torch.float64, device=dev)
        for start in range(0, n, batch):
            idx = order[start:start + batch]
            nb = len(idx)
            for p in P:
                p.requires_grad_(True)
            W1, c1, W2, c2 = P
            with torch.enable_grad():
                out = base[idx] + torch.relu(R[idx] @ W1 + c1) @ W2 + c2
                pen = 0.5 * alpha * ((W1 * W1).sum() + (W2 * W2).sum()) / nb
                loss = -(Y[idx] * torch.log_softmax(out, 1)).sum() / nb + pen
                grads = torch.autograd.grad(loss, P)
            with torch.no_grad():
                prob = torch.softmax(out, 1).clamp(clip, 1 - clip)
                shown = -(Y[idx] * torch.log(prob)).sum() / nb + pen
                acc += shown.to(torch.float64) * nb
                t += 1
                step = lr * np.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)
                for i, gr in enumerate(grads):
                    m[i] = beta1 * m[i] + (1 - beta1) * gr
                    v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                    P[i] = P[i].detach() - step * m[i] / (v[i].sqrt() + eps)
        passes += 1
        pass_loss = float(acc / n)
        if pass_loss > best - tol:
            count += 1
        else:
            count = 0
        if pass_loss < best:
            best = pass_loss
        if count > n_iter_no_change:
            break
    return [p.detach() for p in P], passes


def mlp_on_probe(ref, y, query, C, probe, width_fraction, alpha, seed,
                 dev="cpu"):
    """Logits of the probe (C = 1, fitted and fixed) plus a one-hidden-layer
    ReLU network whose output layer starts at zero (spec rules.mlp; decision
    4b(ii)); width = width_fraction * d (d/4 or d)."""
    d = np.shape(ref)[1]
    width = d * width_fraction
    if width != int(width) or width < 1:
        raise ClassifyError(f"width {width_fraction} * {d} is not a whole "
                            "number")
    (W1, c1, W2, c2), _ = _mlp_train(ref, y, C, probe, int(width), alpha,
                                     seed, dev)
    Q = _f32(query, dev)
    Wp, bp = probe
    return (Q @ Wp + bp + torch.relu(Q @ W1 + c1) @ W2 + c2).cpu().numpy()


def soft_knn(ref, y, query, C, T, neighbours=20, dev="cpu"):
    """Weighted k-NN vote (spec rules.knn; Wu et al. 2018, as DINO): each
    query's `neighbours` most similar references by cosine vote for their
    class with weight exp(cos / T). Weights are computed as exp((cos -
    cos_max) / T) in float64, so T = 0.007 cannot overflow; every query's
    votes are scaled by the same factor, which changes no ranking and no
    normalised vote. Neighbours by a stable sort (equal cosines: lower
    reference index first)."""
    y, _ = _labels(y, C)
    R = normalise(_f32(ref, dev))
    Q = normalise(_f32(query, dev))
    m = min(neighbours, len(R))
    sim, idx = torch.sort(Q @ R.T, dim=1, descending=True, stable=True)
    sim, idx = sim[:, :m].double(), idx[:, :m]
    w = torch.exp((sim - sim[:, :1]) / T)
    votes = (w.unsqueeze(2) * _onehot(y, C, dev, torch.float64)[idx]).sum(1)
    return votes.cpu().numpy()


class LabelGraph:
    """The label-propagation graph over every crop of the partition scored
    (spec rules.labelprop; Iscen et al. 2019): each node linked to its K
    most similar other nodes by cosine (stable sort), weight max(cos, 0) **
    gamma; W + W^T; S = D^-1/2 W D^-1/2 (a node of degree 0 keeps a zero
    row). Built once per configuration: it does not depend on the draw.
    Dense: about 2 GB of float32 for the 23,452 validation crops."""

    def __init__(self, pool, K, gamma=3, dev="cpu", chunk=2048):
        X = normalise(_f32(pool, dev))
        n = len(X)
        if not 1 <= K < n:
            raise ClassifyError(f"K = {K} with {n} nodes")
        W = torch.zeros(n, n, device=dev)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            rows = torch.arange(s, e, device=dev)
            sim = X[s:e] @ X.T
            sim[rows - s, rows] = -float("inf")          # no self-links
            val, idx = torch.sort(sim, dim=1, descending=True, stable=True)
            W[s:e].scatter_(1, idx[:, :K], val[:, :K].clamp_min(0) ** gamma)
        W = W + W.T
        deg = W.sum(1)
        dinv = torch.where(deg > 0, deg.clamp_min(1e-30).rsqrt(),
                           torch.zeros_like(deg))
        self.S = dinv[:, None] * W * dinv[None, :]
        self.n, self.dev = n, dev

    def propagate(self, ref_nodes, y, query_nodes, C, alpha=0.99, iters=20):
        """Solve (I - alpha S) Z = Y by conjugate gradient, exactly `iters`
        iterations from Z = 0, every class column at once; Y one-hot on the
        reference nodes. -> Z on the query nodes [queries, C]."""
        y, _ = _labels(y, C)
        ref_nodes = np.asarray(ref_nodes, np.int64)
        query_nodes = np.asarray(query_nodes, np.int64)
        if len(set(ref_nodes.tolist())) != len(ref_nodes) or \
                len(ref_nodes) != len(y):
            raise ClassifyError("reference nodes must be distinct, one per "
                                "label")
        for a in (ref_nodes, query_nodes):
            if len(a) and (a.min() < 0 or a.max() >= self.n):
                raise ClassifyError("node index outside the graph")
        dev = self.dev
        Y = torch.zeros(self.n, C, device=dev)
        Y[torch.as_tensor(ref_nodes, device=dev)] = _onehot(y, C, dev)
        Z = torch.zeros_like(Y)
        r = Y.clone()
        p = r.clone()
        rs = (r * r).sum(0)
        for _ in range(iters):
            Ap = p - alpha * (self.S @ p)
            den = (p * Ap).sum(0)
            a = torch.where(den > 0, rs / den.clamp_min(1e-30),
                            torch.zeros_like(den))
            Z = Z + a * p
            r = r - a * Ap
            rs_new = (r * r).sum(0)
            beta = torch.where(rs > 0, rs_new / rs.clamp_min(1e-30),
                               torch.zeros_like(rs))
            p = r + beta * p
            rs = rs_new
        return Z[torch.as_tensor(query_nodes, device=dev)].cpu().numpy()


def zero_shot(query_final, text):
    """Cosine of each query's text-side vector (processing.text_side: the
    view-averaged `final` vector, never centred or whitened) to each class's
    text vector [C, d] (spec rules.zeroshot)."""
    q = np.asarray(query_final, np.float64)
    t = np.asarray(text, np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    return q @ t.T


def _softmax(x):
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _row_normalise(x):
    x = np.asarray(x, np.float64)
    s = x.sum(1, keepdims=True)
    return np.where(s > 0, x / np.where(s > 0, s, 1), 1.0 / x.shape[1])


def probabilities(rule, scores, scale=None):
    """A rule's scores as probabilities over the classes (spec
    blend.probabilities; decision 4c(iii)). `scale` is the backbone's own
    logit scale (exp of the checkpoint's logit_scale), needed by zeroshot
    and prototype."""
    s = np.asarray(scores, np.float64)
    if not np.isfinite(s).all():
        raise ClassifyError("scores not finite")
    if rule in ("zeroshot", "prototype") and scale is None:
        raise ClassifyError(f"{rule} probabilities need the logit scale")
    if rule == "zeroshot":
        return _softmax(scale * s)
    if rule == "prototype":            # scores are -d^2; d^2 = 2 - 2 cos
        return _softmax(0.5 * scale * s)
    if rule in ("lda", "probe", "mlp"):
        return _softmax(s)
    if rule == "knn":
        return _row_normalise(s)
    if rule == "labelprop":
        # the exact solution is non-negative; 20 CG iterations can leave
        # small negative values, which are clipped. All zero: uniform.
        return _row_normalise(np.clip(s, 0, None))
    raise ClassifyError(f"rule {rule!r}")


def blend(p_image, p_text, w):
    """(1 - w) * image probabilities + w * text probabilities: the weighted
    sum rule (Kittler et al. 1998; spec blend), w in [0, 1]."""
    if not 0 <= w <= 1:
        raise ClassifyError(f"blend weight {w}")
    a, b = np.asarray(p_image, np.float64), np.asarray(p_text, np.float64)
    if a.shape != b.shape:
        raise ClassifyError("image and text probabilities differ in shape")
    return (1 - w) * a + w * b


def ranked(scores, prototype_scores, top=None, neg_inf=False):
    """Classes in order for every query: highest score first; exact ties by
    the nearest-prototype score, then by the lowest class index (lowest
    AphiaID; spec rules.ties). -> int64 [queries, top or C].

    neg_inf=True (the tree route's summed log-probabilities, decision 9d)
    accepts minus infinity, a class excluded by a zero probability, ranked
    last with its ties broken in the same way; NaN and plus infinity are
    always refused."""
    s = np.asarray(scores)
    p = np.asarray(prototype_scores)
    if s.shape != p.shape or s.ndim != 2:
        raise ClassifyError("scores and prototype scores differ in shape")
    ok = np.isfinite(s) | (neg_inf & (s == -np.inf))
    if not (ok.all() and np.isfinite(p).all()):
        raise ClassifyError("scores not finite")
    idx = np.broadcast_to(np.arange(s.shape[1]), s.shape)
    order = np.lexsort((idx, -p, -s), axis=1)
    return order if top is None else order[:, :top]


def blend_ranked(p, winner_scores, prototype_scores, top=None):
    """Classes in order for every query by blended probability; exact ties
    by the winner's own score, then nearest prototype, then the lowest class
    index (spec blend.ties), so at weight 0 the order is the winner's even
    where its probabilities tie (label propagation's negatives are clipped).
    winner_scores may hold minus infinity (the tree route). -> int64
    [queries, top or C]."""
    p, s, q = (np.asarray(x, np.float64) for x in
               (p, winner_scores, prototype_scores))
    if p.ndim != 2 or p.shape != s.shape or p.shape != q.shape:
        raise ClassifyError("probabilities and scores differ in shape")
    if not (np.isfinite(p).all() and np.isfinite(q).all()) or \
            np.isnan(s).any() or (s == np.inf).any():
        raise ClassifyError("probabilities or scores not finite")
    idx = np.broadcast_to(np.arange(p.shape[1]), p.shape)
    order = np.lexsort((idx, -q, -s, -p), axis=1)
    return order if top is None else order[:, :top]


# ============================================================ v3 tree route
# Schedule WP25b; project doc "WP25 config decisions", decisions 9 and 10;
# experiments/v3_search/spec.yaml `search_space.tree_route`, `prototype_T`,
# `probabilities`.
#
# The tree is given as paths, one per class: the node ids below the route's
# root, one per route rank, the last the class's own node (order-level node,
# family, genus, species). Nothing here reads a file (evaluate/search.py
# builds the paths from WP16's tree, read through evaluate.taxonomy.load()).
# Every node with two or more children holding classes gets a classifier
# over those children; its references are all the references of the classes
# beneath each child, as they come (9b), and its priors are proportional to
# the classes beneath each child, so the priors multiply along every path to
# exactly 1/C (9b). A node with one such child fits nothing: its factor is 1
# (9d). A class's score is the sum of the log-probabilities along its path,
# the logarithm of the product of 9a, so no small product rounds to zero.


def log_softmax(x):
    """Row-wise log-softmax in float64."""
    x = np.asarray(x, np.float64)
    m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))


def prototype_log_probabilities(neg_d2, T, prior=None):
    """Nearest prototype's log-probabilities (spec probabilities.prototype;
    decision 10): log softmax(-d^2 / 2T + log prior), from the scores of
    nearest_prototype (-d^2). The prototypical-network softmax (Snell et al.
    2017) at temperature T; with `prior` (a node's priors, 9b) LDA's
    discriminant with an identity covariance (Hastie, Tibshirani and
    Friedman 2009, eq. 4.10)."""
    if not (isinstance(T, float) and T > 0):
        raise ClassifyError(f"temperature {T!r}")
    z = np.asarray(neg_d2, np.float64) / (2.0 * T)
    if prior is not None:
        prior = np.asarray(prior, np.float64)
        if prior.shape != (z.shape[1],) or (prior <= 0).any():
            raise ClassifyError("prior must be one positive number per class")
        z = z + np.log(prior)[None, :]
    return log_softmax(z)


def vote_log_probabilities(votes):
    """log(votes / their total) (soft k-NN's normalised votes, spec
    probabilities.knn); a class with no vote is minus infinity."""
    v = np.asarray(votes, np.float64)
    s = v.sum(1, keepdims=True)
    if not np.isfinite(v).all() or (v < 0).any() or (s <= 0).any():
        raise ClassifyError("votes must be finite, non-negative, some > 0")
    with np.errstate(divide="ignore"):
        return np.log(v / s)


def node_log_probabilities(name, rule, ref, y, query, C, prior, k, seed,
                           dev="cpu", knn_neighbours=20, mlp_probe_C=1.0,
                           lda_k1_T=0.07):
    """One node's log P(child | node, query) [queries, C] (decision 9c): the
    configuration's rule and settings over the node's C children.

      prototype  prototype_log_probabilities at the configuration's T, with
                 the node's priors (9b, 10a)
      lda        scikit-learn's shrinkage LDA with the node's priors passed
                 explicitly, its log posterior; at k = 1 nearest prototype
                 with the priors at T = lda_k1_T (spec lda_at_k1: 0.07)
      probe      log-softmax of the probe at the configuration's C
      mlp        log-softmax of the MLP on a probe at C = mlp_probe_C, seeded
                 with `seed` (the node's: mlp_seed(..., node))
      knn        log of the normalised votes of min(knn_neighbours, n)
                 neighbours (spec knn_neighbours: min_20_n)

    Probe, MLP and k-NN carry the priors through the reference counts (9b).
    Label propagation and zero-shot have no tree route (9c)."""
    if name == "prototype":
        return prototype_log_probabilities(
            nearest_prototype(ref, y, query, C, dev), rule["T"], prior)
    if name == "lda":
        if k == 1:
            return prototype_log_probabilities(
                nearest_prototype(ref, y, query, C, dev), lda_k1_T, prior)
        return log_softmax(shrinkage_lda(ref, y, query, C, dev, prior))
    if name == "probe":
        return log_softmax(linear_probe(ref, y, query, C, rule["C"], dev))
    if name == "mlp":
        probe = probe_fit(ref, y, C, mlp_probe_C, dev)
        return log_softmax(mlp_on_probe(ref, y, query, C, probe,
                                        rule["width_fraction"],
                                        rule["alpha"], seed, dev))
    if name == "knn":
        return vote_log_probabilities(soft_knn(ref, y, query, C, rule["T"],
                                               knn_neighbours, dev))
    raise ClassifyError(f"rule {name!r} has no tree route")


class RouteTree:
    """The tree route's structure over C classes (decision 9).

    paths[c]: class c's node ids below `root`, one per route rank, the last
    its own node; classes are 0 .. C-1 (ascending AphiaID). The paths must
    form a tree: every node with one parent (so, as the root is never inside
    a path, at one depth), every class its own leaf. Children of a node are
    ordered by the lowest class beneath them, so nothing depends on the
    order of a dictionary.

      children[node]  its children holding classes
      beneath[node]   the classes beneath it (ascending)
      child_of[node]  int [C]: the index of the child each class sits
                      beneath, -1 for classes not beneath the node
      choice          the nodes with two or more children (a classifier
                      each), breadth first; one_child the rest (factor 1)
    """

    def __init__(self, paths, root):
        paths = [tuple(p) for p in paths]
        if not paths or len({len(p) for p in paths}) != 1 or not paths[0]:
            raise ClassifyError("paths must be non-empty and of one length")
        self.C, self.depth, self.root = len(paths), len(paths[0]), root
        self.paths = paths
        parent, level = {}, {}
        for p in paths:
            for i, node in enumerate(p):
                up = p[i - 1] if i else root
                if node == root or parent.setdefault(node, up) != up:
                    raise ClassifyError(f"{node!r}: not a tree")
                level.setdefault(node, i)
        if len({p[-1] for p in paths}) != self.C:
            raise ClassifyError("two classes share a leaf")
        beneath = {root: list(range(self.C))}
        for c, p in enumerate(paths):
            for node in p:
                beneath.setdefault(node, []).append(c)
        self.beneath = beneath
        self.children = {}
        for node in [root] + sorted(level, key=lambda n: (level[n],
                                                          beneath[n][0])):
            if level.get(node, -1) == self.depth - 1:
                continue                                   # a leaf
            i = level.get(node, -1) + 1
            kids = sorted({p[i] for p in paths if (i == 0 or p[i - 1]
                                                   == node)},
                          key=lambda n: beneath[n][0])
            self.children[node] = kids
        self.child_of = {}
        for node, kids in self.children.items():
            a = np.full(self.C, -1, np.int64)
            for j, kid in enumerate(kids):
                a[beneath[kid]] = j
            self.child_of[node] = a
        self.choice = [n for n, kids in self.children.items()
                       if len(kids) > 1]
        self.one_child = [n for n, kids in self.children.items()
                          if len(kids) == 1]

    def prior(self, node):
        """The node's priors: classes beneath each child over the classes
        beneath the node (9b)."""
        n = np.array([len(self.beneath[k]) for k in self.children[node]],
                     np.float64)
        return n / len(self.beneath[node])

    def taxa(self, depth):
        """The nodes at one depth (0 = the first route rank) as taxon
        indices: -> (int [C], node ids), ids ordered by lowest class."""
        names = []
        for p in self.paths:
            if p[depth] not in names:
                names.append(p[depth])
        pos = {n: i for i, n in enumerate(names)}
        return np.array([pos[p[depth]] for p in self.paths]), names


def tree_log_scores(route, node_fn, ref, y, query):
    """Every class's summed log-probability along its path (decisions 9a,
    9d) -> float64 [queries, C]; minus infinity where a node gave a child
    probability zero (soft k-NN outside its neighbours).

    node_fn(node, ref, y, query, n_children, prior) -> log-probabilities
    [queries, n_children]; called once per node with a choice, with the
    references of the classes beneath the node (rows of `ref` in order) and
    their child indices. Each node's output must be normalised: its
    probabilities sum to 1 for every query."""
    y, _ = _labels(y, route.C)
    nq = len(query)
    total = np.zeros((nq, route.C))
    for node in route.choice:
        lab = route.child_of[node][y]
        m = lab >= 0
        n = len(route.children[node])
        lp = np.asarray(node_fn(node, ref[m], lab[m], query, n,
                                route.prior(node)), np.float64)
        if lp.shape != (nq, n) or np.isnan(lp).any() or \
                (lp == np.inf).any():
            raise ClassifyError(f"{node}: log-probabilities {lp.shape}")
        with np.errstate(divide="ignore", invalid="ignore"):
            norm = np.log(np.exp(lp).sum(1))
        if not np.allclose(norm, 0, atol=1e-9, rtol=0):
            raise ClassifyError(f"{node}: probabilities do not sum to 1")
        for j, kid in enumerate(route.children[node]):
            total[:, route.beneath[kid]] += lp[:, [j]]
    return total
