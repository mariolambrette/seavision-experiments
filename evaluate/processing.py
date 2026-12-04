"""Embedding processing for the v3 search (schedule WP25; project doc
"WP25 config decisions", decision 3; experiments/v3_search/spec.yaml
`processing`).

One configuration's image vectors are built in this order:

  L2-normalise each stored vector -> average the views the configuration
  uses (mirror and/or the four geometries, equal weights) -> centring ->
  whitening -> L2

  centring   none, or per survey: subtract each OzFish survey's mean vector,
             computed over every OzFish crop of that survey in the partition
             being scored (labels unused; species outside the fixed set and
             crops labelled only to genus included)
  whitening  none, or Ledoit-Wolf shrinkage of the covariance of the same
             crops (after centring; the pool's mean is subtracted either way),
             symmetric (ZCA) inverse square root

Statistics are computed in float64; vectors handed on are float32. Text
scores never see centring or whitening: `text_side` gives the view-averaged,
L2-normalised `final` vector (decision 3d).
"""
from __future__ import annotations

import numpy as np

from evaluate.draws import RECORD_COLUMNS, SPLIT_COLUMNS, _csv_rows

GEOMETRY_AVERAGE = ("letterbox", "distort", "square_m00", "square_m10")
CENTRING = ("none", "survey")
SCALING = ("none", "whitening")


class ProcessingError(Exception):
    pass


def l2(x):
    x = np.asarray(x)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def option_folders(geometry, enhancement, tta, geometries):
    """The (geometry, option folder) pairs one configuration reads.

    geometry     one of the backbone's geometries, or "average" (the four of
                 GEOMETRY_AVERAGE, never native)
    enhancement  "none" or "clahe"
    tta          "none" (the original view) or "mirror" (original and mirror)
    geometries   the backbone's geometries (extraction spec)
    """
    if enhancement not in ("none", "clahe"):
        raise ProcessingError(f"enhancement {enhancement!r}")
    if tta not in ("none", "mirror"):
        raise ProcessingError(f"tta {tta!r}")
    if geometry == "average":
        geos = list(GEOMETRY_AVERAGE)
        missing = [g for g in geos if g not in geometries]
        if missing:
            raise ProcessingError(f"average needs {missing}")
    elif geometry in geometries:
        geos = [geometry]
    else:
        raise ProcessingError(f"geometry {geometry!r} not in {geometries}")
    views = ["orig", "mirror"] if tta == "mirror" else ["orig"]
    return [(g, f"{enhancement}-{v}") for g in geos for v in views]


def average_views(arrays):
    """Each view L2-normalised, then the equal-weight mean (float32)."""
    if not arrays:
        raise ProcessingError("no views")
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ProcessingError("views differ in shape")
    acc = np.zeros(shape, np.float64)
    for a in arrays:
        acc += l2(np.asarray(a, np.float64))
    return (acc / len(arrays)).astype(np.float32)


def text_side(final_views):
    """The image vector text scores use: the `final` readout's views
    averaged, L2-normalised, never centred or whitened (decision 3d)."""
    return l2(average_views(final_views)).astype(np.float32)


class Processor:
    """Centring and whitening fitted on one partition's crops."""

    def __init__(self, centring, scaling):
        if centring not in CENTRING:
            raise ProcessingError(f"centring {centring!r}")
        if scaling not in SCALING:
            raise ProcessingError(f"scaling {scaling!r}")
        self.centring, self.scaling = centring, scaling
        self.means = None          # {survey: mean} (float64)
        self.location = None       # pool mean after centring (float64)
        self.whitener = None       # [d, d] (float64)
        self.shrinkage = None

    def fit(self, pool, survey):
        """pool: [n, d] view-averaged vectors of every crop of the partition;
        survey: n survey labels. No species labels are taken."""
        x = np.asarray(pool, np.float64)
        survey = np.asarray(survey)
        if x.ndim != 2 or len(survey) != len(x) or len(x) < 2:
            raise ProcessingError("pool and survey do not match")
        self.surveys = sorted(set(survey.tolist()))
        if self.centring == "survey":
            self.means = {s: x[survey == s].mean(0) for s in self.surveys}
            x = x - self._mean_rows(survey)
        if self.scaling == "whitening":
            from sklearn.covariance import LedoitWolf
            lw = LedoitWolf(assume_centered=False).fit(x)
            self.location = lw.location_
            self.shrinkage = float(lw.shrinkage_)
            vals, vecs = np.linalg.eigh(lw.covariance_)
            if vals.min() <= 0:
                raise ProcessingError("shrunk covariance not positive definite")
            self.whitener = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        return self

    def _mean_rows(self, survey):
        unknown = sorted(set(survey.tolist()) - set(self.means))
        if unknown:
            raise ProcessingError(f"surveys {unknown} not in the pool")
        order = sorted(self.means)
        pos = {s: i for i, s in enumerate(order)}
        table = np.stack([self.means[s] for s in order])
        return table[np.fromiter((pos[s] for s in survey.tolist()), np.int64,
                                 count=len(survey))]

    def transform(self, x, survey):
        """Centred and whitened as fitted, then L2 (float32)."""
        x = np.asarray(x, np.float64)
        survey = np.asarray(survey)
        if len(survey) != len(x):
            raise ProcessingError("vectors and survey do not match")
        if self.centring == "survey":
            if self.means is None:
                raise ProcessingError("not fitted")
            x = x - self._mean_rows(survey)
        if self.scaling == "whitening":
            if self.whitener is None:
                raise ProcessingError("not fitted")
            x = (x - self.location) @ self.whitener
        return l2(x).astype(np.float32)


def partition_pool(records_path, split_path, partition, source="ozfish"):
    """Every crops-set record of `source` in `partition`, at any rank.

    -> (keys, surveys), in the record list's order. The survey is the record
    list's stratum. Refuses a record with no partition or no stratum."""
    part = {}
    for key, src, _split, _grp, _h, p, _pub in _csv_rows(split_path,
                                                         SPLIT_COLUMNS):
        if src == source:
            part[key] = p
    keys, surveys = [], []
    for key, src, _grp, stratum, _sp, _spn, _gen, _pub in _csv_rows(
            records_path, RECORD_COLUMNS):
        if src != source:
            continue
        if key not in part:
            raise ProcessingError(f"{key}: no partition")
        if part[key] != partition:
            continue
        if not stratum:
            raise ProcessingError(f"{key}: no survey (stratum)")
        keys.append(key)
        surveys.append(stratum)
    if not keys:
        raise ProcessingError(f"no {source} crops in {partition}")
    return keys, surveys
