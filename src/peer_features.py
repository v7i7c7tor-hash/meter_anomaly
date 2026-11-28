"""Fold-local nearest-series label transfer, excluding the query building.

Neighbour distances use label-free monthly zero fractions and normalized
load profiles. This is kernel/nearest-neighbour regression, not full graph
label propagation. Train and held-out profiles never contribute labels
unless their building is in the current training fold.
"""
from pathlib import Path

import numpy as np
import polars as pl
from scipy.spatial.distance import cdist


class PeerEncoder:
    def __init__(self, cache, train_bids, test_bids, train_meters, test_meters):
        tables = []
        key = ["building_id", "meter"]
        for part in ("train", "test"):
            f = pl.read_parquet(Path(cache) / f"feat_{part}.parquet",
                                columns=key + ["month", "is_zero", "lr_norm", "s_zero", "s_tcorr", "s_nuniq"])
            agg = [pl.col(c).first() for c in ("s_zero", "s_tcorr", "s_nuniq")]
            for m in range(1, 13):
                mask = pl.col("month") == m
                agg += [pl.col("is_zero").filter(mask).mean().alias(f"z{m}"),
                        pl.col("lr_norm").filter(mask).median().alias(f"level{m}")]
            tables.append(f.group_by(key).agg(agg))
        profiles = pl.concat(tables).sort(key)
        self.buildings = profiles["building_id"].to_numpy()
        self.meters = profiles["meter"].to_numpy()
        self.x = profiles.drop(key).to_numpy().astype(float)
        mapping = {(int(b), int(m)): i for i, (b, m) in enumerate(zip(self.buildings, self.meters))}
        self.tr = np.array([mapping[int(b), int(m)] for b, m in zip(train_bids, train_meters)])
        self.te = np.array([mapping[int(b), int(m)] for b, m in zip(test_bids, test_meters)])

    def transform(self, y, weight, zero, fit):
        count = len(self.x)
        train_series = np.unique(self.tr[fit])
        # Feature scaling is learned on training buildings only.
        fit_x = self.x[train_series]
        med = np.nanmedian(fit_x, axis=0)
        med = np.nan_to_num(med)
        x = np.where(np.isfinite(self.x), self.x, med)
        scale = np.nanstd(fit_x, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > .05), scale, 1.)
        x = np.clip((x - med) / scale, -5, 5)
        dist = cdist(x, x[train_series]) / np.sqrt(x.shape[1])
        invalid = ((self.buildings[:, None] == self.buildings[train_series][None, :]) |
                   (self.meters[:, None] != self.meters[train_series][None, :]))
        dist[invalid] = np.inf
        out, names = [], []
        for label_type in (0, 1):
            use = fit & (zero == label_type)
            sums = np.bincount(self.tr[use], weights=y[use] * weight[use], minlength=count)
            mass = np.bincount(self.tr[use], weights=weight[use], minlength=count)
            target = (sums + .5) / (mass + 1.)
            dd = dist.copy()
            dd[:, mass[train_series] == 0] = np.inf
            order = np.argsort(dd, axis=1, kind="stable")
            for k in (3, 10, 30):
                near = order[:, :k]
                distance = np.take_along_axis(dd, near, axis=1)
                w = 1 / (distance + .25)
                den = w.sum(axis=1)
                value = np.divide((w * target[train_series[near]]).sum(axis=1), den,
                                  out=np.full(count, .1), where=den > 0)
                out += [value, np.log1p(den)]
                names += [f"peer_z{label_type}_k{k}", f"peer_z{label_type}_k{k}_support"]
        out = np.array(out, dtype=np.float32).T
        return out[self.tr], out[self.te], names
