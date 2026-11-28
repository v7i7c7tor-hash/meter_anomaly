"""Whole-series neural sequence model (CNN + BiGRU), building-grouped 5-fold.

Each (building, meter) series is a [8784, C] tensor; the network outputs one
logit per hour. Same folds as the run-level GBMs (cache npz `fold_row`).
Inputs are the unsupervised features of features.py (no label statistics), so
there is no target leakage. Early stopping uses the validation BCE, like the GBMs.
Outputs are averaged within constant runs and saved as run-level predictions
(`nn*_oof_run.npy`, `nn*_test_run.npy`) so evaluate_research.py can blend them.
Test predictions = mean of the 5 fold models.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from train import best_f1

T = 8784
CH = ["lr_norm", "is_zero", "run_len", "lseg_len", "low", "glow", "s_zero", "s_flat", "s_lr_std", "smt_zero",
      "smt_long", "smt_flat", "smt_dev", "smt_lrn", "st_zero", "st_long", "st_flat", "st_dev", "air_temperature",
      "dew_temperature", "t_168_rel", "t_720_rel", "tprof_lr_n", "res_exp", "res_exp168", "dev_prof_h", "dev_m",
      "e_zero", "e_lrn", "b_ozero", "s_tcorr", "s_zero_warm", "s_zero_cold", "bwz720", "fwz720", "z_from_start",
      "z_to_end", "gap_p", "gap_n", "hour", "dow", "doy", "run_bw720", "run_fw720", "run_jump_b", "run_jump_a"]
LOG = {"run_len", "lseg_len", "z_from_start", "z_to_end", "gap_p", "gap_n"}


def build(path, cols, mu=None, sd=None, label=False):
    ks = ["building_id", "meter", "site_id", "timestamp"]
    d = pl.read_parquet(path, columns=ks + cols + (["anomaly"] if label else []))
    h = ((d["timestamp"].to_numpy().astype("datetime64[h]") - np.datetime64("2016-01-01T00")).astype(int))
    key = d["building_id"].to_numpy() * 10 + d["meter"].to_numpy()
    uk, sid = np.unique(key, return_inverse=True)
    F = np.stack([d[c].to_numpy().astype(np.float32) for c in cols], axis=1)
    for i, c in enumerate(cols):
        if c in LOG:
            F[:, i] = np.log1p(np.maximum(F[:, i], 0))
    if mu is None:
        mu, sd = np.nanmean(F, axis=0), np.nanstd(F, axis=0) + 1e-6
    F = np.clip((F - mu) / sd, -6, 6)
    F = np.nan_to_num(F, nan=0.).astype(np.float32)
    S = len(uk)
    meter = d["meter"].to_numpy()
    site = d["site_id"].to_numpy()
    sites = np.arange(16)
    static = np.concatenate([np.eye(4, dtype=np.float32)[meter], (site[:, None] == sites[None]).astype(np.float32)], 1)
    X = np.zeros((S, T, F.shape[1] + static.shape[1] + 1), np.float32)
    X[sid, h, :F.shape[1]] = F
    X[sid, h, F.shape[1]:-1] = static
    X[sid, h, -1] = 1.  # present flag
    ridx = np.full((S, T), -1, np.int64)
    ridx[sid, h] = np.arange(len(d))
    Y = np.zeros((S, T), np.float32)
    if label:
        Y[sid, h] = d["anomaly"].to_numpy()
    bld = np.zeros(S, np.int64)
    bld[sid] = d["building_id"].to_numpy()
    return X, Y, ridx, bld, mu, sd, len(d)


class Net(nn.Module):
    def __init__(s, C, H=64, G=96, drop=.2):
        super().__init__()
        s.drop = nn.Dropout(.1)
        s.inp = nn.Sequential(nn.Conv1d(C, H, 1), nn.GELU())
        s.c1 = nn.Sequential(nn.Conv1d(H, H, 5, padding=2), nn.GELU(), nn.Conv1d(H, H, 5, padding=4, dilation=2), nn.GELU())
        s.down = nn.Conv1d(H, 2 * H, 8, stride=8)
        s.gru = nn.GRU(2 * H, G, num_layers=2, batch_first=True, bidirectional=True, dropout=drop)
        s.up = nn.Linear(2 * G, H)
        s.head = nn.Sequential(nn.Conv1d(2 * H, H, 5, padding=2), nn.GELU(), nn.Conv1d(H, 1, 1))

    def forward(s, x):
        h0 = s.inp(s.drop(x).transpose(1, 2))
        h1 = s.c1(h0) + h0
        g, _ = s.gru(s.down(h1).transpose(1, 2))
        u = s.up(g).transpose(1, 2).repeat_interleave(8, dim=2)
        return s.head(torch.cat([h1, u], 1)).squeeze(1)


def predict(model, X, dev, bs=8):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + bs]).to(dev))).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=Path("cache"))
    ap.add_argument("--out", type=Path, default=Path("outputs/research42"))
    ap.add_argument("--tag", default="nn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--crop", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(args.cache / "runs_min2_f5_s42.npz")
    fold_row, sel_tr, sel_te, run_tr, run_te = z["fold_row"], z["sel_tr"], z["sel_te"], z["run_tr"], z["run_te"]
    Xtr, Ytr, Rtr, Btr, mu, sd, ntr = build(args.cache / "feat_train.parquet", CH, label=True)
    Xte, _, Rte, _, _, _, nte = build(args.cache / "feat_test.parquet", CH, mu, sd)
    C = Xtr.shape[2]
    sfold = np.array([fold_row[Rtr[i][Rtr[i] >= 0][0]] for i in range(len(Xtr))])
    print("series", len(Xtr), len(Xte), "channels", C, "device", dev, flush=True)
    oof = np.full(ntr, np.nan, np.float32)
    test = np.zeros(nte, np.float32)
    info = {}
    for k in args.folds:
        torch.manual_seed(args.seed * 100 + k)
        rng = np.random.default_rng(args.seed * 100 + k)
        tri, vai = np.where(sfold != k)[0], np.where(sfold == k)[0]
        model = Net(C, args.hidden).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * int(np.ceil(len(tri) / 8)))
        Xv, Yv = torch.from_numpy(Xtr[vai]).to(dev), torch.from_numpy(Ytr[vai]).to(dev)
        Pv = torch.from_numpy(Xtr[vai][:, :, -1]).to(dev)
        best, best_state, bad = 1e9, None, 0
        for ep in range(args.epochs):
            model.train()
            perm = rng.permutation(tri)
            for i in range(0, len(perm), 8):
                b = perm[i:i + 8]
                st = rng.integers(0, T - args.crop + 1, size=len(b))
                xb = np.stack([Xtr[j, s:s + args.crop] for j, s in zip(b, st)])
                yb = np.stack([Ytr[j, s:s + args.crop] for j, s in zip(b, st)])
                xb, yb = torch.from_numpy(xb).to(dev), torch.from_numpy(yb).to(dev)
                m = xb[:, :, -1]
                loss = (nn.functional.binary_cross_entropy_with_logits(model(xb), yb, reduction="none") * m).sum() / m.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                opt.step()
                sched.step()
            if ep % 2 == 1 or ep == args.epochs - 1:
                model.eval()
                with torch.no_grad():
                    vl = sum((nn.functional.binary_cross_entropy_with_logits(model(Xv[i:i + 8]), Yv[i:i + 8], reduction="none") * Pv[i:i + 8]).sum().item()
                             for i in range(0, len(vai), 8)) / Pv.sum().item()
                if vl < best:
                    best, bad = vl, 0
                    best_state = {n: v.detach().clone() for n, v in model.state_dict().items()}
                else:
                    bad += 1
                if bad >= args.patience:
                    break
        model.load_state_dict(best_state)
        pv = predict(model, Xtr[vai], dev)
        r = Rtr[vai]
        oof[r[r >= 0]] = pv[r >= 0]
        pt = predict(model, Xte, dev)
        test[Rte[Rte >= 0]] += pt[Rte >= 0] / 5
        yv = Ytr[vai][r >= 0]
        f1, th = best_f1(yv.astype(np.int8), pv[r >= 0])
        info[k] = dict(val_bce=best, f1=float(f1), epochs=ep + 1)
        print(f"fold {k}: val_bce={best:.4f} F1(best-th)={f1:.4f} stopped@{ep + 1}", flush=True)
        del model, Xv, Yv
        torch.cuda.empty_cache()
    if len(args.folds) == 5:
        y = z["y"]
        f1, th = best_f1(y, oof)
        print(f"row-level OOF F1={f1:.5f} th={th:.3f}", flush=True)
        # run-level mean predictions for evaluate_research.py
        cnt = np.bincount(run_tr)
        np.save(args.out / f"{args.tag}_oof_run.npy", (np.bincount(run_tr, weights=oof) / cnt)[sel_tr].astype(np.float32))
        np.save(args.out / f"{args.tag}_test_run.npy",
                (np.bincount(run_te, weights=test) / np.bincount(run_te))[sel_te].astype(np.float32))
        np.save(args.out / f"{args.tag}_oof_row.npy", oof)
        np.save(args.out / f"{args.tag}_test_row.npy", test)
        (args.out / f"{args.tag}_cv.json").write_text(json.dumps(dict(
            fold_seed=42, f1_row=float(f1), threshold=float(th), folds=info, args={k: str(v) for k, v in vars(args).items()}), indent=2))


if __name__ == "__main__":
    main()
