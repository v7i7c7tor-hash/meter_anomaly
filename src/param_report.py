"""Critique round 8, reporting part of src/param_audit.py. Parts: see PARTS at the end and each docstring."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

import subrun_rules as SR
from compare_context import Evaluator, counts, f1_counts
from critique6 import series_of_rows
from param_audit import CACHE, OUT, SEEDS, SPLITS, SWEEP
from train import best_f1

TH = np.float32(0.23868831253238024)


def public(_):
    """What does Public +0.00089 say about the 441 rows changed by rules B + C?"""
    te = pl.read_parquet(CACHE / "test.parquet", columns=["row_id", "building_id", "meter"])
    a = pl.read_csv("submissions/sub_r900c_mag.csv").rename({"anomaly": "a"})
    b = pl.read_csv("submissions/sub_r900c_bc_mag.csv").rename({"anomaly": "b"})
    x = te.join(a, on="row_id").join(b, on="row_id").filter(pl.col("a") != pl.col("b"))
    add, rem = int((x["b"] == 1).sum()), int((x["b"] == 0).sum())
    print(f"added {add} rows / {x.filter(pl.col('b') == 1)['building_id'].n_unique()} buildings, "
          f"removed {rem} rows / {x.filter(pl.col('b') == 0)['building_id'].n_unique()} buildings")
    f0, f1 = 0.94655, 0.94744
    for S in (278.9e3, 282e3, 285e3):
        tp = f0 * S / 2
        for q in (1., .5):
            for prec in (1., .95, .8):
                f = 2 * (tp + add * q * prec - rem * q * (1 - prec)) / (S + (add - rem) * q)
                print(f"S {S:,.0f} public share {q} precision {prec}: {f:.5f} ({f - f0:+.5f}; observed {f1 - f0:+.5f})")


def load(tag, split, seeds=SEEDS, test=False, folds=None):
    fold = np.load(OUT / f"te_s{split}.npz")["fold_sel"] if split != 42 else FOLD42["fold_sel"]
    o, t = np.zeros(len(fold)), []
    for s in seeds:
        for k in range(5):
            z = np.load(OUT / "parts" / f"{tag}_s{split}_ms{s}_k{k}.npz")
            o[fold == k] += z["oof"] / len(seeds)
            if test:
                t.append(z["test"])
    return (o, np.array(t)) if test else o


FOLD42 = {}


class Ctx:
    def __init__(self):
        self.ev = Evaluator(CACHE, Path("outputs/row42"))
        self.y, self.rule = self.ev.y, self.ev.setup("train")[2]
        FOLD42["fold_sel"], FOLD42["fold_row"] = self.ev.d["fold_sel"], self.ev.d["fold_row"]
        self.srow = series_of_rows()
        for k in ("Xb_tr", "Xb_te", "te_folds", "te_final", "te_test"):
            self.ev.d.pop(k, None)
        self._m = {}

    def masks(self, split):
        if split not in self._m:
            fold = FOLD42["fold_row"] if split == 42 else np.load(OUT / f"te_s{split}.npz")["fold_row"]
            self._m[split] = SR.masks_train(CACHE, self.y, fold)
        return self._m[split]

    def full(self, o, split, bc=True, row_w=.1, lseg=.15):
        ids, glow, rule, row = self.ev.setup("train")
        rk, sel = self.ev.d["run_tr"], self.ev.d["sel_tr"]
        allrun = np.full(int(rk.max()) + 1, np.nan)
        allrun[sel] = o
        v = allrun[rk]
        p = np.where(np.isfinite(v), (1 - row_w) * v + row_w * row, row)
        if lseg:
            mean = np.bincount(ids, weights=p) / np.bincount(ids)
            p = np.where(glow, (1 - lseg) * p + lseg * mean[ids], p)
        p[rule] = 1
        return SR.apply(p, *self.masks(split), rule) if bc else p

    def f1(self, p, th):
        return float(f1_counts(counts(self.y, p >= th, self.ev.bi).sum(axis=1)))

    def ap(self, p):
        r = ~self.rule
        return float(average_precision_score(self.y[r], p[r]))

    def band(self, p):
        """Mean F1 over thresholds .18-.32: what a threshold that is wrong by a little would score."""
        return float(np.mean([self.f1(p, t) for t in np.arange(.18, .321, .02)]))

    def audit(self, pa, ta, pb, tb):
        ev, y = self.ev, self.y
        a, b = pa >= ta, pb >= tb
        d = f1_counts(counts(y, b, ev.bi)[:, ev.draws].sum(axis=2)) - f1_counts(counts(y, a, ev.bi)[:, ev.draws].sum(axis=2))
        su, si = np.unique(self.srow, return_inverse=True)
        e = np.bincount(si, weights=(b != y).astype(float) - (a != y))
        w = np.abs(e[e != 0])
        top = np.argsort(e)[:2]
        return dict(ci=np.quantile(d, [.025, .975]).round(4).tolist(), net=int(e.sum()),
                    n_eff=round(float(w.sum() ** 2 / max((w ** 2).sum(), 1)), 1),
                    without_top2=int(e.sum() - e[top].sum()), top=[(int(su[i]), int(e[i])) for i in np.argsort(-np.abs(e))[:4]])


def post(_):
    """One-at-a-time post-processing parameters on splits 42 and 137 (existing OOF, B + C applied)."""
    C = Ctx()
    res = {}
    for split, path in ((42, "outputs/consistency42/oof_ms{}.npy"), (137, "outputs/consistency42/split137_ms{}.npy")):
        o = np.mean([np.load(path.format(s)) for s in SEEDS], axis=0).astype(float)
        for name, kw in [("base", {}), *[(f"row_w={w}", dict(row_w=w)) for w in (0., .05, .2, .3, .5)],
                         *[(f"lseg={w}", dict(lseg=w)) for w in (0., .3, .5, 1.)], ("no B/C", dict(bc=False))]:
            p = C.full(o, split, **kw)
            f, t = best_f1(C.y, p)
            res[f"{name}|{split}"] = dict(f1_fixed=C.f1(p, TH), f1_best=f, th=float(t), band=C.band(p), ap=C.ap(p))
            print(f"s{split} {name:10s} F1@.2387 {C.f1(p, TH):.5f} best {f:.5f} @ {t:.3f} band {C.band(p):.5f} resAP {C.ap(p):.5f}", flush=True)
    (OUT / "post.json").write_text(json.dumps(res, indent=1))


"""Pre-registered before any repeated-CV or sweep result (2026-11-22):
  sweep   a parameter value is "better" only if, on BOTH splits, residual AP and band F1 (mean F1 over thresholds
          .18-.32) do not drop and the mean best-threshold F1 gain >= 0.002; then rerun with seed 1 and gain audit.
  repeat  a threshold other than .2387 is adopted only if, on the mean-of-splits OOF, it gains >= 0.001 over .2387
          with series n_eff >= 10 and no regression without the two best series, AND the same direction holds on
          at least 4 of the 5 single splits.
          The 25-fold-model test average is adopted if the mean-of-splits OOF has residual AP and band F1 >= the mean
          of the single splits (variance reduction, no parameter chosen).
"""


def repeat(a):
    C = Ctx()
    res, full = {}, {}
    splits = [s for s in SPLITS if all((OUT / "parts" / f"base_s{s}_ms{m}_k{k}.npz").exists() for m in SEEDS for k in range(5))]
    ref = np.load("outputs/consistency42/oof_ms17.npy")
    print("split-42 seed-17 OOF max abs diff vs submitted model:", np.abs(load("base", 42, (17,)) - ref).max())
    runs = {}
    grid = np.arange(.14, .4001, .01)
    for s in splits:
        runs[s] = load("base", s)
        full[s] = C.full(runs[s], s)
    sets = {f"s{s}": full[s] for s in splits}
    for n in range(2, len(splits) + 1):
        sets[f"mean{n}"] = C.full(np.mean([runs[s] for s in splits[:n]], axis=0), 42)
    for name, p in sets.items():
        f, t = best_f1(C.y, p)
        res[name] = dict(f1=f, th=float(t), fixed=C.f1(p, TH), band=C.band(p), ap=C.ap(p),
                         curve={f"{g:.2f}": round(C.f1(p, g), 5) for g in grid})
        print(f"{name:7s} best {f:.5f} @ {t:.4f} | @.2387 {res[name]['fixed']:.5f} | band {res[name]['band']:.5f} | resAP {res[name]['ap']:.5f}", flush=True)
    for g in grid:
        print(f"{g:.2f} " + " ".join(f"{n}:{res[n]['curve'][f'{g:.2f}']:.4f}" for n in res))
    last = sets[f"mean{len(splits)}"]
    print("audit of the optimum vs .2387:", C.audit(last, TH, last, res[f"mean{len(splits)}"]["th"]))
    (OUT / "repeat.json").write_text(json.dumps(res, indent=1))


def sweep(a):
    C = Ctx()
    rows, base = [], {}
    for s in (42, 137):
        o = load("base", s, (a.seed,))
        base[s] = C.full(o, s)
    for name in ["base"] + list(SWEEP):
        r = dict(config=name)
        for s in (42, 137):
            if not all((OUT / "parts" / f"{name}_s{s}_ms{a.seed}_k{k}.npz").exists() for k in range(5)):
                break
            p = base[s] if name == "base" else C.full(load(name, s, (a.seed,)), s)
            f, t = best_f1(C.y, p)
            r.update({f"f1_{s}": f, f"th_{s}": float(t), f"band_{s}": C.band(p), f"ap_{s}": C.ap(p)})
            if name != "base":
                b = rows[0]
                r.update({f"audit_{s}": C.audit(base[s], b[f"th_{s}"], p, t)})
        else:
            rows.append(r)
            b = rows[0]
            print(f"{name:9s} " + " | ".join(
                f"s{s} F1 {r[f'f1_{s}']:.5f} ({r[f'f1_{s}'] - b[f'f1_{s}']:+.5f}) th {r[f'th_{s}']:.3f} "
                f"band {r[f'band_{s}'] - b[f'band_{s}']:+.5f} AP {r[f'ap_{s}'] - b[f'ap_{s}']:+.5f} "
                f"n_eff {r.get(f'audit_{s}', {}).get('n_eff', 0)}" for s in (42, 137)), flush=True)
    (OUT / f"sweep_ms{a.seed}.json").write_text(json.dumps(rows, indent=1))


def decouple(_):
    """Single-row runs: own (nested) threshold and fixed-round row models, run predictions untouched."""
    C = Ctx(); ev=C.ev
    L=ev.d['len_tr'][ev.d['run_tr']]; single=(L==1)&~C.rule
    blds=ev.bi
    runs={42:np.mean([np.load(f"outputs/consistency42/oof_ms{s}.npy") for s in SEEDS],axis=0).astype(float),
          137:np.mean([np.load(f"outputs/consistency42/split137_ms{s}.npy") for s in SEEDS],axis=0).astype(float)}
    z=pl.read_parquet('cache/feat_train.parquet',columns=['is_zero'])['is_zero'].to_numpy()
    fold=ev.fold
    rows={'row42':np.load('outputs/row42/row42_oof.npy').astype(float)}
    for r in (400,700,1000): rows[f'r{r}']=np.load(f'outputs/rowrounds42/r{r}/row42_oof.npy').astype(float)
    rows['mean42_700']=(rows['row42']+rows['r700'])/2
    for split,th in ((42,TH),(137,.2558)):
        base=C.full(runs[split],split); f0=C.f1(base,th)
        y=C.y
        for name,r in rows.items():
            s=r[single]; ys=y[single]
            ap=average_precision_score(ys,s)
            # nested threshold (by row-fold) for singles only, maximizing TOTAL F1 given other predictions
            pred0=base>=th
            out=np.zeros(single.sum(),bool); ths=[]
            fs=fold[single]
            g=np.arange(.12,.80,.02)
            tot=pred0&~single
            for k in range(5):
                m=fold!=k
                tp0=(tot&(y==1)&m).sum(); pp0=(tot&m).sum(); ap_=(y[m]==1).sum()
                ms=fs!=k
                best=max(g,key=lambda t: 2*(tp0+(ys[ms][s[ms]>=t]).sum())/(pp0+(s[ms]>=t).sum()+ap_))
                ths.append(round(float(best),2)); out[fs==k]=s[fs==k]>=best
            pred=pred0.copy(); pred[single]=out
            f=float(f1_counts(counts(y,pred,ev.bi).sum(axis=1)))
            A=C.audit(base,th,pred.astype(float),.5)
            # fixed threshold too
            fx={}
            for t in (.24,.3,.4,.5):
                pr=pred0.copy(); pr[single]=s>=t; fx[t]=round(float(f1_counts(counts(y,pr,ev.bi).sum(axis=1)))-f0,5)
            print(split,name,f'AP {ap:.4f} nested dF {f-f0:+.5f}',ths,A,'fixed',fx,flush=True)


def ex1022(_):
    """Threshold curves without series 1022/m1 (the only wrap-exempt series that is anomalous, rule A2)."""
    C = Ctx(); y=C.y; keep=C.srow!=10221
    runs={s:load("base",s) for s in SPLITS}
    P={f"s{s}":C.full(runs[s],s) for s in SPLITS}
    P["mean5"]=C.full(np.mean([runs[s] for s in SPLITS],axis=0),42)
    P["mean4x42"]=C.full(np.mean([runs[s] for s in SPLITS[1:]],axis=0),42)
    def f1k(p,t,m=keep):
        a=p>=t; return 2*(a&(y==1)&m).sum()/((a&m).sum()+((y==1)&m).sum())
    g=np.arange(.10,.601,.02)
    print('F1 without 1022/m1'); print('th  '+' '.join(P))
    for t in list(g)+[float(TH)]:
        print(f'{t:.3f} '+' '.join(f'{f1k(p,t):.5f}' for p in P.values()))
    for n,p in P.items():
        f,t=best_f1(y[keep],p[keep]); print(n,'best ex1022',round(f,5),round(float(t),4), 'p(1022 big run)',np.round(p[(C.srow==10221)].max(),3))
    def aud(p,ta,tb):
        a,b=(p>=ta)&keep,(p>=tb)&keep
        yy=y*keep
        d=f1_counts(counts(yy,b,C.ev.bi)[:,C.ev.draws].sum(axis=2))-f1_counts(counts(yy,a,C.ev.bi)[:,C.ev.draws].sum(axis=2))
        su,si=np.unique(C.srow,return_inverse=True)
        e=np.bincount(si,weights=(b!=yy).astype(float)-(a!=yy)); w=np.abs(e[e!=0]); top=np.argsort(e)[:2]
        return dict(ci=np.quantile(d,[.025,.975]).round(4).tolist(),net=int(e.sum()),n_eff=round(float(w.sum()**2/(w**2).sum()),1),without_top2=int(e.sum()-e[top].sum()),top=[(int(su[i]),int(e[i])) for i in np.argsort(-np.abs(e))[:8]])
    for t in (.28,.30,.34,.36,.40,.45,.5):
        print('mean5 .2387 ->',t,aud(P['mean5'],TH,t))
    # bootstrap optimum
    rng=np.random.default_rng(1); grid=np.arange(.12,.60,.01)
    ids=C.ev.bi; nb=len(C.ev.buildings)
    for ex in (False,True):
        cs=np.stack([counts(y*(keep if ex else 1),(P['mean5']>=t)&(keep if ex else True),ids) for t in grid]) # grid,3,nb
        draws=rng.integers(0,nb,(2000,nb))
        cnt=np.stack([np.bincount(d,minlength=nb) for d in draws]).T.astype(float)
        F=np.stack([f1_counts(c@cnt) for c in cs])
        print('excl 1022' if ex else 'all','bootstrap-mean best th',grid[F.mean(1).argmax()].round(2),'q10-90 of per-draw argmax',np.quantile(grid[F.argmax(0)],[.1,.5,.9]).round(2), 'mean F at .24',F.mean(1)[12].round(4),'max',F.mean(1).max().round(4))


def variance(_):
    """Errors that all five splits share (bias) vs errors that depend on the split (variance); Public z-scores."""
    C = Ctx(); y=C.y
    runs={s:load("base",s) for s in SPLITS}
    P={s:C.full(runs[s],s) for s in SPLITS}
    W=np.stack([(P[s]>=TH)!=y for s in SPLITS]).sum(0)
    print('errors per split',{s:int(((P[s]>=TH)!=y).sum()) for s in SPLITS})
    for k in range(1,6): print('wrong in',k,'splits rows',int((W==k).sum()),'series',len(np.unique(C.srow[W==k])),'error mass',int(k*(W==k).sum()))
    tot=W.sum(); print('mean errors',tot/5,'stable(5/5) share',5*(W==5).sum()/tot,'>=4',sum(k*(W==k).sum() for k in (4,5))/tot)
    L=C.ev.d['len_tr'][C.ev.d['run_tr']]
    for nm,m in (('5/5',W==5),('1-4',(W>0)&(W<5))):
        u,c=np.unique(C.srow[m],return_counts=True);o=np.argsort(-c)[:10];print(nm,[(int(u[i]),int(c[i])) for i in o], 'top10 share',c[o].sum()/c.sum())
    F=np.array([C.f1(P[s],TH) for s in SPLITS]); B=np.array([best_f1(y,P[s])[0] for s in SPLITS])
    print('fixed',F.mean(),F.std(ddof=1),'best',B.mean(),B.std(ddof=1))
    for pub in (.94744,):
        for m in (B.mean(),F.mean(),.96808): print('z',(pub-m)/.0106)
    k=C.srow!=10221
    def f1k(p,t): a=p>=t; return 2*(a&(y==1)&k).sum()/((a&k).sum()+((y==1)&k).sum())
    Fk=np.array([f1k(P[s],TH) for s in SPLITS]); print('ex1022 fixed',Fk.round(5),Fk.mean(),Fk.std(ddof=1))
    # seed-noise: single seed F1 on 42
    for s in (42,137,99):
        print(s,[round(C.f1(C.full(load('base',s,(m,)),s),TH),5) for m in SEEDS])


def zero_rule(_):
    """Candidate rule: zero runs of 12-47 rows at site x meter where <=10% of series are positive -> 0."""
    C = Ctx(); ev=C.ev; y=C.y
    def frame(part,rk,L,y,rule):
        f=pl.read_parquet(f'cache/feat_{part}.parquet',columns=['building_id','meter','site_id','is_zero'])
        f=f.with_columns(L=pl.Series(L),y=pl.Series(y),rule=pl.Series(rule),pos=pl.int_range(pl.len()),s=pl.col('building_id')*10+pl.col('meter'))
        return f.filter(pl.col('is_zero')&pl.col('L').is_between(12,47)&~pl.col('rule'))
    x=frame('train',0,ev.d['len_tr'][ev.d['run_tr']],y,C.rule)
    g=x.group_by('site_id','meter','s').agg(ys=pl.col('y').mean(),n=pl.len()).group_by('site_id','meter').agg(S=pl.len(),r=(pl.col('ys')>.1).mean().round(3),rows=pl.col('n').sum()).filter((pl.col('S')>=8)).sort('r')
    print(g.head(12).to_pandas().to_string())
    tally={}
    for split in SPLITS:
        fold=FOLD42['fold_row'] if split==42 else np.load(OUT/f'te_s{split}.npz')['fold_row']
        p=C.full(load('base',split),split); q=p.copy()
        x2=x.with_columns(k=pl.Series(fold)[x['pos']],p=pl.Series(p)[x['pos']])
        ser=x2.group_by('site_id','meter','s','k').agg(ys=pl.col('y').mean())
        for k in range(5):
            z=ser.filter(pl.col('k')!=k).group_by('site_id','meter').agg(n=pl.len(),r=(pl.col('ys')>.1).mean()).filter((pl.col('n')>=8)&(pl.col('r')<=.1)).select('site_id','meter')
            t=x2.filter(pl.col('k')==k).join(z,on=['site_id','meter']); q[t['pos'].to_numpy()]=0
            for r in t.filter(pl.col('p')>=TH).group_by('site_id','meter','s').agg(r=(pl.col('y')==0).sum(),w=(pl.col('y')==1).sum()).iter_rows():
                tally.setdefault(r[:3],[]).append((split,r[3],r[4]))
        print(split,'F1@TH',round(C.f1(p,TH),5),'->',round(C.f1(q,TH),5),C.audit(p,TH,q,TH))
    for k,v in sorted(tally.items(),key=lambda t:-sum(a[1] for a in t[1])): print(k,v)
    c,b=SR.masks_test(CACHE,y)
    pt=np.load('outputs/consistency42/sub_r900c_mag.test.npy').astype(float); pt=SR.apply(pt,c,b,ev.setup('test')[2])
    xt=frame('test',0,ev.d['len_te'][ev.d['run_te']],np.zeros(len(pt)),ev.setup('test')[2]).with_columns(p=pl.Series(pt)).to_dict() if False else None
    ft=frame('test',0,ev.d['len_te'][ev.d['run_te']],np.zeros(len(pt)),ev.setup('test')[2])
    ft=ft.with_columns(p=pl.Series(pt)[ft['pos']])
    z=g.filter((pl.col('S')>=8)&(pl.col('r')<=.1)).select('site_id','meter')
    t=ft.join(z,on=['site_id','meter']); print('test rows in rule',t.height,'changed',t.filter(pl.col('p')>=TH).group_by('site_id','meter','s').agg(n=pl.len(),p=pl.col('p').mean()).sort('n',descending=True).to_pandas().to_string())


def fresh(_):
    """Parameter sweep on splits never used for tuning, and base model seeds 2-5."""
    C = Ctx(); y=C.y
    k1=C.srow!=10221
    def f1k(p,t): a=p>=t; return 2*(a&(y==1)&k1).sum()/((a&k1).sum()+((y==1)&k1).sum())
    def stat(p):
        f,t=best_f1(y,p); fx,tx=best_f1(y[k1],p[k1])
        return dict(best=f,th=float(t),fixed=C.f1(p,TH),band=C.band(p),ap=C.ap(p),best_ex=fx,fixed_ex=float(f1k(p,TH)))
    res={}
    print('--- fresh splits, seed 17 (delta vs base seed 17)')
    for cfg in ['base','l2_100','leaf160','lr08','bin63','smooth0','hess']:
        row=[]
        for s in (7,2024,99):
            o=load(cfg,s,(17,)); st=stat(C.full(o,s)); res[f'{cfg}|{s}']=st; row.append(st)
        b=[res[f'base|{s}'] for s in (7,2024,99)]
        print(f'{cfg:8s}',' '.join(f"{r['best']:.5f}" for r in row),'| dF1 best',' '.join(f"{r['best']-x['best']:+.4f}" for r,x in zip(row,b)),'mean %+.4f'%np.mean([r['best']-x['best'] for r,x in zip(row,b)]),
          '| dbest_ex1022 %+.4f'%np.mean([r['best_ex']-x['best_ex'] for r,x in zip(row,b)]),'| dband %+.4f'%np.mean([r['band']-x['band'] for r,x in zip(row,b)]),'| dAP',' '.join(f"{r['ap']-x['ap']:+.4f}" for r,x in zip(row,b)))
    print('--- seeds')
    for s in (42,137):
        for m in (17,1,2,3,4,5):
            st=stat(C.full(load('base',s,(m,)),s)); res[f'seed{m}|{s}']=st
            print(s,'seed',m,{k:round(v,5) for k,v in st.items()})
        fr=[res[f'seed{m}|{s}'] for m in (2,3,4,5)]; old=[res[f'seed{m}|{s}'] for m in (17,1)]
        print(s,'old mean best',np.mean([r['best'] for r in old]),'fresh mean',np.mean([r['best'] for r in fr]),'sd fresh',np.std([r['best'] for r in fr],ddof=1),'ap old/fresh',np.mean([r['ap'] for r in old]),np.mean([r['ap'] for r in fr]),'best_ex old/fresh',np.mean([r['best_ex'] for r in old]),np.mean([r['best_ex'] for r in fr]))
        for nm,ms in (('17+1',(17,1)),('2-5',(2,3,4,5)),('all6',(17,1,2,3,4,5))):
            print(s,nm,{k:round(v,5) for k,v in stat(C.full(load('base',s,ms),s)).items()})
    json.dump(res,open('outputs/param8/fresh.json','w'),indent=1)


def bc(_):
    """Rules B + C on every split, and rule C's MIN_LEN."""
    C = Ctx()
    for s in SPLITS:
        o=load('base',s); a=C.full(o,s,bc=False); b=C.full(o,s)
        f,t=best_f1(C.y,a); fb,tb=best_f1(C.y,b)
        print(s,f'no BC best {f:.5f} BC@same th {C.f1(b,t):.5f} ({C.f1(b,t)-f:+.5f}) | at .2387 {C.f1(b,TH)-C.f1(a,TH):+.5f} | BC best {fb:.5f} th {t:.3f}->{tb:.3f}',C.audit(a,t,b,t),flush=True)
    base=(SR.MIN_LEN,SR.MIN_RUNS,SR.MIN_SERIES)
    for s in (42,137,7):
        o=load('base',s); a=C.full(o,s,bc=False); t=best_f1(C.y,a)[1]; f0=C.f1(a,t)
        fold=FOLD42['fold_row'] if s==42 else np.load(OUT/f'te_s{s}.npz')['fold_row']
        for ml in (6,12,24,48):
            SR.MIN_LEN=ml; c,b=SR.masks_train(CACHE,C.y,fold)
            print(s,'C MIN_LEN',ml,f'{C.f1(SR.apply(a,c,np.zeros_like(b),C.rule),t)-f0:+.5f}',int(c.sum()),flush=True)
        SR.MIN_LEN=base[0]


PARTS = dict(public=public, post=post, repeat=repeat, sweep=sweep, decouple=decouple, ex1022=ex1022,
             variance=variance, zero_rule=zero_rule, fresh=fresh, bc=bc)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=list(PARTS))
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    PARTS[a.part](a)
