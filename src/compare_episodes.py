"""Compare isolated episode experiments against frozen context baselines."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from compare_context import Evaluator, f1_counts
from compare_context_splits import soft_ap
from explore_episodes import CONFIGS
from research_runs import weighted_best


def run_metrics(y, L, fold, p, ra, bi):
    p = p.copy()
    p[ra] = 1
    f1, t = weighted_best(y,L,p)
    cross = np.zeros(len(y),bool)
    ts = []
    for k in range(5):
        _, th = weighted_best(y[fold!=k],L[fold!=k],p[fold!=k])
        cross[fold==k] = p[fold==k] >= th
        ts.append(th)
    def grouped(pred):
        return np.array([np.bincount(bi,weights=L*y*pred),np.bincount(bi,weights=L*pred),np.bincount(bi,weights=L*y)])
    return dict(f1=f1,threshold=t,cross_threshold_f1=float(f1_counts(grouped(cross).sum(axis=1))),
                cross_thresholds=ts,residual_ap=soft_ap(y[~ra],L[~ra],p[~ra]),
                f1_at_quarter=float(f1_counts(grouped(p>=.25).sum(axis=1)))), grouped(p>=t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=Path("outputs/episode_comparison"))
    ap.add_argument("--full",nargs="*",default=[])
    ap.add_argument("--export", help="Export a completed recipe as a local candidate")
    args = ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    rows=pl.read_parquet("cache/feat_train.parquet",columns=["building_id","meter","run_id"])
    runs=rows.unique().sort(["building_id","meter","run_id"])
    reports, recipes = {}, {}
    for split in (42,137):
        root=Path(f"outputs/episodes{split}")
        d=dict(np.load(f"cache/runs_min2_f5_s{split}.npz",allow_pickle=True))
        feat=np.load(f"outputs/context{split}/features.npz")
        ra=feat['rule_tr'][:,0]>0
        _,bi=np.unique(runs['building_id'].to_numpy()[d['sel_tr']],return_inverse=True)
        y,L,fold=d['ysoft'],d['len_tr'][d['sel_tr']],d['fold_sel']
        for b in np.unique(bi):
            assert len(np.unique(fold[bi==b]))==1
        baseline=None
        configs={'context_two_seeds':[Path(f"outputs/context{split}/both_ms{s}_oof_run.npy") for s in (17,1)]}
        if split==42:
            configs['context_four_seeds']=[Path(f"outputs/context42/both_ms{s}_oof_run.npy") for s in (17,1,2,3)]
        configs.update({name:[root/f"{name}_ms{s}_oof_run.npy" for s in (17,1)] for name in CONFIGS})
        for name,files in configs.items():
            if not all(f.exists() and f.with_name(f.name.replace('_oof_run.npy','_cv.json')).exists() for f in files):
                continue
            p=np.mean([np.load(f) for f in files],axis=0)
            if split==42:
                recipes[name]=dict(files=[str(f) for f in files],weights=[1/len(files)]*len(files))
            result,c=run_metrics(y,L,fold,p,ra,bi)
            if baseline is None:
                baseline=c
            samples=np.random.default_rng(20261118).integers(0,c.shape[1],(3000,c.shape[1]))
            delta=f1_counts(c[:,samples].sum(axis=2))-f1_counts(baseline[:,samples].sum(axis=2))
            result['paired_delta_vs_matched_context_95']=np.quantile(delta,[.025,.5,.975]).tolist()
            reports[f'split{split}_{name}']=result
            print(f'split{split}_{name}',json.dumps(result),flush=True)
    # A single fixed 50:50 hedge with the previous four-seed context model.
    if 'all' in recipes:
        base=recipes['context_four_seeds']; new=recipes['all']
        recipes['all_blend50']=dict(files=base['files']+new['files'],
                                   weights=[w*.5 for w in base['weights']+new['weights']])
    full_reports={}
    if args.full or args.export:
        requested=list(dict.fromkeys(args.full+([args.export] if args.export else [])))
        missing=set(requested)-set(recipes)
        if missing:
            raise ValueError(f"Requested recipes are not complete yet: {sorted(missing)}")
        ev=Evaluator(Path('cache'),Path('outputs/row42'))
        baseline=np.load('outputs/context_comparison/sub_both.oof.npy')
        metric,base_c,base_cross=ev.metrics(baseline)
        full_reports['context_four_seeds']=metric
        for name in requested:
            recipe=recipes[name]
            p=ev.expand(sum(w*np.load(f) for w,f in zip(recipe['weights'],recipe['files'])))
            metric,c,cc=ev.metrics(p)
            for key, a, b in [('global',c,base_c),('cross',cc,base_cross)]:
                delta=f1_counts(a[:,ev.draws].sum(axis=2))-f1_counts(b[:,ev.draws].sum(axis=2))
                metric[key+'_paired_delta_95']=np.quantile(delta,[.025,.5,.975]).tolist()
            without=f1_counts(c.sum(axis=1)[:,None]-c)-f1_counts(base_c.sum(axis=1)[:,None]-base_c)
            metric['leave_one_building_delta_range']=[float(without.min()),float(without.max())]
            full_reports[name]=metric
            print('FULL_'+name,json.dumps(metric),flush=True)
            if args.export==name:
                files=[f.replace('_oof_run.npy','_test_run.npy') for f in recipe['files']]
                test=ev.expand(sum(w*np.load(f) for w,f in zip(recipe['weights'],files)),'test')
                sub=pl.DataFrame({'row_id':ev.d['row_id'],'anomaly':(test>=metric['threshold']).astype(np.int8)}).sort('row_id')
                sample=pl.read_csv('data/sample_submission.csv').sort('row_id')
                assert np.array_equal(sub['row_id'].to_numpy(),sample['row_id'].to_numpy())
                assert sub['row_id'].n_unique()==sub.height and np.isfinite(test).all()
                dest=args.out/f'sub_{name}.csv'
                sub.write_csv(dest)
                np.save(dest.with_suffix('.oof.npy'),p)
                np.save(dest.with_suffix('.test.npy'),test)
                dest.with_suffix('.json').write_text(json.dumps(dict(recipe=recipe,threshold=metric['threshold'],
                    metrics=metric,rows=sub.height,positive_rows=int(sub['anomaly'].sum()),
                    sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),status='Local offline candidate, not uploaded'),indent=2))
    (args.out/'comparison.json').write_text(json.dumps(dict(repeated=reports,full=full_reports,recipes=recipes,
        caveat='Rules and model families were selected using training labels; bootstrap is descriptive. Repeated-run and complete-row metrics differ. No Public score used.'),indent=2))


if __name__=='__main__':
    main()
