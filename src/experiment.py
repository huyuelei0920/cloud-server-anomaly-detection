from download_and_audit import MACHINES,annotations,load,dump
from pathlib import Path
from time import perf_counter
import numpy as np
import csv

def save_csv(path,rows):
    rows=list(rows)
    if not rows:
        raise ValueError(f'empty table {path}')
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def scores_path(out,m):
    return Path(out)/'scores'/f'{m}.npz'

def worker(task):
    m,out,epochs,repeat=task
    from models import Detector, MODELS
    from thresholding import fit
    from metrics import root_hits
    train=load(m,'train')
    cut=4*len(train)//5
    x,cal=train[:cut],train[cut:]
    assert 0<cut<len(train) and not np.shares_memory(x,cal)
    raw,roots,logs,weights={},[],[],{}
    for name in MODELS:
        seed=42+MACHINES.index(m) if name=='Random' else 42
        start=perf_counter()
        mod=Detector(name,30,seed,epochs).fit(x)
        trained=perf_counter()
        c,_=mod.score(x,cal)
        calibrated=perf_counter()
        thresholds,tail=fit(c)
        # No access to test rows inside fit, model selection or threshold calibration.
        test=load(m,'test')
        start_test=perf_counter()
        s,e=mod.score(train,test)
        scored=perf_counter()
        assert len(c)==len(cal) and len(s)==len(test)
        assert all(np.isfinite(a).all() for a in (s,c,list(thresholds.values())))
        raw[name+'_cal'],raw[name+'_test']=c,s
        if e is not None:
            assert e.shape==(len(s),38) and np.isfinite(e).all()
            for row in root_hits(e,annotations(m)):
                roots.append(dict(machine=m,model=name,**row))
            if m=='machine-1-1' and name in ('PCA','Conv1D'):
                raw[name+'_errors']=e
        if name in ('PCA','Conv1D'):
            weights.update({name+'_'+k:v for k,v in mod.weights().items()})
        log=dict(machine=m,model=name,seed=seed,fit_rows=cut,cal_rows=len(c),test_rows=len(s),
            train_s=trained-start,cal_s=calibrated-trained,infer_s=scored-start_test,
            rows_s=len(test)/(scored-start_test),pca_components=len(mod.state[1]) if name=='PCA' else 0,
            pot=thresholds['pot0.001'],tail_count=tail['n_tail'],fallback=tail['fallback'])
        logs.append(log)
    if repeat:
        with np.load(scores_path(out,m)) as saved:
            return {k:float(np.max(np.abs(v-saved[k]))) for k,v in raw.items()}
    np.savez(scores_path(out,m),**raw)
    np.savez(out/'weights'/f'{m}.npz',**weights)
    return logs,roots

def random_check(rows,ap):
    # Given the number of alerts, independent random rankings have hypergeometric TP.
    # Macro AP approximates prevalence. F1 also depends on the threshold's alert rate.
    from scipy.stats import hypergeom
    mu,var,observed,adjusted,base=[],[],[],[],[]
    for r in rows:
        n,p,h=r['n'],r['positive'],r['tp']+r['fp']
        a,v=hypergeom.stats(n,p,h,moments='mv')
        mu.append(2*a/(p+h))
        var.append(4*v/(p+h)**2)
        observed.append(r['raw_f1'])
        adjusted.append(r['pa_f1'])
        base.append(p/n)
    exp,raw,pa,rate=map(lambda z:float(np.mean(z)),(mu,observed,adjusted,base))
    se=float(np.sqrt(sum(var))/len(rows))
    details=dict(prevalence_macro=rate,ap_macro=ap,raw_macro=raw,expected_raw=exp,
        conditional_se=se,pa_macro=pa,literal_plan_raw_range_004_008=bool(.04<=raw<=.08),
        formula='E[F1 | predicted count h, positives p, length n] = 2*p*h/(n*(p+h))')
    return bool(abs(ap-rate)<.01 and abs(raw-exp)<=5*se+1e-10 and pa>raw),details

def evaluate(out,machines,logs,roots,deltas,audit):
    from metrics import counts,ranking,rates,monotone
    from thresholding import fit,oracle
    methods=list(dict.fromkeys(r['model'] for r in logs))
    by={(r['model'],r['machine']):r for r in logs}
    rows,main,summary,hr_summary,tests=[],[],[],[],[]
    split_ok=True
    for name in methods:
        xroots=[r for r in roots if r['model']==name]
        labels,scores=[],[]
        for m in machines:
            log=by[name,m]
            with np.load(scores_path(out,m)) as f:
                c,s=f[name+'_cal'],f[name+'_test']
            thresholds,info=fit(c)
            split_ok &= (log['fit_rows']==audit['machines'][m]['fit'] and
                         len(c)==audit['machines'][m]['cal'] and
                         thresholds['pot0.001']==log['pot'])
            y=load(m,'test_label')
            assert len(y)==len(s)
            labels.append(y);scores.append(s)
            rank=ranking(y,s)
            thresholds['oracle']=oracle(y,s)
            for key,tau in thresholds.items():
                stats=counts(y,s>tau)
                row=dict(machine=m,model=name,rule=key,threshold=tau,**rank,**stats,**rates(stats))
                rows.append(row)
                if key=='pot0.001':
                    main.append({**row,**log})
        # Pool counts after segment adjustments. Never join events at machine edges.
        y_all,s_all=np.concatenate(labels),np.concatenate(scores)
        micro_rank=ranking(y_all,s_all)
        for rule in thresholds:
            block=[r for r in rows if r['model']==name and r['rule']==rule]
            pooled={k:sum(r[k] for r in block) for k in stats}
            micro={**micro_rank,**rates(pooled)}
            summary.append(dict(model=name,rule=rule,**{f'{k}_{kind}':float(v)
                for k in micro for values in [[r[k] for r in block]]
                for kind,v in [('macro',np.mean(values)),('sd',np.std(values,ddof=1)),('micro',micro[k])]}))
            if rule=='pot0.001':
                changes=np.array([r['pa_f1']-r['raw_f1'] for r in block])
                # Adjustment cannot decrease F1. Report uncertainty for effect size,
                # not a directional test of a mathematical inequality.
                boot=np.random.default_rng(42).choice(changes,size=(10000,len(changes))).mean(axis=1)
                lo,hi=np.quantile(boot,[.025,.975])
                tests.append(dict(model=name,n=len(changes),increased=int((changes>0).sum()),
                    mean_gap=float(changes.mean()),median_gap=float(np.median(changes)),boot_lo=lo,boot_hi=hi))
                if name=='Random':
                    random_ok,details=random_check(block,summary[-1]['ap_macro'])
                    dump(out/'random_diagnostic.json',details)
        if xroots:
            for field in ['hit100','hit150']:
                vals=[np.mean([r[field] for r in xroots if r['machine']==m]) for m in machines]
                hr_summary.append(dict(model=name,metric=field,macro=np.mean(vals),
                    sd=np.std(vals,ddof=1),interval_mean=np.mean([r[field] for r in xroots]),n=len(xroots)))
    primary=[]
    for r in summary:
        if r['rule']=='pot0.001':
            z=[x for x in main if x['model']==r['model']]
            primary.append(dict(**r,**{k+'_mean':np.mean([x[k] for x in z])
                                        for k in ['train_s','cal_s','infer_s','rows_s']}))
    for file,tab in [('main_results_per_machine',main),('main_results_summary',primary),
            ('threshold_ablation',summary),('threshold_per_machine',rows),
            ('root_cause_summary',hr_summary),('root_cause_intervals',roots),('pa_tests',tests)]:
        save_csv(out/(file+'.csv'),tab)
    checks=dict(dataset_complete=audit['totals']['files']==112 and len(audit['machines'])==28,
        no_nan_or_inf=all(np.isfinite(v) for tab in [rows,primary,summary,roots,hr_summary,logs,tests]
                          for r in tab for v in r.values() if not isinstance(v,str)),
        zero_leakage_split=bool(split_ok),random_baseline_pa_illusion=random_ok,
        reproducibility_check=max(deltas.values())<1e-5,
        monotonic_pa_k=all(monotone(r) for r in rows))
    dump(out/'sanity_checks.json',checks)
    print(checks,flush=True)
    if not all(checks.values()):
        raise RuntimeError('Review sanity_checks.json')

def run_main(out,mode,workers,epochs,audit):
    from concurrent.futures import ProcessPoolExecutor
    machines=MACHINES if mode=='full' else [f'machine-{i}-1' for i in (1,2,3)]
    for d in ('scores','weights'):
        (out/d).mkdir(exist_ok=True)
    logs,roots=[],[]
    with ProcessPoolExecutor(max_workers=min(workers,len(machines))) as pool:
        for m,(log,root) in zip(machines,pool.map(worker,[(m,out,epochs,False) for m in machines])):
            print('scored',m,flush=True)
            logs.extend(log)
            roots.extend(root)
        deltas=pool.submit(worker,(machines[0],out,epochs,True)).result()
    save_csv(out/'timing.csv',logs)
    save_csv(out/'root_cause_intervals.csv',roots)
    dump(out/'repeat_errors.json',deltas)
    evaluate(out,machines,logs,roots,deltas,audit)
