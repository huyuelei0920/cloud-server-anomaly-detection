"""Additional sensitivity analysis with the same split and training schedule."""
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import csv,json
import numpy as np
from download_and_audit import MACHINES,load,dump,annotations,intervals
from experiment import save_csv,scores_path

def window_job(task):
    out,m,w,epochs=task
    from models import Detector
    from thresholding import fit
    from metrics import counts,rates,ranking
    a=load(m,'train')
    k=len(a)*4//5
    rows=[]
    outputs={}
    for name in ('RollingZ','Conv1D'):
        start=perf_counter()
        d=Detector(name,w,42,epochs).fit(a[:k])
        elapsed=perf_counter()-start
        c,_=d.score(a[:k],a[k:])
        t=fit(c)[0]['pot0.001']
        x=load(m,'test')
        start=perf_counter()
        s,_=d.score(a,x)
        infer=perf_counter()-start
        y=load(m,'test_label')
        outputs[name+'_cal'],outputs[name+'_test']=c,s
        rows.append(dict(machine=m,model=name,window=w,threshold=t,train_s=elapsed,infer_s=infer,
                         **ranking(y,s),**rates(counts(y,s>t))))
    np.savez(out/'windows'/f'{m}_w{w}.npz',**outputs)
    return rows

def smooth(c,s,b):
    if b==0:
        return c,s
    from scipy.signal import lfilter
    def apply(v,prev):
        return lfilter([b],[1,b-1],v,zi=[(1-b)*prev])[0]
    cs=apply(c,c[0])
    return cs,apply(s,cs[-1])

def case(out):
    m='machine-1-1'
    test,y=load(m,'test'),load(m,'test_label')
    a,b,dims=list(annotations(m))[1]  # fixed second annotation, independent of scores
    assert [a,b] in intervals(y)
    lo,hi=max(0,a-250),min(len(y),b+250)
    result=dict(machine=m,selection='second annotation',start=a,stop=b,left=lo,right=hi,
                dimension_ids_1based=[i+1 for i in dims],kpi_id_1based=dims[0]+1,
                kpi=test[lo:hi,dims[0]].tolist(),labels=y[lo:hi].tolist(),models={})
    with np.load(scores_path(out,m)) as f:
        from thresholding import fit
        for name in ['PCA','Conv1D']:
            tau=fit(f[name+'_cal'])[0]['pot0.001']
            s=f[name+'_test']
            err=f[name+'_errors']
            order=np.argsort(-err[a:b].mean(axis=0,dtype='f8'),kind='stable')
            alerts=np.flatnonzero(s[a:b]>tau)
            result['models'][name]=dict(threshold=tau,scores=s[lo:hi].tolist(),
                event_points=b-a,hit_points=len(alerts),
                first_delay=int(alerts[0]) if len(alerts) else None,
                ranked_ids_1based=(order+1).tolist(),mean_error=err[a:b].mean(0).tolist(),
                errors_file=f'scores/{m}.npz',errors_key=name+'_errors')
    dump(out/'case_study.json',result)
    episodes=[]
    with np.load(scores_path(out,m)) as f:
        for start,stop,actual in annotations(m):
            item=dict(start=start,stop=stop,ids_1based=[x+1 for x in actual],
                      k=len(actual),full150=(3*len(actual)+1)//2>=38,models={})
            for name in ['PCA','Conv1D']:
                errors=f[name+'_errors'][start:stop].mean(0,dtype='f8')
                rank=np.argsort(-errors,kind='stable')
                k=len(actual)
                hits=np.flatnonzero(f[name+'_test'][start:stop]>result['models'][name]['threshold'])
                item['models'][name]=dict(hit_points=len(hits),first_delay=int(hits[0]) if len(hits) else None,
                    hit100=len(set(rank[:k]).intersection(actual))/k,
                    hit150=len(set(rank[:(3*k+1)//2]).intersection(actual))/k,
                    mean_error=errors.tolist(),ranked_ids_1based=(rank+1).tolist())
            episodes.append(item)
    dump(out/'case_study_machine_1_1.json',episodes)

def run(out,workers):
    from metrics import rates,counts,ranking,monotone
    from thresholding import fit
    import pandas as pd
    # Regenerate threshold tables directly from saved scores, even if CSVs were removed.
    from experiment import evaluate
    logs=pd.read_csv(out/'timing.csv',float_precision='round_trip').to_dict('records')
    roots=pd.read_csv(out/'root_cause_intervals.csv',float_precision='round_trip').to_dict('records')
    meta=lambda n:json.loads((out/(n+'.json')).read_text(encoding='utf8'))
    evaluate(out,MACHINES,logs,roots,meta('repeat_errors'),meta('data_audit'))
    raw=pd.read_csv(out/'main_results_per_machine.csv')
    epochs=json.loads((out/'environment.json').read_text())['epochs']
    machines=MACHINES[:8]
    assert set(raw.machine)==set(MACHINES)
    (out/'windows').mkdir(exist_ok=True)
    windows=[]
    tasks=[(out,m,w,epochs) for w in [10,60,100] for m in machines]
    if (out/'window_timing.csv').exists() and all((out/'windows'/f'{m}_w{w}.npz').exists() for _,m,w,_ in tasks):
        windows=pd.read_csv(out/'window_timing.csv',float_precision='round_trip').to_dict('records')
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for task,block in zip(tasks,pool.map(window_job,tasks)):
                print('window',task[1],task[2],flush=True)
                windows.extend(block)
        save_csv(out/'window_timing.csv',windows)
    # PCA sees only the current point. The same PCA reference is shown at all W.
    for r in raw.to_dict('records'):
        if r['machine'] in machines and r['model'] in ['PCA','RollingZ','Conv1D']:
            for w in ([10,30,60,100] if r['model']=='PCA' else [30]):
                windows.append({k:w if k=='window' else r[k] for k in windows[0]})
    grid=[]
    for m in MACHINES:
        y=load(m,'test_label')
        with np.load(scores_path(out,m)) as f:
            for name in raw.model.unique():
                for beta in [0,.2,.5]:
                    c,s=smooth(f[name+'_cal'],f[name+'_test'],beta)
                    thresholds,tail=fit(c,(.01,.001,.0001))
                    rank=ranking(y,s)
                    for q in [.01,.001,.0001]:
                        t=thresholds[f'pot{q:g}']
                        row=dict(machine=m,model=name,q=q,beta=beta,threshold=t,
                                 fallback=tail['fallback'],**rank,**rates(counts(y,s>t)))
                        grid.append(row)
    assert all(monotone(r) for r in windows+grid)
    for filename,rows,keys in [('sensitivity_window',windows,['model','window']),
        ('sensitivity_pot_q',[r for r in grid if r['beta']==0],['model','q']),
        ('ablation_smoothing',[r for r in grid if r['q']==.001],['model','beta']),
        ('sensitivity_joint',grid,['model','q','beta'])]:
        df=pd.DataFrame(rows)
        assert np.isfinite(df.select_dtypes('number')).all().all()
        df=df.sort_values(keys+['machine'])
        df.to_csv(out/(filename+'_per_machine.csv'),index=False,encoding='utf-8-sig')
        agg=df.groupby(keys).mean(numeric_only=True)
        agg['machines']=df.groupby(keys).machine.nunique()
        agg['raw_sd']=df.groupby(keys).raw_f1.std()
        agg.to_csv(out/(filename+'.csv'),encoding='utf-8-sig')
    case(out)
