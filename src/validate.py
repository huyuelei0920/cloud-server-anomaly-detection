"""Cross-check the final CSV files against labels, saved arrays and timed trials."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from download_and_audit import MACHINES,load,dump,DATA,FILES,EXPECTED
from hashlib import sha256
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from experiment import scores_path

def verify(out):
    def read(filename):
        df=pd.read_csv(out/(filename+'.csv'),float_precision='round_trip')
        assert not df.isna().any().any(),filename
        assert np.isfinite(df.select_dtypes('number')).all().all(),filename
        return df
    log={}
    for path in out.glob('*.csv'):
        read(path.stem)
    actual=''.join(f'{sha256((DATA/p).read_bytes()).hexdigest()}  {p}\n' for p in FILES)
    assert sha256(actual.encode()).hexdigest()==EXPECTED
    log['files_checked']=len(FILES)
    main,summary=read('main_results_per_machine'),read('main_results_summary')
    tab=read('threshold_per_machine')
    assert len(main)==168 and len(tab)==672
    assert not tab.duplicated(['machine','model','rule']).any()
    assert (tab.raw_f1<=tab.pa50).all() and (tab.pa50<=tab.pa20).all() and (tab.pa20<=tab.pa_f1).all()
    log['threshold_rows']=len(tab)
    oracle=tab.pivot(index=['machine','model'],columns='rule',values='raw_f1')
    assert (oracle.max(axis=1)<=oracle.oracle+1e-10).all()
    log['oracle_dominance']=True
    delta=[]
    for m in MACHINES:
        y=load(m,'test_label')
        with np.load(scores_path(out,m)) as f:
            for arr in f.files:
                assert np.isfinite(f[arr]).all(),(m,arr)
            for name in main.model.unique():
                s=f[name+'_test']
                block=tab[(tab.machine==m)&(tab.model==name)]
                # Use round-trip precision here because the oracle includes tied scores.
                assert len(block)==4
                for r in block.itertuples():
                    delta.append(abs(f1_score(y,s>r.threshold,zero_division=0)-r.raw_f1))
    log['max_raw_f1_error']=max(delta)
    assert max(delta)<1e-10
    for name in summary.model:
        z=main[main.model==name]
        row=summary[summary.model==name].iloc[0]
        micro=2*z.tp.sum()/(z.positive.sum()+z.tp.sum()+z.fp.sum())
        assert len(z)==28 and abs(row.raw_f1_micro-micro)<1e-9 and abs(row.raw_f1_macro-z.raw_f1.mean())<1e-9
    log['main_rows']=len(main)
    roots=read('root_cause_intervals')
    assert len(roots)==327*4 and (roots.hit100<=roots.hit150).all()
    log['root_rows']=len(roots)
    for name,n in [('sensitivity_window',96),('sensitivity_joint',1512),
                   ('sensitivity_pot_q',504),('ablation_smoothing',504)]:
        grid=read(name+'_per_machine')
        assert len(grid)==n and (grid.raw_f1<=grid.pa50).all() and (grid.pa50<=grid.pa20).all() and (grid.pa20<=grid.pa_f1).all()
        default=grid[grid.window==30] if name=='sensitivity_window' else grid[(grid.q==.001)&(grid.beta==0)]
        pair=default.merge(main,on=['machine','model'],validate='1:1')
        assert len(pair)==len(default) and np.allclose(pair.raw_f1_x,pair.raw_f1_y)
        log[name+'_rows']=n
    # Paired two-sided sign tests of POT vs fixed thresholds for each model.
    # Equal values are excluded. Holm adjustment across all twelve contrasts.
    diffs=[]
    for name in main.model.unique():
        data=oracle.xs(name,level='model')
        for t in ['sigma3','q99']:
            d=data['pot0.001']-data[t]
            n=int((d!=0).sum())
            k=int((d>0).sum())
            p=binomtest(k,n).pvalue if n else 1.
            diffs.append(dict(model=name,ref=t,greater=k,lower=n-k,tie=28-n,mean_diff=d.mean(),p=p))
    diff=pd.DataFrame(diffs).sort_values('p')
    diff['holm_p']=(diff.p*np.arange(len(diff),0,-1)).cummax().clip(upper=1)
    diff.to_csv(out/'paired_threshold_tests.csv',index=False)
    lat=read('latency_trials')
    bench=read('benchmark_trials')
    samples=np.load(out/'latency_samples_ms.npy')
    assert len(bench)==len(lat)==30 and (bench.rows==1416825).all() and samples.shape==(30,28,64)
    assert np.allclose(np.percentile(samples,[50,95,99],axis=(1,2)).T,lat[['p50_ms','p95_ms','p99_ms']])
    for model in ['PCA','Conv1D']:
        sub=bench[bench.model==model]
        assert np.allclose(sub.checksum,sub.checksum.iloc[0])
        assert sub.groupby('workers').size().to_dict()=={w:3 for w in [1,2,4,8,16]}
        for r in read('scalability_benchmark').query('model==@model').itertuples():
            assert np.isclose(r.seconds,sub.loc[sub.workers==r.workers,'seconds'].median())
    log['timed_trials']=len(bench)
    log['single_window_samples']=int(samples.size)
    eq=json.loads((out/'benchmark_equivalence.json').read_text())
    log['max_inference_error']={name:max(x.values()) for name,x in eq.items()}
    assert max(log['max_inference_error'].values())<1e-5
    assert all(json.loads((out/'sanity_checks.json').read_text()).values())
    dump(out/'validation.json',log)
    print(log)
    return log

if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]))
