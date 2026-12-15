"""Steady-state CPU benchmark. NumPy deployment, no Torch import in workers."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[k]='1'
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter_ns
from pathlib import Path
import numpy as np
from experiment import save_csv,scores_path
from download_and_audit import load,MACHINES,dump

def params(out,m,name):
    with np.load(out/'weights'/f'{m}.npz') as f:
        if name=='PCA':
            return f['PCA_mu'],f['PCA_basis']
        return [(f[f'Conv1D_{i}.weight'].transpose(2,1,0).copy().reshape(-1,n),
                 f[f'Conv1D_{i}.bias']) for i,n in [(0,32),(2,16),(6,32),(8,38)]]

def conv_layer(x,layer,keep,activate=True):
    # Width-three, zero-padded cross-correlation; compute only required positions.
    weight,bias=layer
    n,_,c=x.shape
    v=np.empty((n,keep,3,c),dtype='f4')
    v[:,:,0]=x[:,-keep-1:-1]
    v[:,:,1]=x[:,-keep:]
    v[:,:-1,2]=x[:,1-keep:] if keep>1 else x[:,:0]
    v[:,-1,2]=0
    r=v.reshape(n*keep,3*c)@weight
    r+=bias
    if activate:
        np.maximum(r,0,out=r)
    return r.reshape(n,keep,-1)

def score(x,weights,name):
    if name=='PCA':
        mu,basis=weights
        z=x-mu
        return np.square(z-(z@basis.T)@basis).mean(1,dtype='f8')
    # Only the final output of each W=30 window contributes to the score.
    # It depends on the last 6 inputs after two encoder and two decoder layers.
    a=conv_layer(x,weights[0],5)
    b=conv_layer(a,weights[1],4)
    pooled=np.maximum(b[:,::2],b[:,1::2])
    ups=np.repeat(pooled,2,axis=1)
    h=conv_layer(ups,weights[2],2)
    y=conv_layer(h,weights[3],1,False)
    return np.square(y[:,0]-x[:,-1]).mean(1,dtype='f8')

def features(m,name):
    train,test=load(m,'train'),load(m,'test')
    x=np.concatenate((train,test))
    if not np.isfinite(x).all() or x.shape[1]!=38:
        raise ValueError(m)
    if name=='PCA':
        return x
    padded=np.concatenate((np.repeat(x[:1],29,axis=0),x))
    return np.lib.stride_tricks.sliding_window_view(padded,30,axis=0).transpose(0,2,1)

def infer(x,weights,name):
    return np.concatenate([score(x[i:i+512],weights,name) for i in range(0,len(x),512)])

def task(arg):
    out,m,name,kind=arg
    weights=params(out,m,name)
    x=features(m,name)
    if kind=='latency':
        score(x[:1],weights,name)
        ts=[]
        for i in np.linspace(30,len(x)-1,64,dtype=int):
            start=perf_counter_ns()
            score(x[i:i+1],weights,name)
            ts.append((perf_counter_ns()-start)/1e6)
        return ts
    s=infer(x,weights,name)
    if kind=='validate':
        with np.load(scores_path(out,m)) as f:
            expected=np.concatenate((f[name+'_cal'],f[name+'_test']))
        diff=float(np.abs(s[-len(expected):]-expected).max())
        assert diff<1e-5,(m,name,diff)
        return diff
    return len(s),float(s.sum())

def initialize(barrier):
    global gate
    gate=barrier

def warm(out):
    for name in ['PCA','Conv1D']:
        w=params(out,MACHINES[0],name)
        score(features(MACHINES[0],name)[:512],w,name)
    gate.wait(timeout=120)
    return os.getpid()

def run(out):
    runs,latencies,checks,raw_latencies=[],[],{},[]
    ctx=mp.get_context('spawn')
    totals={}
    for workers in (1,2,4,8,16):
        barrier=ctx.Barrier(workers)
        with ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=initialize,
                                 initargs=(barrier,)) as pool:
            assert len(set(pool.map(warm,[out]*workers)))==workers
            for name in ['PCA','Conv1D']:
                def process(kind):
                    return list(pool.map(task,[(out,m,name,kind) for m in MACHINES]))
                if workers==1:
                    checks[name]=dict(zip(MACHINES,process('validate')))
                    dump(out/'benchmark_equivalence.json',checks)
                for trial in (1,2,3):
                    start=perf_counter_ns()
                    data=process('bulk')
                    elapsed=(perf_counter_ns()-start)/1e9
                    n=sum(a for a,b in data)
                    checksum=sum(b for a,b in data)
                    assert n==1416825 and np.isclose(checksum,totals.setdefault(name,checksum),rtol=1e-9)
                    runs.append(dict(model=name,workers=workers,trial=trial,rows=n,
                                     seconds=elapsed,rows_s=n/elapsed,checksum=checksum))
                    samples=np.array(process('latency'))
                    for m,arr in zip(MACHINES,samples):
                        raw_latencies.append(arr)
                    ps=np.percentile(samples,[50,95,99])
                    latencies.append(dict(model=name,workers=workers,trial=trial,n=samples.size,
                                          p50_ms=ps[0],p95_ms=ps[1],p99_ms=ps[2]))
                print(name,workers,'seconds',[round(r['seconds'],3) for r in runs[-3:]],flush=True)
                save_csv(out/'benchmark_trials.csv',runs)
                save_csv(out/'latency_trials.csv',latencies)
    np.save(out/'latency_samples_ms.npy',np.array(raw_latencies).reshape(len(runs),28,64))
    summaries,percentiles=[],[]
    for name in ('PCA','Conv1D'):
        for workers in (1,2,4,8,16):
            def med(tab,k):
                return float(np.median([r[k] for r in tab if r['model']==name and r['workers']==workers]))
            t=med(runs,'seconds')
            if workers==1:
                one=t
            summaries.append(dict(model=name,workers=workers,rows=n,seconds=t,rows_s=n/t,
                                   speedup=one/t,efficiency=one/(t*workers)))
            percentiles.append(dict(model=name,workers=workers,
                **{k:med(latencies,k) for k in ['p50_ms','p95_ms','p99_ms']}))
    save_csv(out/'scalability_benchmark.csv',summaries)
    save_csv(out/'latency_percentiles.csv',percentiles)
