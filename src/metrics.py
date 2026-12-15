"""No segment stretching across machines. PA%K uses the plan's inclusive >= K."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from download_and_audit import intervals

def ranking(y,s):
    return dict(ap=float(average_precision_score(y,s)),auc=float(roc_auc_score(y,s)))

def counts(y,p):
    y,p=np.asarray(y,dtype=bool),np.asarray(p,dtype=bool)
    assert y.shape==p.shape and p.ndim==1
    tp=int((y&p).sum())
    c=dict(n=len(y),positive=int(y.sum()),tp=tp,fp=int(p.sum())-tp,
           events=0,hits=0,tp50=tp,tp20=tp,tp_pa=tp)
    for a,b in intervals(y):
        h=int(p[a:b].sum())
        c['events']+=1
        c['hits']+=int(h>0)
        if h:
            c['tp_pa']+=b-a-h
            for k in (20,50):
                if 100*h >= k*(b-a):
                    c['tp'+str(k)]+=b-a-h
    return c

def rates(c):
    safe=lambda x,y: x/y if y else 0.
    tp,fp,pos=c['tp'],c['fp'],c['positive']
    f=lambda t:safe(2*t,t+pos+fp)
    return dict(precision=safe(tp,tp+fp),recall=safe(tp,pos),raw_f1=f(tp),
                pa50=f(c['tp50']),pa20=f(c['tp20']),pa_f1=f(c['tp_pa']),
                event_recall=safe(c['hits'],c['events']),fpr=safe(fp,c['n']-pos),
                alarm_rate=safe(tp+fp,c['n']))

def root_hits(errors,segments):
    """Average per-annotation coverage, ceil(1.5*k); file IDs already zero-based."""
    results=[]
    for a,b,actual in segments:
        rank=np.argsort(-errors[a:b].mean(0,dtype='f8'),kind='stable')
        k=len(actual)
        coverage=lambda r:len(set(rank[:r]).intersection(actual))/k
        results.append(dict(start=a,stop=b,k=k,hit100=coverage(k),hit150=coverage((3*k+1)//2)))
    return results

def monotone(r):
    return r['raw_f1']<=r['pa50']<=r['pa20']<=r['pa_f1']
