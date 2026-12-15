"""The only deployable threshold interface is fit(calibration); no test inputs."""
import numpy as np
from scipy.stats import genpareto

def pot_level(t,shape,scale,r):
    return t-scale*np.log(r) if abs(shape)<1e-6 else t+scale*np.expm1(-shape*np.log(r))/shape

def fit(calibration, risks=(.001,), p0=.98):
    x=np.asarray(calibration,dtype='f8')
    assert x.ndim==1 and len(x) and np.isfinite(x).all()
    out={'sigma3':float(x.mean()+3*x.std()),'q99':float(np.quantile(x,.99))}
    t=float(np.quantile(x,p0))
    excess=x[x>t]-t
    info=dict(n=len(x),n_tail=len(excess),t=t,fallback=False)
    try:
        if len(excess)<20 or np.ptp(excess)<=0:
            raise ValueError('degenerate tail')
        # Normalize scale for optimization on tiny PCA residuals.
        scale0=excess.mean()
        shape,_,scale=genpareto.fit(excess/scale0,floc=0)
        scale*=scale0
        if not np.isfinite([shape,scale]).all() or scale<=0:
            raise ValueError('bad GPD fit')
        info.update(shape=float(shape),scale=float(scale))
        for q in risks:
            r=q*len(x)/len(excess)
            if not 0<r<1:
                raise ValueError('tail fraction too low')
            tau=pot_level(t,shape,scale,r)
            if not np.isfinite(tau) or tau<t:
                raise ValueError('bad quantile')
            out[f'pot{q:g}']=float(tau)
    except (RuntimeError,ValueError,FloatingPointError,OverflowError) as e:
        info.update(fallback=True,reason=str(e))
        for q in risks:
            out[f'pot{q:g}']=float(np.quantile(x,1-q))
    return out,info

def oracle(y,s):
    """Exact best F1 at a global cutoff per machine, grouping ties. Diagnostic only."""
    s=np.asarray(s,dtype='f8')
    order=np.argsort(-s,kind='stable')
    sorted_s=s[order]
    last=np.r_[np.flatnonzero(np.diff(sorted_s)),len(s)-1]
    values=2*np.cumsum(y[order])[last]/(last+1+y.sum())
    return float(np.nextafter(sorted_s[last[values.argmax()]],-np.inf))
