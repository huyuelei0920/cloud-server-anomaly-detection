"""Causal scoring on the published [0,1] inputs. No scale estimates from test."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import torch
from torch import nn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
BATCH=256
STRIDE=5
MODELS=['Random','RollingZ','PCA','iForest','Conv1D','USAD']

def windows(x,w):
    return np.lib.stride_tricks.sliding_window_view(x,w,axis=0).transpose(0,2,1)

def past_features(x,w):
    # Features of x[w:] with moments from the preceding W rows, excluding current.
    a=x[:-1].astype('f8')
    def roll(v):
        c=np.cumsum(np.vstack((np.zeros(v.shape[1]),v)),axis=0)
        return (c[w:]-c[:-w])/w
    mu=roll(a)
    sd=np.sqrt(np.maximum(roll(a*a)-mu*mu,0.))
    return np.column_stack((x[w:],mu,sd)).astype('f4')

def conv():
    return nn.Sequential(nn.Conv1d(38,32,3,padding=1),nn.ReLU(),
        nn.Conv1d(32,16,3,padding=1),nn.ReLU(),nn.MaxPool1d(2),
        nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv1d(16,32,3,padding=1),
        nn.ReLU(),nn.Conv1d(32,38,3,padding=1))

def usad(d):
    encoder=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Linear(64,16),nn.ReLU())
    def decoder():
        return nn.Sequential(nn.Linear(16,64),nn.ReLU(),nn.Linear(64,d),nn.Sigmoid())
    return nn.ModuleList([encoder,decoder(),decoder()])

def batch(v):
    for i in range(0,len(v),BATCH):
        yield torch.from_numpy(v[i:i+BATCH].copy())

def train_net(name,train,w,epochs):
    is_conv=name=='Conv1D'
    net=conv() if is_conv else usad(38*w)
    if is_conv:
        opt=torch.optim.Adam(net.parameters(),lr=.001)
    else:
        enc,d1,d2=net
        opts=[torch.optim.Adam([*enc.parameters(),*d.parameters()],lr=.001) for d in (d1,d2)]
    mse=nn.MSELoss()
    # Chronological, overlapping windows. No shuffle, no validation stopping.
    for epoch in range(1,epochs+1):
        weight=1./epoch
        for x in batch(windows(train,w)[::STRIDE]):
            if is_conv:
                x=x.transpose(1,2).contiguous()
                opt.zero_grad(set_to_none=True)
                mse(net(x),x).backward()
                opt.step()
            else:
                x=x.flatten(1)
                for phase,opt in enumerate(opts):
                    net.zero_grad(set_to_none=True)
                    z=enc(x)
                    first=d1(z)
                    cycle=d2(enc(first))
                    if phase==0:
                        loss=weight*mse(first,x)+(1-weight)*mse(cycle,x)
                    else:
                        loss=weight*mse(d2(z),x)-(1-weight)*mse(cycle,x)
                    loss.backward()
                    opt.step()
    return net.eval()

@torch.inference_mode()
def deep_error(name,net,v):
    errors=[]
    for x in batch(v):
        if name=='Conv1D':
            pred=net(x.transpose(1,2).contiguous())
            e=(pred[:,:,-1]-x[:,-1,:]).square()
        else:
            enc,d1,d2=net
            flat=x.flatten(1)
            first=d1(enc(flat))
            cycle=d2(enc(first))
            e=(.5*((first-flat).square()+(cycle-flat).square())).view_as(x).mean(1)
        errors.append(e.numpy())
    return np.concatenate(errors)

class Detector:
    def __init__(self, name, w, seed, epochs):
        self.name,self.w,self.seed,self.epochs=name,w,seed,epochs
        self.state=None

    def fit(self,x):
        name,w=self.name,self.w
        if name=='Random':
            self.state=np.random.default_rng(self.seed)
        elif name=='RollingZ':
            self.state=x.std(axis=0,dtype='f8').astype('f4')
            self.state[self.state<1e-8]=1.
        elif name=='PCA':
            model=PCA(n_components=.95,svd_solver='full').fit(x)
            self.state=(model.mean_,model.components_[:37].copy())
        elif name=='iForest':
            self.state=IsolationForest(n_estimators=100,max_samples=256,random_state=self.seed,
                n_jobs=1).fit(past_features(x,w))
        elif name in ('Conv1D','USAD'):
            torch.manual_seed(self.seed)
            self.state=train_net(name,x,w,self.epochs)
        else:
            raise KeyError(name)
        return self

    def weights(self):
        if self.name=='PCA':
            return dict(mu=self.state[0],basis=self.state[1])
        if self.name=='Conv1D':
            return {k:v.detach().numpy() for k,v in self.state.state_dict().items()}
        raise ValueError(self.name)

    def score(self,history,x):
        name,w=self.name,self.w
        assert len(history)>=w
        if name=='Random':
            return self.state.random(len(x)),None
        if name=='PCA':
            mu,basis=self.state
            z=x-mu
            error=np.square(z-(z@basis.T)@basis)
        else:
            joined=np.concatenate([history[-w:],x])
            if name=='iForest':
                return -self.state.score_samples(past_features(joined,w)),None
            if name=='RollingZ':
                prev=windows(joined[:-1],w)
                error=np.empty_like(x)
                for i in range(0,len(x),512):
                    b=prev[i:i+512]
                    med=np.median(b,axis=1)
                    mad=1.4826*np.median(np.abs(b-med[:,None,:]),axis=1,overwrite_input=True)
                    scale=np.where(mad<1e-8,self.state,mad)
                    error[i:i+512]=np.square((x[i:i+512]-med)/scale)
                return np.sqrt(error.sum(1,dtype='f8')),error
            error=deep_error(name,self.state,windows(joined[1:],w))
        return error.mean(1,dtype='f8'),error
