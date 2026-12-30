import json, time, hashlib
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
seeds=[36013,36029,36047,36061,36083,36107]
scenarios={'independent':(.6,.98,False),'shared':(.6,.98,True),'reverse':(.98,.6,True),'null':(0.,.98,True)}
names=['self','cross1','cross8','crossdiff']
def gen(r,n,pu,pv,shared,qx,qy):
    p=np.array([pu,pv,pv,0.,0.]); h=np.empty((n,128,5)); h[:,0]=r.normal(size=(n,5))
    for i in range(1,128): h[:,i]=h[:,i-1]*p+r.normal(size=(n,5))*np.sqrt(1-p*p)
    x=h[:,:,[0,1,3]]@qx+r.normal(0,.08,(n,128,3))
    y=h[:,:,[0,1 if shared else 2,4]]@qy+r.normal(0,.08,(n,128,3))
    return h,x,y
def flat(a):return a.reshape(-1,a.shape[-1])
def fitwhite(a):
    a=flat(a);m=a.mean(0);c=(a-m).T@(a-m)/len(a)
    s,v=np.linalg.eigh(c);return m,(v/np.sqrt(np.maximum(s,1e-8)))@v.T
def cov(a,b):return a.T@b/len(a)
def align(a,b,j):return cov(flat(a[:,:-8]),flat(b[:,j:j+a.shape[1]-8]))
def top(a):return np.linalg.svd(a,full_matrices=False)[0][:,0]
def reg(a,b,t):
    a=np.asarray(a); t=np.asarray(t); z=np.c_[np.ones(len(a)),a]; zz=np.c_[np.ones(len(t)),t]
    return zz@np.linalg.solve(z.T@z+1e-7*np.eye(z.shape[1]),z.T@b)
def corr(x,y):return float(abs(np.corrcoef(x,y)[0,1]))
def run(seed,label,param):
    pu,pv,shared=param
    r=np.random.default_rng(np.random.SeedSequence([seed,0]));qx=np.linalg.qr(r.normal(size=(3,3)))[0];qy=np.linalg.qr(r.normal(size=(3,3)))[0]
    h,x,y=gen(np.random.default_rng(np.random.SeedSequence([seed,1])),80,pu,pv,shared,qx,qy)
    ht,xt,yt=gen(np.random.default_rng(np.random.SeedSequence([seed,2])),40,pu,pv,shared,qx,qy)
    mx,wx=fitwhite(x);my,wy=fitwhite(y)
    X=(x-mx)@wx;Y=(y-my)@wy;T=(xt-mx)@wx
    A=align(X,X,1); e,v=np.linalg.eigh((A+A.T)/2);s=v[:,np.argmax(np.abs(e))]
    C1=align(X,Y,1);C8=align(X,Y,8)
    basis=dict(self=s,cross1=top(C1),cross8=top(C8),crossdiff=top(C1-C8))
    tr=h[:,1:,0].ravel(); test=ht[:,1:,0].ravel(); vv=ht[:,1:,1].ravel(); var=tr.var()
    raw=reg(flat(X[:,:-1]),tr,flat(T[:,:-1])); oracle=pu*ht[:,:-1,0].ravel()
    rows=[]
    for name,w in basis.items():
        z=(X@w); t=(T@w); a=z[:,:-1].ravel(); a1=z[:,1:].ravel(); b=t[:,:-1].ravel(); b1=t[:,1:].ravel()
        pred=reg(a[:,None],tr,b[:,None]);rho=float(a@a1/(a@a))
        rows.append(dict(seed=seed,scenario=label,model=name,target_mse=float(np.mean((pred-test)**2)/var),variance=float(b.var()),corrU=corr(b,test),corrV=corr(b,vv),latent_mse=float(np.mean((rho*b-b1)**2)/a1.var()),raw_mse=float(np.mean((raw-test)**2)/var),oracle_mse=float(np.mean((oracle-test)**2)/var)))
    return rows
def main():
    for line in (D/'FROZEN.sha256').read_text().splitlines():
        sha,name=line.split('  ',1); assert hashlib.sha256((D/name).read_bytes()).hexdigest()==sha
    if (D/'RESULTS.json').exists():raise RuntimeError('formal run already completed')
    st=time.perf_counter();rows=[row for scenario,p in scenarios.items() for seed in seeds for row in run(seed,scenario,p)]
    summary={}
    for sc in scenarios:
        M={m:[r for r in rows if r['scenario']==sc and r['model']==m] for m in names}
        summary[sc]={m:{k:float(np.median([r[k] for r in M[m]])) for k in ('target_mse','variance','corrU','corrV','latent_mse','raw_mse','oracle_mse')} for m in names}
        def pair(a,b):
            v=[1-x['target_mse']/y['target_mse'] for x,y in zip(M[a],M[b])]
            return dict(median=float(np.median(v)),positive=sum(i>0 for i in v),values=v,gate=bool(np.median(v)>=.2 and sum(i>0 for i in v)>=5))
        summary[sc]['cross1_vs_self']=pair('cross1','self')
        summary[sc]['diff_vs_cross1']=pair('crossdiff','cross1')
    gate1=summary['independent']['cross1_vs_self']['gate']
    gate2=summary['shared']['diff_vs_cross1']['gate'] and not summary['reverse']['diff_vs_cross1']['gate'] and not summary['null']['diff_vs_cross1']['gate']
    result=dict(seeds=seeds,rows=rows,summary=summary,gate1=gate1,gate2=gate2,elapsed_s=time.perf_counter()-st)
    (D/'RESULTS.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
if __name__=='__main__':main()
