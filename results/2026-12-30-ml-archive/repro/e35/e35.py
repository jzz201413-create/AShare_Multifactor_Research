import hashlib, json, pathlib, time, numpy as np
from scipy.linalg import eigh
D=pathlib.Path(__file__).resolve().parent
SEEDS=[35013,35029,35047,35061,35083,35107]
PHI=np.array([.60,.98,0.])
def dat(seed, stream, n, Q):
    rng=np.random.default_rng(np.random.SeedSequence([seed,stream]))
    h=np.empty((n,128,3));h[:,0,:]=rng.normal(size=(n,3))
    for j in range(1,128):
        h[:,j,:]=PHI*h[:,j-1,:]+np.sqrt(1-PHI**2)*rng.normal(size=(n,3))
    x=h@Q + .08*rng.normal(size=h.shape)
    hn=h[:,1:,:].reshape(-1,3); hp=h[:,:-1,:].reshape(-1,3)
    a=x[:,:-1,:].reshape(-1,3); b=x[:,1:,:].reshape(-1,3)
    eps=.15*rng.normal(size=(len(hn),3))
    y=np.column_stack((hn[:,0],hn[:,1],(hn[:,0]+hn[:,1])/np.sqrt(2)))+eps
    return a,b,hp,hn,y
def whit(a):
    m=a.mean(0); vals,vec=eigh(np.cov(a,rowvar=False,bias=True)); return m,(vec*(1/np.sqrt(np.maximum(vals,1e-12))))@vec.T
def unit(v,a):
    return v/max(np.std(a@v),1e-12)
def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])
def ridge(train, target, test):
    a=np.column_stack([np.ones(len(train)),train]); b=np.column_stack([np.ones(len(test)),test]); lam=np.eye(a.shape[1])*1e-6;lam[0,0]=0
    return b@np.linalg.solve(a.T@a+lam,a.T@target)
def fit(seed):
    Q,_=np.linalg.qr(np.random.default_rng(np.random.SeedSequence([seed,0])).normal(size=(3,3)))
    x,x1,h,h1,y=dat(seed,1,80,Q);t,t1,g,g1,ty=dat(seed,2,40,Q)
    m,W=whit(np.vstack([x,x1])); X=(x-m)@W; X1=(x1-m)@W
    A=X.T@X1/len(X); vals,V=eigh((A+A.T)/2)
    wself=W@V[:,np.argmax(np.abs(vals))]
    d=x1-x; md,WD=whit(d); A2=X.T@((d-md)@WD)/len(X); U,s,Vt=np.linalg.svd(A2,full_matrices=False)
    models={'self':wself,'increment':W@U[:,0]}
    C=np.cov(x,rowvar=False,bias=True)
    for i,name in enumerate(('anchor_good','anchor_wrong','anchor_mixed')):
        cv=(x-x.mean(0)).T@(y[:,i]-y[:,i].mean())/len(x)
        models[name]=np.linalg.solve(C+1e-9*np.eye(3),cv)
    target=h1[:,0]; truth=g1[:,0]; var=target.var()
    zref=ridge(x,target,t)
    rows=[]
    for name,w in models.items():
        w=unit(w,x-m)
        z=(x-m)@w; z1=(x1-m)@w; zz=(t-m)@w; zz1=(t1-m)@w
        rho=float(z@z1/(z@z)); yhat=ridge(z[:,None],target,zz[:,None]); st=(zz-zz.mean())/zz.std()
        rows.append(dict(seed=seed,model=name,target_mse=float(np.mean((yhat-truth)**2)/var),latent_mse=float(np.mean((rho*zz-zz1)**2)/np.var(z1)),rho=rho,corr_u_future=corr(zz,truth),corr_v_future=corr(zz,g1[:,1]),corr_white_current=corr(zz,g[:,2]),test_variance=float(zz.var()),excess_kurtosis=float(np.mean(st**4)-3),raw_ridge_mse=float(np.mean((zref-truth)**2)/var),oracle_u_mse=float(np.mean((.60*g[:,0]-truth)**2)/var)))
    return rows
if __name__=='__main__':
    for line in (D/'FROZEN.sha256').read_text(encoding='utf-8').splitlines():
        h,name=line.split('  ',1)
        assert hashlib.sha256((D/name).read_bytes()).hexdigest()==h
    if (D/'RESULTS.json').exists():raise RuntimeError('one formal run already exists')
    start=time.perf_counter(); rows=[r for seed in SEEDS for r in fit(seed)]
    M={k: [r for r in rows if r['model']==k] for k in ('self','increment','anchor_good','anchor_wrong','anchor_mixed')}
    def med(k,a):return float(np.median([r[a] for r in M[k]]))
    improvements=[1-a['target_mse']/b['target_mse'] for a,b in zip(M['anchor_good'],M['self'])]
    wrong=[1-a['target_mse']/b['target_mse'] for a,b in zip(M['anchor_wrong'],M['self'])]
    main1=sum(abs(r['corr_v_future'])>abs(r['corr_u_future']) for r in M['self'])>=5 and med('self','target_mse')>=.90 and med('self','latent_mse')<.12
    main2=np.median(improvements)>=.20 and sum(i>0 for i in improvements)>=5 and not(np.median(wrong)>=.20 and sum(i>0 for i in wrong)>=5)
    summary={name:{k:med(name,k) for k in ('target_mse','latent_mse','test_variance','excess_kurtosis','raw_ridge_mse','oracle_u_mse')}|{'abs_corr_U':float(np.median([abs(r['corr_u_future']) for r in M[name]])),'abs_corr_V':float(np.median([abs(r['corr_v_future']) for r in M[name]])),'abs_corr_white':float(np.median([abs(r['corr_white_current']) for r in M[name]]))} for name in M}
    out=dict(protocol='E35',seeds=SEEDS,rows=rows,summary=summary,main1=bool(main1),main2=bool(main2),correct_paired=improvements,wrong_paired=wrong,elapsed_s=time.perf_counter()-start)
    (D/'RESULTS.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='rows'},ensure_ascii=False,indent=2))
