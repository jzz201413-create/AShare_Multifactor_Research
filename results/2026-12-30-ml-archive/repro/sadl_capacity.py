"""Portable NumPy implementation of the isolated SADL-like capacity bridge.
Research adaptation of mathematical definitions from Sun et al., SADL (arXiv:2611.21596), MIT official implementation https://github.com/zju3dv/SADL . This is not the original PyTorch package nor a claim of replication; no data access.
Run: python sadl_capacity.py
"""
import numpy as np
from scipy.special import ndtri
EPS=1e-6; SNR=9.; RIDGE=.001
def excitation(h,grad=False):
    n,d=h.shape;c=h-h.mean(0);cov=c.T@c/n;e=max(np.mean(h*h),EPS);a=np.eye(d)+SNR*cov/e; norm=d*np.log1p(SNR)
    val=float(np.clip(np.linalg.slogdet(a)[1]/norm,0,1))
    if not grad:return val
    inv=np.linalg.inv(a);g=2*SNR/(n*e)*(c@inv)
    if np.mean(h*h)>EPS:g-=2*SNR/(n*d*e*e)*np.trace(inv@cov)*h
    return val,g/norm
def canonical(h,z,grad=False):
    n,dh=h.shape;dz=z.shape[1];hc=h-h.mean(0);zc=z-z.mean(0);ch=hc.T@hc/n;cz=zc.T@zc/n;cross=hc.T@zc/n
    ah=ch+RIDGE*max(np.trace(ch)/dh,EPS)*np.eye(dh);az=cz+RIDGE*max(np.trace(cz)/dz,EPS)*np.eye(dz);zi=np.linalg.inv(az)
    b=ah+SNR*cross@zi@cross.T;norm=min(dh,dz)*np.log1p(SNR)
    val=float(np.clip((np.linalg.slogdet(b)[1]-np.linalg.slogdet(ah)[1])/norm,0,1))
    if not grad:return val
    bi=np.linalg.inv(b);ai=np.linalg.inv(ah);u=bi-ai;v=2*SNR*bi@cross@zi
    if np.trace(ch)/dh>EPS:u=u+RIDGE*np.trace(u)/dh*np.eye(dh)
    g=(2*hc@u+zc@v.T)/(n*norm)
    return val,g
def vis(z,dirs):
    n,d=z.shape;mu=z.mean(0);c=z-mu;sd=np.sqrt(np.maximum((c*c).mean(0),EPS));nn=c/sd
    scale=((sd-1)**2).mean(); center=(mu*mu).mean(); pr=nn@dirs
    ix=np.argsort(pr,axis=0);order=np.take_along_axis(pr,ix,axis=0); q=ndtri((np.arange(n)+.5)/n)[:,None]
    err=order-q;shape=np.mean(err**2)
    gpr=np.zeros_like(pr);np.put_along_axis(gpr,ix,2*err/err.size,axis=0);gn=(gpr@dirs.T)/sd;gn-=gn.mean(0)
    gs=2*(sd-1)*c/(n*d*sd);gs[:,(c*c).mean(0)<=EPS]=0
    g=gs+gn+2*mu/(n*d)
    return float(scale+center+shape),g
def demand(z,dval,d0):return float(np.sqrt(np.clip(1-dval/d0,0,1)*excitation(z)))
def bridge(h,z,q,grad=False):
    e,ge=excitation(h,True);c,gc=canonical(h,z,True);k,g=(e,ge)if e<=c else(c,gc);gap=max(0,np.log(q+EPS)-np.log(k+EPS))
    return (gap*gap,-2*gap*g/(k+EPS),q,k,e,c) if grad else gap*gap
def audit():
    r=np.random.default_rng(38000);h=r.normal(size=(19,4))*.12+.5;z=r.normal(size=(19,4));errs={}
    for name,f in [('excitation',lambda a:excitation(a,True)),('canonical',lambda a:canonical(a,z,True)),('bridge',lambda a:bridge(a,z,.9,True)[:2])]:
        v,g=f(h);p=r.normal(size=h.shape);p/=np.linalg.norm(p);num=(f(h+1e-5*p)[0]-f(h-1e-5*p)[0])/(2e-5);ana=float((g*p).sum());errs[name]=abs(num-ana)
    assert max(errs.values())<1e-5,errs
    const=np.ones((19,4));zero=np.zeros_like(const); assert excitation(const)<1e-12 and canonical(const,zero)<1e-12 and bridge(const,zero,0.)==0.
    assert bridge(h,z,0.)==0; assert bridge(h,z,.9)>0
    return errs

if __name__=="__main__":
    print(audit())
