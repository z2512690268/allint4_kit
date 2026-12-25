# Does the kappa4 sign root p1*=0.7887 (binary model) locate the crossover of E[KL]/E[kappa2/2]
# for multi-class softmax under zero-mean isotropic Gaussian logit noise?
import numpy as np
rng=np.random.default_rng(0)
def ratio(p1,K,sigma,n=20000):
    # clean logits: top-1 prob p1, remaining mass split uniformly over K-1
    rest=(1-p1)/(K-1)
    z0=np.log(np.r_[p1, np.full(K-1,rest)])
    P0=np.exp(z0-z0.max()); P0/=P0.sum()
    dz=rng.normal(0,sigma,(n,K))
    mu=dz@P0
    kl=np.log((np.exp(dz)*P0).sum(1))-mu
    k2=((dz-mu[:,None])**2*P0).sum(1)
    return kl.mean()/(0.5*k2.mean())
for K in (2,4,32):
    for sigma in (0.3,1.0):
        xs=np.linspace(0.30,0.98,35)
        r=np.array([ratio(p,K,sigma) for p in xs])
        cross=[ (xs[i]+xs[i+1])/2 for i in range(len(xs)-1) if (r[i]-1)*(r[i+1]-1)<0]
        print(f"K={K:3d} sigma={sigma}: ratio@0.5={ratio(0.5,K,sigma):.3f} @0.95={ratio(0.95,K,sigma):.3f} crossings(ratio=1) at p1~{np.round(cross,3)}")
