import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
import torch
from r07_common import rank_order,overlap,kendall_w,score_integrated_gradients,score_mean_replacement,score_shift,score_swap,score_frequency_occlusion,faith_curves,matched_dose_control

class SimpleScore(torch.nn.Module):
    def forward(self,x):
        a=x[:,6,:].mean(1).reshape(-1,1);return torch.cat([-a,a],1)

def test_rank():
    a=np.arange(19); assert overlap(a,a)==3
    assert abs(kendall_w([a,a,a,a])-1.0)<1e-12
    assert overlap(a,-a)<=1

def test_attribution():
    rng=np.random.default_rng(42);X=rng.normal(0,1,(3,19,128)).astype('float32');donor=rng.normal(0,1,X.shape).astype('float32')
    model=SimpleScore();mu=np.zeros(19,np.float32);sd=np.ones(19,np.float32)
    arrs=[score_mean_replacement(model,X,mu,sd,'cpu')[0],score_shift(model,X,mu,sd,'cpu')[0],score_swap(model,X,donor,mu,sd,'cpu')[0],score_integrated_gradients(model,X,mu,sd,'cpu',steps=8)]
    for a in arrs: assert a.shape==(19,) and np.isfinite(a).all()
    bands=score_frequency_occlusion(model,X,mu,sd,'cpu');assert len(bands)==95
    f=faith_curves(model,X,mu,sd,'cpu',rank_order(arrs[0]));assert len(f['deletion_curve'])==20
    q,d=matched_dose_control(model,X,donor,mu,sd,'cpu'); assert len(d)==19 and all(len(v)==19 for v in q.values())

if __name__=='__main__':
    test_rank();test_attribution();print('R07 smoke tests PASS')
