"""Scientific invariants of the final D intervention, without fitting any weights."""
import numpy as np,torch
from .objective import sample,loss,quality_target
from .common import identities

def core_checks():
    ids=np.asarray([0,1,2,-1,-1,-2]);conf=np.asarray([.9,.8,.7,.6,.5,.4]);biou=np.asarray([.2,.8,.9,-1,-1,-1]);area=np.asarray([10,10,10,20,0,5])
    chosen=sample(ids,conf,biou,area,4,2,np.random.default_rng(42),'D',.5)
    assert len(chosen)==len(set(chosen))==4 and not np.any(ids[chosen]<-1)
    # Two foreground slots round the 0.25 hard quota to zero. The two
    # background slots still include one hard and one ordinary candidate.
    assert set(chosen) == {1, 2, 3, 4}
    boxes=np.asarray([[0,0,10,10],[100,100,110,110]],np.float32);gt=boxes[:1]
    assert identities(boxes,gt).tolist()==[0,-1]
    logits=torch.full((2,1,16,16),.5,requires_grad=True);scores=torch.zeros((2,1),requires_grad=True);target=torch.zeros_like(logits);target[0,:,2:12,2:12]=1
    total,_=loss(logits,scores,target,dict(background_weight=.25,quality_weight=.1),'D');total.backward()
    assert torch.isfinite(total) and logits.grad.abs().sum()>0 and scores.grad.abs().sum()>0
    assert quality_target(torch.zeros_like(target),target).shape==(2,)
    print('PASS: final D hard-error sampler, duplicate/ambiguity protection, finite mask/quality gradients',flush=True)
