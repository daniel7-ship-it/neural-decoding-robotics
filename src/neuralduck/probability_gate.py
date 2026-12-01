"""Probability-only hysteresis gate shared by batch scoring and replay."""
import numpy as np
from .rest_control import RestGate
class ProbabilityGate:
 def __init__(self,enter=.65,retain=.5,rest=.5):
  if not 0<=retain<=enter<=1 or not 0<=rest<=1:raise ValueError('Invalid gate settings')
  self.enter,self.retain,self.rest=enter,retain,rest;self.reset()
 def reset(self):self.base=RestGate(self.enter)
 def update(self,probabilities,end_sample):
  p=np.asarray(probabilities)
  if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-5):raise ValueError('Invalid probabilities')
  expired=(self.base.last_seen is not None and end_sample-self.base.last_seen>self.base.expiry) or (self.base.command and end_sample-self.base.last_confirmation>self.base.expiry)
  self.base.threshold=self.retain if self.base.command and not expired and int(p.argmax())==self.base.command else self.enter
  value=self.base.update(p,end_sample)
  if p[0]>=self.rest:self.base.command=0;self.base.pending=0;self.base.count=0;value=0
  return value

class ProbabilityReplay:
 """Step saved electrode-decoder probabilities through the exact offline gate.

 No annotations or labels are accepted. One call advances one observed decision;
 reset clears both command history and recording position.
 """
 def __init__(self,probabilities,ends,config=None):
  self.probabilities=np.array(probabilities,copy=True);self.ends=np.array(ends,copy=True)
  if self.probabilities.ndim!=2 or self.probabilities.shape[1]!=3 or self.ends.shape!=(len(self.probabilities),) or np.any(np.diff(self.ends)<=0):raise ValueError('Invalid replay recording')
  self.config=dict(config) if config is not None else None;self.reset()
 def reset(self):
  self.index=0;self.gate=RestGate(.5) if self.config is None else ProbabilityGate(**self.config)
 def step(self):
  if self.index==len(self.ends):raise StopIteration
  i=self.index;command=self.gate.update(self.probabilities[i],int(self.ends[i]));self.index+=1
  return dict(end_sample=int(self.ends[i]),command=int(command))

def replay(probabilities,ends,config):
 engine=ProbabilityReplay(probabilities,ends,config)
 return np.array([engine.step()['command'] for _ in ends],dtype='int64')
