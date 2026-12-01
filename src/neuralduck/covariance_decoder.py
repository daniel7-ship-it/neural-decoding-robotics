"""Bounded pyRiemann decoder. No labels/target state at inference.

Uses installed BSD-3-Clause pyRiemann; no vendored upstream source.
"""
import copy
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from pyriemann.estimation import Covariances
from pyriemann.classification import MDM
from pyriemann.tangentspace import TangentSpace

def covariance_pipeline(kind):
 if kind=='mdm':classifier=MDM(metric='riemann',n_jobs=1)
 elif kind=='tangent_logistic':classifier=make_pipeline(TangentSpace(metric='riemann',tsupdate=False),LogisticRegression(C=1.,max_iter=500,solver='lbfgs',random_state=401))
 else:raise ValueError('Unsupported locked covariance candidate')
 return make_pipeline(Covariances(estimator='lwf'),classifier)

class CovarianceDecoder:
 def __init__(self,kind,configuration):
  self.kind=kind;self.configuration=copy.deepcopy(configuration);self.pipeline=covariance_pipeline(kind)
 def _input(self,x,channels,sampling_hz):
  c=self.configuration
  if list(channels)!=c['channels'] or sampling_hz!=c['sampling_hz']:raise ValueError('Input contract mismatch')
  shape=(len(c['channels']),int(sampling_hz*c['window']['duration_seconds']))
  if not isinstance(x,np.ndarray) or x.ndim!=3 or not len(x) or x.shape[1:]!=shape or not np.isfinite(x).all():raise ValueError('Invalid electrode windows')
  return x.astype('float64')*1e6
 def fit(self,training_electrodes,training_labels):
  x=self._input(training_electrodes,self.configuration['channels'],self.configuration['sampling_hz']);y=np.asarray(training_labels)
  if len(y)!=len(x) or set(np.unique(y))!={0,1}:raise ValueError('Both binary training labels required')
  self.pipeline.fit(x,y);return self
 def predict_proba(self,electrodes,channels,sampling_hz):
  return self.pipeline.predict_proba(self._input(electrodes,channels,sampling_hz))
