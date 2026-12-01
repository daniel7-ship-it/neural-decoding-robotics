import copy,inspect,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import joblib,numpy as np
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from neuralduck.covariance_decoder import CovarianceDecoder
from neuralduck.covariance_experiment import train_cnn,infer

class CovarianceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rng=np.random.default_rng(24);cls.x=rng.normal(size=(12,6,320)).astype('float32')*1e-5;cls.y=np.arange(12)%2
  cls.x[cls.y==0,1]=cls.x[cls.y==0,0]+rng.normal(size=(6,320))*1e-6
  cls.x[cls.y==1,1]=-cls.x[cls.y==1,0]+rng.normal(size=(6,320))*1e-6
  cls.cfg=dict(channels=[str(i) for i in range(6)],sampling_hz=160,window=dict(duration_seconds=2,offset_seconds=1))
 def test_spd_and_train_only_reference(self):
  x=self.x[:8];y=self.y[:8];cov=Covariances(estimator='lwf').transform(x.astype('float64')*1e6);self.assertTrue((np.linalg.eigvalsh(cov)>0).all())
  d=CovarianceDecoder('tangent_logistic',self.cfg).fit(x,y);reference=d.pipeline[-1][0].reference_.copy()
  with patch.object(TangentSpace,'fit',side_effect=AssertionError('No refit on evaluation')):
   p=d.predict_proba(self.x[8:],self.cfg['channels'],160)
  np.testing.assert_array_equal(reference,d.pipeline[-1][0].reference_);self.assertEqual(p.shape,(4,2));self.assertNotIn('labels',inspect.signature(d.predict_proba).parameters)
 def test_roundtrip_and_time_permutation(self):
  for kind in ['mdm','tangent_logistic']:
   d=CovarianceDecoder(kind,self.cfg).fit(self.x,self.y);p=d.predict_proba(self.x,self.cfg['channels'],160);self.assertGreaterEqual((p.argmax(1)==self.y).mean(),.9)
   permutation=np.random.default_rng(2).permutation(320);np.testing.assert_allclose(p,d.predict_proba(self.x[:,:,permutation],self.cfg['channels'],160),atol=1e-6)
   with tempfile.TemporaryDirectory() as td:
    path=Path(td)/'decoder.joblib';joblib.dump(d,path);r=joblib.load(path);np.testing.assert_allclose(p,r.predict_proba(self.x,self.cfg['channels'],160),atol=1e-10)
 def test_invalid_input(self):
  d=CovarianceDecoder('mdm',self.cfg)
  with self.assertRaises(ValueError):d.fit(self.x,np.zeros(12))
  for x,ch,sf in [(self.x,self.cfg['channels'][::-1],160),(self.x,self.cfg['channels'],128),(self.x[:,:,:20],self.cfg['channels'],160),(self.x*np.nan,self.cfg['channels'],160)]:
   with self.assertRaises(ValueError):d.predict_proba(x,ch,sf)
 def test_cnn_training_scaling_uses_train_only(self):
  import torch
  torch.set_num_threads(2);x=np.random.default_rng(7).normal(size=(8,64,320)).astype('float32');v=x[:4]+100;artifact=train_cnn(x,self.y[:8],v,self.y[:4],101,2)
  np.testing.assert_equal(artifact['mean'].numpy(),x.mean((0,2),keepdims=True));self.assertEqual(len(artifact['curves']),2)
if __name__=='__main__':unittest.main()
