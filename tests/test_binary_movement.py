import unittest,numpy as np
from neuralduck.binary_movement import compose,fit,probability
class BinaryTest(unittest.TestCase):
 def test_composition(self):
  p=np.array([[.2,.2,.6],[.7,.2,.1]]);q=np.array([0.,1.]);out=compose(p,q);np.testing.assert_allclose(out.sum(1),1);self.assertEqual(out[0,0],1);self.assertEqual(out[1].argmax(),1)
 def test_training_reload(self):
  import torch
  torch.set_num_threads(2);x=np.random.default_rng(3).normal(size=(6,64,320)).astype('float32');y=np.array([0,1,2,0,1,2]);a=fit(x,y,101);self.assertEqual(len(a['losses']),40);self.assertTrue(np.isfinite(probability(a,x)).all())
