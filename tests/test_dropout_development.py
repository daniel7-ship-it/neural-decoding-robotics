import unittest
import numpy as np,torch
from neuralduck.dropout_development import network,inference
class DropoutTest(unittest.TestCase):
 def test_reload_and_frozen_inference(self):
  torch.manual_seed(101);n=network();a=dict(weights=n.state_dict(),mean=torch.zeros(1,64,1),scale=torch.ones(1,64,1));x=np.zeros((2,64,320),dtype='float32');np.testing.assert_array_equal(inference(a,x),inference(a,x));self.assertEqual(sum(p.numel() for p in n.parameters()),27987)
if __name__=='__main__':unittest.main()
