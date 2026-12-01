import unittest,numpy as np
from neuralduck.rest_cost import rest_adjust,feasible
class CostTests(unittest.TestCase):
 def test_zero_identity_and_direction_ratio(self):
  p=np.array([[.2,.3,.5],[.8,.1,.1]]);np.testing.assert_allclose(rest_adjust(p,0),p);q=rest_adjust(p,1);self.assertTrue(np.all(q[:,0]>p[:,0]));np.testing.assert_allclose(q[:,1]/q[:,2],p[:,1]/p[:,2]);np.testing.assert_allclose(q.sum(1),1)
 def test_invalid_rejected(self):
  for p,c in [(np.array([[1,1,1]]),0),(np.array([[.5,.2,.3]]),-1)]:
   with self.assertRaises(ValueError):rest_adjust(p,c)
 def test_always_rest_fails(self):
  self.assertFalse(feasible({'classification':{'recall':[1,0,0]},'command':{'rest_command_occupancy':0,'timely_movement_fraction':0,'timely_sustained_stop_fraction':1}}))
