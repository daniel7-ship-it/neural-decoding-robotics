import unittest,numpy as np
from neuralduck.meeting_diagnostic import decomposition,oracles
class DiagnosticTest(unittest.TestCase):
 def test_hand_sequence(self):
  t=np.array([0,0,1,1,2,2]);c=np.array([0,1,1,0,1,2]);d=np.array([1,1,1,2,1,2]);r=decomposition(t,c);self.assertEqual(r['rest_unwanted'],.5);self.assertEqual(r['movement_correct'],.5);self.assertEqual(r['movement_missed'],.25);self.assertEqual(r['movement_wrong'],.25)
  m,q=oracles(t,c,d);self.assertTrue(np.all(m[t==0]==0));self.assertTrue(np.all(m[t!=0]!=0));np.testing.assert_array_equal(q[t==0],c[t==0]);np.testing.assert_array_equal(q==0,c==0)
