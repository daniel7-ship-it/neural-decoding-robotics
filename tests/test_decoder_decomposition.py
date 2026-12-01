import unittest,numpy as np
from neuralduck.decoder_decomposition import decompose
class DecompositionTest(unittest.TestCase):
 def test_binary_and_direction(self):
  p=np.array([[.9,.05,.05],[.1,.8,.1],[.1,.1,.8]]);y=np.array([0,1,2]);r=decompose(p,y,np.array([0,0,2]));self.assertEqual(r['movement_balanced_accuracy'],1);self.assertEqual(r['left_right_conditioned_accuracy'],1);self.assertEqual(r['correct_raw_suppressed_count'],1)
if __name__=='__main__':unittest.main()

class BoundaryTests(unittest.TestCase):
 def test_calibration_boundary_not_double_counted(self):
  p=np.array([[.5,.25,.25],[.2,.5,.3],[.3,.2,.5]]);y=np.array([0,1,2]);r=decompose(p,y,y);self.assertAlmostEqual(r['ece'],.5)
 def test_wrong_direction_survival(self):
  p=np.array([[.1,.8,.1],[.1,.1,.8],[.8,.1,.1]]);y=np.array([0,1,2]);r=decompose(p,y,np.array([1,2,0]));self.assertEqual(r['wrong_raw_movement_count'],2);self.assertEqual(r['wrong_raw_survives_count'],2)
