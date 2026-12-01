import unittest,numpy as np
from neuralduck.bilateral_eeg import prepare_channels,task_labels,robot_command
class BilateralTests(unittest.TestCase):
 def test_omitted_channels_cannot_change_output(self):
  x=np.random.default_rng(1).normal(size=(3,640));a=prepare_channels(x,['a','b','c'],['a','b']);x[2]*=100000;np.testing.assert_array_equal(a,prepare_channels(x,['a','b','c'],['a','b']))
 def test_labels_and_commands(self):
  self.assertEqual(task_labels(6)['T1'],1);self.assertLess(robot_command(1)[0],0);self.assertGreater(robot_command(2)[0],0)
  with self.assertRaises(ValueError):task_labels(4)
if __name__=='__main__':unittest.main()
