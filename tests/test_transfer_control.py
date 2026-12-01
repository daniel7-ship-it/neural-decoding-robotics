import unittest,numpy as np
from neuralduck.transfer_control import trial_masks
class SplitTest(unittest.TestCase):
 def test_whole_trial_separation(self):
  annotations=[]
  for i in range(30):annotations.append(dict(trial_id=i,label=i%3,start_sample=i*960,end_sample=(i+1)*960))
  s={'electrodes':np.zeros((64,28800),dtype=np.float32),'referenced':np.zeros((64,28800),dtype=np.float32),'metadata':{'sampling_hz':160,'evaluation_end_sample':28800,'annotations':annotations,'configuration':{'quality':{'peak_volts':1,'minimum_ptp_volts':0}}}}
  a,b,c,ids=trial_masks(s);self.assertTrue(a.any() and b.any() and c.any());self.assertFalse(np.any(a&b|b&c|a&c));self.assertEqual(len(ids),30)
