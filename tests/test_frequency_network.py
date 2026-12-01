import unittest,numpy as np,torch
from neuralduck.frequency_network import network,rewards,qualifies
from neuralduck.feature_benchmark import bandpower
class FrequencyTests(unittest.TestCase):
 def test_parameter_count(self):self.assertEqual(sum(p.numel() for p in network().parameters()),6275)
 def test_frequency_channel_locality(self):
  t=np.arange(320)/160;x=np.zeros((1,64,320));x[0,0]=np.sin(2*np.pi*10*t);f=bandpower(x).reshape(1,3,64);self.assertGreater(f[0,0,0],f[0,1,0]+10);self.assertGreater(f[0,0,0],f[0,0,1]+10)
 def test_volt_scaling_log_power(self):
  rng=np.random.default_rng(8);x=rng.normal(size=(2,64,320))*1e-5;np.testing.assert_allclose(bandpower(2*x)-bandpower(x),np.log(4),atol=5e-6)
 def test_reward_only_training(self):self.assertEqual(rewards(torch.tensor([0,1,2,0,2]),torch.tensor([0,0,0,1,1])).tolist(),[1,-4,-4,-1,-2])
 def test_always_rest_not_qualified(self):self.assertFalse(qualifies({'gated':{'recall':[1,0,0]},'command':{'rest_command_occupancy':0,'timely_movement_fraction':0,'timely_sustained_stop_fraction':1}}))
