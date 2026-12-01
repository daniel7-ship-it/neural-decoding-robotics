import unittest
import numpy as np
from neuralduck.interactive_demo import DemoRuntime

class NoiseSeedTests(unittest.TestCase):
 def stream(self,seed):
  runtime=DemoRuntime.__new__(DemoRuntime);runtime.noise_seed=seed
  return runtime._new_stream()
 def test_seed_changes_noise_preserves_anatomy_and_mixing(self):
  a,b,c=self.stream(301),self.stream(302),self.stream(301)
  np.testing.assert_array_equal(a.circuit.recurrent,b.circuit.recurrent)
  np.testing.assert_array_equal(a.electrodes.mixing,b.electrodes.mixing)
  np.testing.assert_array_equal(a.electrodes.gain,b.electrodes.gain)
  x,y,z=a.sample(1,0),b.sample(1,0),c.sample(1,0)
  self.assertFalse(np.array_equal(x,y));np.testing.assert_array_equal(x,z)

 def test_reset_recreates_seeded_circuit(self):
  a,b=self.stream(301),self.stream(301)
  for i in range(50):a.sample(1,i*.01)
  reset=self.stream(301)
  np.testing.assert_array_equal(reset.rates,np.zeros(96))
  np.testing.assert_array_equal(reset.sample(0,0),b.sample(0,0))
