import unittest
from neuralduck.rest_weight_development import train
import numpy as np,torch
class RestWeightTests(unittest.TestCase):
 def test_loss_intervention_and_reload_inputs(self):
  torch.set_num_threads(1);X=np.random.default_rng(1).normal(size=(6,64,320)).astype('float32');y=np.array([0,0,1,1,2,2])
  from unittest.mock import patch
  from neuralduck import human_rest_experiment as h
  original=h.fit_neural
  # The real training path records its actual loss weights.
  a=train(X,y,101,1);b=train(X,y,101,2)
  np.testing.assert_array_equal(a['class_weights'].numpy(),[1,1,1]);np.testing.assert_array_equal(b['class_weights'].numpy(),[2,1,1]);self.assertEqual(a['parameters'],b['parameters'])
  reference=h.fit_neural(X,y,101)
  for key in a['weights']:self.assertTrue(torch.equal(a['weights'][key],reference['weights'][key]))

 def test_unsupported_configuration_fails(self):
  from neuralduck.rest_weight_development import validate_protocol
  protocol=dict(training_runs=[4,8],evaluation_run=12,updates=40,gate_threshold=.5,seeds=[101,202],subjects=[2,3,4,5,6])
  validate_protocol(protocol)
  for key,value in [('updates',41),('gate_threshold',.6),('evaluation_run',8)]:
   changed=dict(protocol);changed[key]=value
   with self.assertRaises(ValueError):validate_protocol(changed)
