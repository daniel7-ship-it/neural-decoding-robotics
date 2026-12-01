import unittest
from contextlib import nullcontext
import numpy as np
from unittest.mock import patch
from neuralduck.interactive_demo import DemoRuntime
from neuralduck.microduck import create_simulation,MicroduckPolicy
from neuralduck.demo import ROOT,RESEARCH
class Decoder:
 label=0
 def predict_proba(self,x):
  assert x.shape==(48,);p=np.zeros(3);p[self.label]=1;return p
class Viewer:
 def lock(self):return nullcontext()
 def sync(self):pass
class BackwardRuntimeTests(unittest.TestCase):
 def test_predictions_and_latched_stop(self):
  m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml');robot=MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx');stub=Decoder()
  with patch('neuralduck.interactive_demo.SavedElectrodeDecoder',return_value=stub):r=DemoRuntime(m,d,robot,stub)
  r.select('forward_backward',2)
  for _ in range(20):r.step(Viewer())
  self.assertEqual(r.applied,(0.,0.,0.))
  stub.label=2
  for _ in range(20):r.step(Viewer())
  self.assertEqual(r.command.vx,-.4);self.assertEqual(r.applied[0],-.4)
  r.emergency_stop();r.select('forward_backward',1);r.step(Viewer());self.assertEqual(r.applied,(0.,0.,0.));self.assertTrue(r.emergency_stopped)
  r.resume();self.assertIsNone(r.command);self.assertEqual(r.intent,0)
  r.select('turn',1)
  r.request_reset()
  r.step(Viewer())
  self.assertTrue(r.reset_snapshot["circuit_zero"])
  self.assertTrue(r.reset_snapshot["reset_request_cleared"])
  self.assertEqual(r.reset_snapshot["window_count"],0)
  self.assertEqual(r.mode,'turn')
