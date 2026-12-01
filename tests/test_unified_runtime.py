import unittest
import numpy as np
from neuralduck.interactive_demo import DemoRuntime
class DummyRobot:
 def reset(self):pass
class RuntimeTests(unittest.TestCase):
 def runtime(self):
  r=DemoRuntime.__new__(DemoRuntime);import threading
  r.lock=threading.Lock();r.mode='turn';r.intent=0;r.emergency_stopped=False;r.command=None;r.samples=[];r.gate=None;r.probabilities=np.array([1.,0.,0.]);r.robot=DummyRobot();return r
 def test_mode_switch_clears_command_and_history(self):
  r=self.runtime();r.command=object();r.samples=[1,2];r.select('forward_backward',1);self.assertIsNone(r.command);self.assertEqual(len(r.samples),0);self.assertEqual(r.intent,1)
 def test_emergency_latches_until_explicit_resume(self):
  r=self.runtime();r.emergency_stop();r.select('forward_backward',1);self.assertEqual(r.intent,0);self.assertTrue(r.emergency_stopped);r.resume();r.select('forward_backward',1);self.assertEqual(r.intent,1)
