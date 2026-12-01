import threading, unittest
from unittest.mock import patch
from test_backward_runtime import Decoder, Viewer
from neuralduck.interactive_demo import DemoRuntime
from neuralduck.microduck import create_simulation, MicroduckPolicy
from neuralduck.demo import ROOT, RESEARCH

class RuntimeSynchronizationTests(unittest.TestCase):
 def test_reset_and_switch_serialize_with_step(self):
  m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml')
  robot=MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx'); decoder=Decoder()
  with patch('neuralduck.interactive_demo.SavedElectrodeDecoder',return_value=decoder): runtime=DemoRuntime(m,d,robot,decoder)
  entered=threading.Event();release=threading.Event(); attempted=threading.Event();done=threading.Event();errors=[]
  original=robot.step
  def blocked(command):
   entered.set()
   if not release.wait(3):raise RuntimeError('test release timeout')
   return original(command)
  def physics():
   try:runtime.step(Viewer())
   except Exception as e:errors.append(e)
  def controls():
   attempted.set();runtime.request_reset();runtime.select('forward_backward',2);done.set()
  with patch.object(robot,'step',side_effect=blocked):
   first=threading.Thread(target=physics);first.start();self.assertTrue(entered.wait(3))
   second=threading.Thread(target=controls);second.start();self.assertTrue(attempted.wait(3))
   self.assertFalse(done.is_set());release.set();first.join(3);second.join(3)
  self.assertFalse(errors);self.assertTrue(done.is_set());self.assertTrue(runtime.reset_requested)
  runtime.step(Viewer());self.assertEqual(runtime.applied,(0.,0.,0.));self.assertEqual(runtime.intent,0)
  self.assertTrue(runtime.reset_snapshot['circuit_zero']);self.assertEqual(runtime.reset_snapshot['gate_empty']['count'],0)
