import unittest
from test_backward_runtime import Viewer,Decoder
from neuralduck.interactive_demo import DemoRuntime
from neuralduck.microduck import create_simulation,MicroduckPolicy
from neuralduck.demo import ROOT,RESEARCH
class HumanBridgeTest(unittest.TestCase):
 def test_gated_command_applied_and_stop_overrides(self):
  m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml')
  r=DemoRuntime(m,d,MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx'),Decoder())
  for task,command,expected in [('turn',1,(0.,0.,1.4)),('turn',2,(0.,0.,-1.4)),('forward_backward',1,(-.4,0.,0.)),('forward_backward',2,(.3,0.,0.)),('turn',0,(0.,0.,0.))]:
   r.apply_eeg(command,task);r.step(Viewer());self.assertEqual(r.applied,expected)
  r.emergency_stop();r.apply_eeg(2,'forward_backward');r.step(Viewer());self.assertEqual(r.applied,(0.,0.,0.))

 def test_expiry_and_rejected_input_clear_commands(self):
  import time
  m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml')
  r=DemoRuntime(m,d,MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx'),Decoder())
  r.apply_eeg(1);r.external_deadline=time.perf_counter()-1;r.step(Viewer());self.assertEqual(r.applied,(0.,0.,0.))
  for command,task,p in [(3,'turn',None),(1,'bad',None),(1,'turn',[float('nan'),0,1]),(1,'turn',[1,1,1])]:
   r.apply_eeg(1)
   with self.assertRaises(ValueError):r.apply_eeg(command,task,p)
   r.step(Viewer());self.assertEqual(r.applied,(0.,0.,0.))
 def test_resume_cannot_reuse_latched_eeg(self):
  m,d,b=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml')
  r=DemoRuntime(m,d,MicroduckPolicy(m,d,b,ROOT/'models/velstand.onnx'),Decoder())
  r.apply_eeg(1);r.emergency_stop();r.apply_eeg(2,'forward_backward');r.resume();r.step(Viewer());self.assertEqual(r.applied,(0.,0.,0.))
