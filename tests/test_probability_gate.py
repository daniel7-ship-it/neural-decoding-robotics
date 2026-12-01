import unittest,numpy as np
from neuralduck.rest_scoring import summarize_commands
from neuralduck.rest_control import summarize_commands as legacy
from neuralduck.probability_gate import ProbabilityGate,replay
class VersionedStopTests(unittest.TestCase):
 def score(self,values,ends=None,start=0):
  ends=np.arange(len(values))*16 if ends is None else np.array(ends);return summarize_commands([dict(trial_id=0,start_sample=start,end_sample=1600,label=0)],ends,np.array(values),1600)
 def test_stop_cases(self):
  for values,expected in [([0,0,0],True),([0,1,0,0],True),([1,1,1],False)]:self.assertEqual(self.score(values)['rests'][0]['timely_sustained'],expected)
  self.assertFalse(self.score([0,1,0],[0,160,320])['rests'][0]['timely_sustained']);self.assertFalse(self.score([0,0,1],[0,160,320])['rests'][0]['timely_sustained'])
 def test_partial_and_boundary(self):
  self.assertEqual(self.score([0,0],ends=[16,32])['eligible_stop_episodes'],0)
  a=[dict(trial_id=0,start_sample=0,end_sample=32,label=1),dict(trial_id=1,start_sample=32,end_sample=160,label=0)];r=summarize_commands(a,[0,16,32],[1,1,0],160);self.assertEqual(r['rests'][0]['delay_seconds'],0.)
 def test_legacy_exact(self):
  a=[dict(trial_id=0,start_sample=0,end_sample=160,label=0)];self.assertEqual(summarize_commands(a,[0,16,32],[0,1,0],160,version='v1'),legacy(a,[0,16,32],[0,1,0],160))
class GateTests(unittest.TestCase):
 def test_entry_retain_reverse_stop_reset(self):
  g=ProbabilityGate();left=[.1,.8,.1];right=[.1,.1,.8]
  self.assertEqual(g.update(left,0),0);self.assertEqual(g.update(left,16),1);self.assertEqual(g.update([.2,.55,.25],32),1)
  g.update(right,48);self.assertEqual(g.update(right,64),2);self.assertEqual(g.update([.7,.2,.1],80),0);g.reset();self.assertEqual(g.update(left,0),0)
 def test_expiry_and_causal_prefix(self):
  p=np.array([[.1,.8,.1]]*6);ends=np.arange(6)*16;config=dict(enter=.65,retain=.5,rest=.5)
  np.testing.assert_array_equal(replay(p,ends,config)[:3],replay(p[:3],ends[:3],config));g=ProbabilityGate();g.update(p[0],0);g.update(p[1],16);self.assertEqual(g.update(p[2],100),0)
 def test_invalid_inputs(self):
  with self.assertRaises(ValueError):ProbabilityGate().update([1,2,3,4],0)

class ReplayTests(unittest.TestCase):
 def test_reset_completion_order_and_electrode_probability_only_contract(self):
  from neuralduck.probability_gate import ProbabilityReplay
  probabilities=np.array([[.1,.8,.1]]*4);ends=[0,16,32,48];engine=ProbabilityReplay(probabilities,ends,dict(enter=.65,retain=.5,rest=.5));events=[engine.step() for _ in ends]
  self.assertEqual([r['end_sample'] for r in events],ends);self.assertEqual([r['command'] for r in events],[0,1,1,1])
  with self.assertRaises(StopIteration):engine.step()
  engine.reset();self.assertEqual(engine.step(),events[0])
  with self.assertRaises(TypeError):ProbabilityReplay(probabilities,ends,labels=[0]*4)
 def test_replay_input_is_snapshot(self):
  from neuralduck.probability_gate import ProbabilityReplay
  p=np.array([[.1,.8,.1]]*2);engine=ProbabilityReplay(p,[0,16]);p[:]=[1,0,0];engine.step();self.assertEqual(engine.step()['command'],1)

class ExpiredRetentionTests(unittest.TestCase):
 def test_expired_command_cannot_use_lower_retention_threshold(self):
  gate=ProbabilityGate();high=[.1,.8,.1];low=[.2,.55,.25]
  gate.update(high,0);gate.update(high,16)
  self.assertEqual(gate.update(low,100),0)
  self.assertEqual(gate.update(high,116),0)
  self.assertEqual(gate.update(high,132),1)
