import unittest
from neuralduck.eeg_workspace import WorkspaceReplay
from neuralduck.human_eeg_benchmark import ROOT
class WorkspaceTest(unittest.TestCase):
 def test_actual_recording_reset_log_and_completion(self):
  r=WorkspaceReplay(ROOT/'artifacts/human-rest/6d35dacdca3644a19105a743298c63a1/development-2-one_run-cnn-101.pt',next((ROOT/'data').rglob('S002R12.edf')))
  first=r.step();r.reset();self.assertEqual(first,r.step())
  from neuralduck.rest_control import gate_trace
  expected=gate_trace(r.probabilities,r.ends,.5)
  self.assertEqual(first['command'],int(expected[0]))
  for i in range(1,len(r.ends)):
   row=r.step();self.assertEqual(row['workspace_output_command'],int(expected[i]));self.assertEqual(row['end_sample'],int(r.ends[i]))
  with self.assertRaises(StopIteration):r.step()
  self.assertEqual(len(r.log),len(r.ends))
