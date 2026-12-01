import tempfile,unittest
from pathlib import Path
import numpy as np
from neuralduck.eeg_workspace import WorkspaceReplay
from neuralduck.model_package import export,load
from neuralduck.stream_input import StreamingDecoder
from neuralduck.human_eeg_benchmark import ROOT
class StreamingTest(unittest.TestCase):
 def test_package_stream_parity_and_fault(self):
  checkpoint=ROOT/'artifacts/human-rest/6d35dacdca3644a19105a743298c63a1/development-2-one_run-cnn-101.pt'
  r=WorkspaceReplay(checkpoint,next((ROOT/'data').rglob('S002R12.edf')))
  with tempfile.TemporaryDirectory() as tmp:
   a,m=load(export(checkpoint,Path(tmp)/'package'))
   import mne
   raw=mne.io.read_raw_edf(r.recording,preload=True,verbose=False);x=raw.get_data()[:,:640]
   outputs=[]
   for block in (16,73,640):
    d=StreamingDecoder(a,m['configuration']['channels']);rows=[]
    for start in range(0,640,block):rows+=d.feed(x[:,start:start+block],start)
    outputs.append(rows)
   for rows in outputs:
    np.testing.assert_allclose(np.array([v['probabilities'] for v in rows]),r.probabilities[:len(rows)],atol=2e-6)
   d.disconnect()
   with self.assertRaises(ValueError):d.feed(x[:,:16],640)
   self.assertEqual(d.command,0)
   d.reset()
   with self.assertRaises(ValueError):d.feed(x[:,:16],5)
   self.assertFalse(d.connected)
   with self.assertRaises(ValueError):StreamingDecoder(a,list(reversed(m['configuration']['channels'])))
