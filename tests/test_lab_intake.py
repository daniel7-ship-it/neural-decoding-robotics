import unittest,tempfile,json
from pathlib import Path
import numpy as np
from neuralduck.lab_intake import load_session
class IntakeTests(unittest.TestCase):
 def fixture(self,p,**changes):
  m=dict(subject_id='s',session_id='a',sampling_hz=160,channels=['C3','C4'],reference='Cz',ground='Fpz',units='uV',data_file='recording.npz',layout='channels_by_samples');m.update(changes);(p/'session.json').write_text(json.dumps(m));(p/'events.json').write_text(json.dumps([dict(start_sample=0,end_sample=640,instruction='rest')]));np.savez(p/'recording.npz',samples=np.ones((2,640))*10,timestamps=np.arange(640)/160)
 def test_units_and_channel_order(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p);x,m,e,r=load_session(p);np.testing.assert_allclose(x,1e-5);self.assertEqual(m['channels'],['C3','C4']);self.assertEqual(r['timestamps'],'checked')
 def test_adc_scaling_requires_metadata(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p,units='ADC_counts')
   with self.assertRaises(ValueError):load_session(p)
   self.fixture(p,units='ADC_counts',volts_per_count=[1e-6,2e-6],offset_counts=[1,2]);x,*_=load_session(p);np.testing.assert_allclose(x[:,0],[9e-6,16e-6])
 def test_gap_and_nonfinite_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p);t=np.arange(640)/160;t[320:]+=.1;np.savez(p/'recording.npz',samples=np.zeros((2,640)),timestamps=t)
   with self.assertRaises(ValueError):load_session(p)
   np.savez(p/'recording.npz',samples=np.full((2,640),np.nan))
   with self.assertRaises(ValueError):load_session(p)
 def test_duplicate_channels_and_bad_events(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);self.fixture(p,channels=['C3','C3'])
   with self.assertRaises(ValueError):load_session(p)
   self.fixture(p);(p/'events.json').write_text('[{"start_sample":0,"end_sample":700,"instruction":"rest"}]')
   with self.assertRaises(ValueError):load_session(p)
