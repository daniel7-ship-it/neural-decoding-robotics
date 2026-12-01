import unittest,numpy as np
from neuralduck.bilateral_experiment import network,predict
from neuralduck.bilateral_stream import continuous_windows
from neuralduck.bilateral_eeg import EIGHT
class BilateralPipelineTests(unittest.TestCase):
 def test_parameterized_electrode_contract(self):
  n=network(8);a=dict(kind='cnn',channels=list(EIGHT),weights=n.state_dict(),mean=np.zeros((1,8,1),dtype='float32'),scale=np.ones((1,8,1),dtype='float32'))
  self.assertEqual(predict(a,np.zeros((2,8,320),dtype='float32')).shape,(2,3))
  with self.assertRaises(ValueError):predict(a,np.zeros((2,64,320),dtype='float32'))
 def test_causal_windows(self):
  x=np.tile(np.arange(800,dtype='float32')*1e-8,(8,1));meta=dict(sampling_hz=160,evaluation_end_sample=800,annotations=[dict(start_sample=0,end_sample=800,label=0)],configuration={'quality':{'peak_volts':1,'minimum_ptp_volts':0}})
  s=dict(electrodes=x,referenced=x,metadata=meta);a=continuous_windows(s);x[:,500:]=100;b=continuous_windows(s);np.testing.assert_array_equal(a[0][a[1]<=500],b[0][b[1]<=500]);self.assertEqual(a[0][0,0,-1],319e-8)
import tempfile
from pathlib import Path
from unittest.mock import patch
import mne
from neuralduck.bilateral_stream import read_bilateral_stream
class LoaderIsolationTests(unittest.TestCase):
 def test_real_loader_reference_cache_and_manifest(self):
  names=list(EIGHT)+[f'X{i}' for i in range(56)];data=np.random.default_rng(8).normal(0,1e-6,(64,2000))
  def raw():
   r=mne.io.RawArray(data.copy(),mne.create_info(names,160,'eeg'),verbose=False);r.set_annotations(mne.Annotations([0,4,8],[4,4,4],['T0','T1','T2']));return r
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'source.edf';path.write_bytes(b'deterministic mocked source')
   with patch('neuralduck.bilateral_stream.mne.io.read_raw_edf',side_effect=lambda *a,**k:raw()),patch('neuralduck.bilateral_stream.eegbci.standardize'):
    a=read_bilateral_stream(path,2,6,Path(d)/'a',EIGHT);data[8:]*=10000;b=read_bilateral_stream(path,2,6,Path(d)/'b',EIGHT);c=read_bilateral_stream(path,2,6,Path(d)/'a',EIGHT)
   np.testing.assert_array_equal(a['electrodes'],b['electrodes']);self.assertTrue(c['cache_hit']);self.assertEqual(a['metadata']['configuration']['channels'],list(EIGHT));self.assertEqual(a['metadata']['annotations'][1]['label'],1)
