import copy,inspect,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import mne,numpy as np,torch
from neuralduck.eeg_stream import read_stream,training_windows,continuous_windows,CLASS_NAMES
from neuralduck.human_rest_experiment import fit_neural,predict,assemble_training,load_artifact
from neuralduck.rest_control import RestGate,class_metrics,summarize_commands

class HumanRestTests(unittest.TestCase):
 def fixture(self):
  rng=np.random.default_rng(44);raw=mne.io.RawArray(rng.normal(0,1e-5,(64,3840)),mne.create_info([f'E{i}' for i in range(64)],160,'eeg'),verbose=False);raw.set_annotations(mne.Annotations(np.arange(6)*4,[4]*6,['T0','T1','T0','T2','T0','T1']));return raw
 def test_stream_parity_cache_and_future_causality(self):
  raw=self.fixture()
  with tempfile.TemporaryDirectory() as td:
   root=Path(td);p=root/'first.edf';p.write_bytes(b'first')
   with patch('neuralduck.eeg_stream.mne.io.read_raw_edf',side_effect=lambda *a,**k:raw.copy()):s=read_stream(p,2,4,root/'cache');cached=read_stream(p,2,4,root/'cache')
   self.assertFalse(s['cache_hit']);self.assertTrue(cached['cache_hit']);np.testing.assert_array_equal(s['electrodes'],cached['electrodes'])
   future=raw.copy();future._data[:,960:]+=np.random.default_rng(8).normal(0,.001,(64,2880));p2=root/'future.edf';p2.write_bytes(b'future')
   with patch('neuralduck.eeg_stream.mne.io.read_raw_edf',side_effect=lambda *a,**k:future.copy()):changed=read_stream(p2,2,4,root/'cache')
   np.testing.assert_array_equal(s['electrodes'][:,:960],changed['electrodes'][:,:960]);self.assertFalse(np.array_equal(s['electrodes'][:,960:],changed['electrodes'][:,960:]))
   x,ends,y,stable,quality=continuous_windows(s);np.testing.assert_array_equal(x[0],s['electrodes'][:,:320]);self.assertEqual(ends[0],320);self.assertLess(ends[-1],3840);self.assertEqual(set(y),{0,1,2})
 def test_unlabeled_edf_padding_is_explicit_and_never_rest(self):
  raw=self.fixture();data=np.pad(raw.get_data(),((0,0),(0,80)));padded=mne.io.RawArray(data,raw.info.copy(),verbose=False);padded.set_annotations(raw.annotations.copy())
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'padding.edf';p.write_bytes(b'padding')
   with patch('neuralduck.eeg_stream.mne.io.read_raw_edf',side_effect=lambda *a,**k:padded.copy()):s=read_stream(p,2,4,Path(td)/'cache')
   self.assertEqual(s['metadata']['n_samples'],3920);self.assertEqual(s['metadata']['evaluation_end_sample'],3840);self.assertEqual(s['metadata']['unlabeled_tail_samples'],80);self.assertLess(continuous_windows(s)[1][-1],3840)
 def test_split_before_windows_and_pure_labels(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'r.edf';p.write_bytes(b'fixture');raw=self.fixture()
   with patch('neuralduck.eeg_stream.mne.io.read_raw_edf',side_effect=lambda *a,**k:raw.copy()):s=read_stream(p,2,4,Path(td)/'cache')
   x,y,rows=training_windows(s);self.assertEqual(x.shape,(18,64,320));self.assertEqual(set(y),{0,1,2})
   for r in rows:
    a=s['metadata']['annotations'][r['trial_id']];self.assertGreaterEqual(r['start_sample'],a['start_sample']+160);self.assertLessEqual(r['end_sample'],a['end_sample']);self.assertEqual(r['end_sample']-r['start_sample'],320)
   s8=dict(s,metadata=dict(s['metadata'],run=8));streams={4:s,8:s8,12:object()};xx,yy,rr=assemble_training(streams,[4,8]);self.assertEqual(len(xx),36);self.assertEqual({r['run'] for r in rr},{4,8})
   with self.assertRaises(ValueError):assemble_training(streams,[4,12])
 def test_supervised_reload_train_only_scaling_and_input_boundary(self):
  torch.set_num_threads(2);rng=np.random.default_rng(17);x=rng.normal(0,1e-5,(6,64,320)).astype('float32');y=np.array([0,1,2,0,1,2]);a=fit_neural(x,y,101,2);a.update(configuration=dict(channels=[f'E{i}' for i in range(64)]),classes=CLASS_NAMES)
  np.testing.assert_array_equal(a['mean'].numpy(),x.mean((0,2),keepdims=True));self.assertEqual(a['parameters'],27987);self.assertNotIn('labels',inspect.signature(predict).parameters)
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/'a.pt';torch.save(a,path);p=predict(a,x,a['configuration']['channels'],160);np.testing.assert_allclose(p,predict(load_artifact(path),x,a['configuration']['channels'],160),atol=0,rtol=0)
  with self.assertRaises(ValueError):predict(a,x,a['configuration']['channels'][::-1],160)
 def test_hysteresis_expiry_and_no_single_window_activation(self):
  g=RestGate(.5);left=[.05,.9,.05];rest=[.9,.05,.05]
  self.assertEqual(g.update(left,320),0);self.assertEqual(g.update(left,336),1);self.assertEqual(g.update(left,400),0);self.assertEqual(g.update(left,416),1);self.assertEqual(g.update(rest,432),1);self.assertEqual(g.update(rest,448),0)
  with self.assertRaises(ValueError):g.update(left,448)
 def test_rest_events_carryover_direction_switch_and_delay(self):
  annotations=[dict(trial_id=0,start_sample=0,end_sample=40,label=0),dict(trial_id=1,start_sample=40,end_sample=80,label=1),dict(trial_id=2,start_sample=80,end_sample=100,label=0)];ends=np.arange(0,100,10);cmd=np.array([0,0,1,2,1,1,0,1,1,0]);r=summarize_commands(annotations,ends,cmd,100,sampling_hz=10)
  self.assertEqual(r['false_rest_events'],2);self.assertEqual(r['carryover_rest_events'],1);self.assertEqual(r['new_rest_events'],1);self.assertEqual(r['established_new_rest_events'],1);self.assertEqual(r['rest_seconds'],6);self.assertEqual(r['established_rest_seconds'],2);self.assertEqual(r['rest_command_occupancy'],.5);self.assertEqual(r['correct_command_occupancy'],.75);self.assertEqual(r['interruptions'],1);self.assertEqual(r['movements'][0]['delay_seconds'],0);self.assertEqual(r['timely_sustained_stop_fraction'],.5)
 def test_stop_reactivation_misses_partial_rest_and_always_rest(self):
  ends=np.arange(0,100,10);a=[dict(trial_id=0,start_sample=0,end_sample=100,label=0)];r=summarize_commands(a,ends,np.array([0,0,0,0,1,0,0,0,0,0]),100,10);self.assertFalse(r['rests'][0]['timely_sustained'])
  a=[dict(trial_id=0,start_sample=0,end_sample=40,label=0),dict(trial_id=1,start_sample=40,end_sample=70,label=1),dict(trial_id=2,start_sample=70,end_sample=100,label=2)];r=summarize_commands(a,ends[2:],np.zeros(8,dtype=int),100,10);self.assertEqual(r['rest_seconds'],2);self.assertEqual(r['eligible_stop_episodes'],0);self.assertEqual(r['missed_movement_episodes'],2);self.assertIsNone(r['delay_p95_seconds']);self.assertAlmostEqual(class_metrics([0,1,2],[0,0,0])['balanced_accuracy'],1/3)
if __name__=='__main__':unittest.main()
