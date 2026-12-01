import tempfile,unittest
from pathlib import Path
import numpy as np
from neuralduck.transition_training import create_experiment,transition_pool,matched
class TransitionTrainingTests(unittest.TestCase):
 def stream(self,run=4):
  annotations=[dict(start_sample=i*800,end_sample=(i+1)*800,label=i%3,trial_id=i) for i in range(6)]
  return dict(electrodes=np.tile(np.arange(4800),(64,1)),metadata=dict(run=run,subject=2,sampling_hz=160,annotations=annotations))
 def test_unique_experiments_preserve_artifacts(self):
  with tempfile.TemporaryDirectory() as root:
   a=create_experiment(root);(a/'weights.pt').write_bytes(b'old');b=create_experiment(root);self.assertNotEqual(a,b);self.assertEqual((a/'weights.pt').read_bytes(),b'old')
 def test_causal_boundaries_and_labels(self):
  stream=self.stream();X,y,b=transition_pool(stream)
  for x,label,row in zip(X,y,b):
   self.assertEqual(x[0,-1],row['end_sample']-1);self.assertEqual(x[0,0],row['start_sample']);self.assertEqual(x.shape,(64,320));self.assertEqual(label,stream['metadata']['annotations'][row['trial_id']]['label'])
 def test_matched_counts_and_separation(self):
  arms=matched({4:self.stream(),8:self.stream(8)});a,b=arms['pure'],arms['mixed'];self.assertEqual(a[0].shape,b[0].shape);np.testing.assert_array_equal(a[1],b[1]);self.assertEqual(set(v['run'] for v in b[2]),{4,8});self.assertTrue(any(v.get('transition') for v in b[2]))
 def test_evaluation_recording_rejected(self):
  with self.assertRaises(ValueError):transition_pool(self.stream(12))

 def test_future_samples_cannot_change_earlier_windows(self):
  original=self.stream();a,y,b=transition_pool(original);changed=self.stream();end=b[0]['end_sample'];changed['electrodes'][:,end:]=-999
  c,_,_=transition_pool(changed);np.testing.assert_array_equal(a[0],c[0])
 def test_annotation_boundary_targets(self):
  stream=self.stream();X,y,b=transition_pool(stream)
  row=next((i,r) for i,r in enumerate(b) if r['trial_id']==1 and r['end_sample']==832)
  self.assertEqual(y[row[0]],1);self.assertEqual(X[row[0],0,-1],831)

 def test_real_runner_refuses_existing_before_any_write(self):
  from unittest.mock import patch
  from neuralduck.transition_training_run import main
  with tempfile.TemporaryDirectory() as root:
   folder=Path(root);(folder/'execution-started.json').write_text('old');(folder/'dataset-manifest.json').write_text('preserve')
   with patch('sys.argv',['runner','--experiment',str(folder)]):
    with self.assertRaises(ValueError):main()
   self.assertEqual((folder/'dataset-manifest.json').read_text(),'preserve')

 def test_configuration_controls_are_not_silently_ignored(self):
  from neuralduck.transition_training_run import validate_protocol
  p=dict(subjects=[2,3,4,5,6],seeds=[101,202],training_runs=[4,8],evaluation_run=12,updates=40,architecture=27987,gate=.5)
  validate_protocol(p)
  for key,value in [('updates',41),('gate',.6),('training_runs',[4])]:
   changed=dict(p);changed[key]=value
   with self.assertRaises(ValueError):validate_protocol(changed)

 def test_sampling_and_channel_contract(self):
  stream=self.stream();stream['metadata']['sampling_hz']=128
  with self.assertRaises(ValueError):transition_pool(stream)
  stream=self.stream();stream['electrodes']=stream['electrodes'][:8]
  with self.assertRaises(ValueError):transition_pool(stream)
