import json,unittest
import numpy as np
from pathlib import Path
from neuralduck import human_rest_experiment as h
class RestWeightArtifacts(unittest.TestCase):
 def test_all_available_artifacts_bound_to_recordings_and_training(self):
  out=h.ROOT/(h.ROOT/'artifacts/rest-weight-development-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());rows=json.loads((out/'results.json').read_text())
  self.assertEqual(len(manifest['recordings']),15)
  for row in rows:
   a=h.load_artifact(out/row['checkpoint']);self.assertEqual(a['manifest_hash'],manifest['hash']);self.assertEqual(a['protocol_hash'],h.sha(out/'protocol.json'));self.assertEqual(set(t['run'] for t in a['training_windows']),{4,8})
   self.assertEqual(len(a['configuration']['channels']),64);self.assertEqual(a['classes'],['rest','left','right']);self.assertEqual(row['reload_max_error'],0.)
   if a['kind']=='cnn':
    weights=a['class_weights'].numpy();self.assertTrue(np.isfinite(weights).all());self.assertEqual(a['parameters'],27987)
