import json,os,re,subprocess,unittest
from pathlib import Path
import numpy as np
import torch
from neuralduck.eeg_bandit_backtracking import ROOT,directory,source_identity,train
from neuralduck.human_rest_experiment import load_artifact,sha

class BacktrackingArtifactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(2);cls.out=directory();cls.rows=json.loads((cls.out/'results.json').read_text());cls.protocol=json.loads((cls.out/'protocol.json').read_text())
 def test_complete_budget_provenance_and_original_integrity(self):
  self.assertEqual(len(self.rows),45);self.assertEqual(source_identity(),json.loads((self.out/'source-lock.json').read_text()))
  diagnostics=json.loads((self.out/'proposal-diagnostics.json').read_text());self.assertEqual(len(diagnostics),30);self.assertTrue(all(r['exact_original_head'] for r in diagnostics))
  old=ROOT/self.protocol['old_experiment'];manifest=json.loads((old/'artifact-manifest.json').read_text())
  for model in manifest['models']:self.assertEqual(sha(old/model['file']),model['sha256'])
  for row in self.rows:
   p=self.out/row['checkpoint'];a=load_artifact(p);self.assertEqual(sha(p),row['checkpoint_hash']);self.assertEqual(a['correction_protocol_hash'],sha(self.out/'protocol.json'))
   self.assertTrue(all(b['run'] in [4,8] for b in a['correction_training_boundaries']))
   if row['kind']!='frozen':
    self.assertEqual(row['attempted_gradient_updates'],100);self.assertEqual(row['candidate_checks'],800);self.assertEqual(a['trainable_parameters'],51)
   pack=torch.load(self.out/a['training_feature_cache'],weights_only=True);base=ROOT/pack['base_checkpoint'];self.assertEqual(sha(base),pack['base_sha256']);original=load_artifact(base)
   for k in a['weights']:
    if not k.startswith('7.'):self.assertTrue(torch.equal(a['weights'][k],original['weights'][k]))
  evidence=json.loads((self.out/'independent-verification.json').read_text());self.assertEqual(len(evidence),45);self.assertTrue(all(r['training_constraints_pass'] and r['max_probability_error']==0 for r in evidence))
 def test_training_trajectory_replay_and_frozen_trace_match(self):
  for method in ['supervised','bandit']:
   row=next(r for r in self.rows if r['subject']==2 and r['seed']==101 and r['kind']==method);a=load_artifact(self.out/row['checkpoint']);pack=torch.load(self.out/a['training_feature_cache'],weights_only=True);original=load_artifact(ROOT/pack['base_checkpoint']);repeated,trajectory=train(original,pack['features'],pack['labels'],method,101,updates=3)
   self.assertEqual(repeated['correction_curves'],row['training_curves'][:3])
   if method=='bandit':
    saved=np.load(self.out/(Path(row['checkpoint']).stem+'-training-trajectories.npz'));np.testing.assert_array_equal(np.stack([t['actions'] for t in trajectory]),saved['actions'][:3])
  old=ROOT/self.protocol['old_experiment']
  for row in [r for r in self.rows if r['kind']=='frozen']:
   a=np.load(self.out/row['trace']);b=np.load(old/row['trace'])
   for key in a.files:np.testing.assert_array_equal(a[key],b[key])
 def test_rerun_guard_and_report_only_launcher(self):
  env=os.environ.copy();env['PYTHONPATH']='src';before=sha(self.out/'results.json')
  bad=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','neuralduck.eeg_bandit_backtracking','run'],cwd=ROOT,env=env,capture_output=True,text=True);self.assertNotEqual(bad.returncode,0);self.assertIn('already started',bad.stderr)
  good=subprocess.run(['cmd','/c',str(ROOT/'Open-EEG-Backtracking-Report.cmd')],cwd=ROOT,env=env,capture_output=True,text=True);self.assertEqual(good.returncode,0,good.stderr);self.assertEqual(before,sha(self.out/'results.json'))
  html=(self.out/'report.html').read_text(encoding='utf-8')
  for ref in re.findall(r'(?:href|src)="([^"]+)"',html):
   if not ref.startswith(('https:','#')):self.assertTrue((self.out/ref).is_file(),ref)
  launcher=(ROOT/'Open-EEG-Backtracking-Report.cmd').read_text().lower();self.assertNotIn(' start ',launcher);self.assertNotIn('backtracking run',launcher)

if __name__=='__main__':unittest.main()
