import json,subprocess,unittest
from pathlib import Path
import numpy as np
import torch
from neuralduck.eeg_bandit import ROOT,base_directory,source_identity,training_data,head_from,policy_summary,admissible,train_head,REWARDS
from neuralduck.human_rest_experiment import load_artifact,sha

class BanditArtifactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.out=ROOT/(ROOT/'artifacts/eeg-bandit-current.txt').read_text().strip();cls.rows=json.loads((cls.out/'results.json').read_text());torch.set_num_threads(2)
 def test_all_checkpoints_complete_bound_and_backbone_frozen(self):
  self.assertEqual(len(self.rows),45);self.assertEqual(source_identity(),json.loads((self.out/'source-lock.json').read_text()))
  for row in self.rows:
   p=self.out/row['checkpoint'];a=load_artifact(p);base=ROOT/a['base_checkpoint'];original=load_artifact(base)
   self.assertEqual(sha(p),row['checkpoint_hash']);self.assertEqual(sha(base),a['base_checkpoint_hash'])
   self.assertEqual(a['bandit_protocol_hash'],sha(self.out/'protocol.json'))
   self.assertEqual({w['run'] for w in a['head_training_boundaries']},{4,8})
   self.assertTrue(torch.equal(a['mean'],original['mean']));self.assertTrue(torch.equal(a['scale'],original['scale']))
   for key in a['weights']:
    if not key.startswith('7.'):self.assertTrue(torch.equal(a['weights'][key],original['weights'][key]))
   if row['kind']!='frozen':
    self.assertEqual(len(row['training_curves']),100);self.assertEqual(row['trainable_parameters'],51)
   if row['kind']=='bandit':
    t=np.load(self.out/(p.stem+'-training-trajectories.npz'));self.assertEqual(t['actions'].shape[0],100);self.assertEqual(t['actions'].shape,t['rewards'].shape)
 def test_real_training_reward_replay_and_final_constraints(self):
  row=next(r for r in self.rows if r['subject']==2 and r['seed']==101 and r['kind']=='bandit');a=load_artifact(self.out/row['checkpoint']);original=load_artifact(ROOT/a['base_checkpoint']);f,y,b=training_data(base_directory(),2,original)
  t=np.load(self.out/(Path(row['checkpoint']).stem+'-training-trajectories.npz'))
  np.testing.assert_array_equal(t['rewards'],REWARDS[y.numpy()[None,:],t['actions']].numpy())
  repeated,tr=train_head(original,f,y,'bandit',101,updates=5)
  np.testing.assert_array_equal(np.stack([v['actions'] for v in tr]),t['actions'][:5])
  initial,im=policy_summary(head_from(original),f,y);p,m=policy_summary(head_from(a),f,y);kl=float((p*(p.clamp_min(1e-9).log()-initial.clamp_min(1e-9).log())).sum(1).mean());self.assertTrue(admissible(im,m,kl))
 def test_immutable_run_guard_and_no_go(self):
  before=sha(self.out/'results.json')
  env=__import__('os').environ.copy();env['PYTHONPATH']='src'
  r=subprocess.run([str(ROOT/'.venv/Scripts/python.exe'),'-m','neuralduck.eeg_bandit','run'],cwd=ROOT,env=env,capture_output=True,text=True)
  self.assertNotEqual(r.returncode,0);self.assertIn('already started',r.stderr);self.assertEqual(before,sha(self.out/'results.json'))
  s=json.loads((self.out/'summary.json').read_text());self.assertFalse(s['go']['passed']);self.assertIn('NO-GO',s['decision'])
 def test_report_only_launcher_and_local_resources(self):
  launcher=(ROOT/'Open-EEG-Reward-Report.cmd').read_text().lower();self.assertNotIn(' start ',launcher);self.assertNotIn('eeg_bandit run',launcher)
  before=sha(self.out/'results.json');env=__import__('os').environ.copy();env['PYTHONPATH']='src'
  r=subprocess.run(['cmd','/c',str(ROOT/'Open-EEG-Reward-Report.cmd')],cwd=ROOT,env=env,capture_output=True,text=True);self.assertEqual(r.returncode,0,r.stderr);self.assertEqual(before,sha(self.out/'results.json'))
  html=(self.out/'report.html').read_text(encoding='utf-8')
  import re
  for ref in re.findall(r'(?:href|src)="([^"]+)"',html):
   if not ref.startswith(('https:','#')):self.assertTrue((self.out/ref).is_file(),ref)
  self.assertIn('NO-GO',html);self.assertIn('contextual bandit',html)

if __name__=='__main__':unittest.main()
