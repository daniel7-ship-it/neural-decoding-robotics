import copy,unittest
import numpy as np
import torch
from neuralduck.eeg_bandit_backtracking import SCALES,candidates,train
from neuralduck.eeg_bandit import policy_summary,admissible,head_from
from neuralduck.human_rest_experiment import architecture
from neuralduck.eeg_bandit_diagnostics import probability_diagnostics

class BacktrackingTests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def test_largest_safe_step_all_candidates_same_constraints(self):
  head=torch.nn.Linear(16,3)
  with torch.no_grad():head.weight.zero_();head.bias.zero_();head.weight[:,:3]=torch.eye(3)*2
  f=torch.eye(16)[:3].repeat(4,1);y=torch.tensor([0,1,2]*4);reference,initial=policy_summary(head,f,y);before=copy.deepcopy(head.state_dict());proposed=copy.deepcopy(before);proposed['bias'][0]+=5
  chosen,checks=candidates(head,before,proposed,f,y,reference,initial)
  self.assertEqual(len(checks),8);self.assertEqual([c['scale'] for c in checks],SCALES)
  self.assertFalse(checks[0]['accepted_by_constraints']);self.assertIsNotNone(chosen)
  first=next(c for c in checks if c['accepted_by_constraints']);self.assertGreater(first['scale'],0);self.assertLess(first['scale'],1)
  for k in before:torch.testing.assert_close(chosen[k],before[k]+first['scale']*(proposed[k]-before[k]),rtol=0,atol=0)
  head.load_state_dict(chosen);p,m=policy_summary(head,f,y);kl=float((p*(p.log()-reference.log())).sum(1).mean());self.assertTrue(admissible(initial,m,kl))
 def test_rejected_all_does_not_choose_unsafe_step(self):
  head=torch.nn.Linear(16,3);f=torch.eye(16)[:3].repeat(4,1);y=torch.tensor([0,1,2]*4);ref,initial=policy_summary(head,f,y);before=copy.deepcopy(head.state_dict());proposal=copy.deepcopy(before);proposal['bias'][0]+=1e6
  chosen,checks=candidates(head,before,proposal,f,y,ref,initial);self.assertIsNone(chosen);self.assertEqual(len(checks),8)
 def test_deterministic_training_budget_and_frozen_weights(self):
  torch.manual_seed(12);a=dict(weights=architecture().state_dict());f=torch.randn(18,16);y=torch.tensor([0,1,2]*6)
  one,t1=train(a,f,y,'bandit',101,updates=4);two,t2=train(a,f,y,'bandit',101,updates=4)
  self.assertEqual(len(one['correction_curves']),4);self.assertEqual(sum(len(c['candidates']) for c in one['correction_curves']),32)
  for k,v in one['weights'].items():
   self.assertTrue(torch.equal(v,two['weights'][k]))
   if not k.startswith('7.'):self.assertTrue(torch.equal(v,a['weights'][k]))
  np.testing.assert_array_equal(t1[0]['actions'],t2[0]['actions'])
  with self.assertRaises(ValueError):train(a,f,y,'bandit',101,updates=101)
 def test_probability_bins_include_one_and_brier(self):
  p=np.eye(3);y=np.arange(3);d=probability_diagnostics(y,p)
  self.assertEqual(d['brier'],0.);self.assertAlmostEqual(d['ece10'],0.);self.assertEqual(sum(b['n'] for b in d['bins']),3)

if __name__=='__main__':unittest.main()
