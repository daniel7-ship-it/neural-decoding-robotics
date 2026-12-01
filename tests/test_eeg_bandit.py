import copy,inspect,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from neuralduck.eeg_bandit import architecture,train_head,head_from,extract_features,admissible,REWARDS,sources_for_person

class BanditTests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);torch.manual_seed(14)
  self.a=dict(weights=architecture().state_dict(),mean=torch.zeros(1,64,1),scale=torch.ones(1,64,1))
  self.f=torch.randn(18,16);self.y=torch.tensor([0,1,2]*6)
 def test_reward_costs_and_no_always_rest_reward_optimum(self):
  self.assertEqual(REWARDS.shape,(3,3))
  self.assertTrue(torch.equal(REWARDS.argmax(1),torch.arange(3)))
  self.assertLess(float(REWARDS[0,1]),float(REWARDS[1,0]))
 def test_deterministic_sampled_actions_frozen_backbone_reload(self):
  first,t1=train_head(self.a,self.f,self.y,'bandit',101,updates=5)
  second,t2=train_head(self.a,self.f,self.y,'bandit',101,updates=5)
  self.assertEqual(first['trainable_parameters'],51)
  self.assertEqual(len(t1),5)
  for a,b in zip(t1,t2):
   np.testing.assert_array_equal(a['actions'],b['actions'])
   np.testing.assert_array_equal(a['rewards'],REWARDS[self.y,torch.tensor(a['actions'])].numpy())
  for key,v in first['weights'].items():
   self.assertTrue(torch.equal(v,second['weights'][key]))
   if not key.startswith('7.'):self.assertTrue(torch.equal(v,self.a['weights'][key]))
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'head.pt';torch.save(first,p);loaded=torch.load(p,weights_only=True)
   torch.testing.assert_close(head_from(first)(self.f),head_from(loaded)(self.f),rtol=0,atol=0)
 def test_budgets_and_split_reject_before_data_loading(self):
  for u in [0,101]:
   with self.assertRaises(ValueError):train_head(self.a,self.f,self.y,'bandit',1,updates=u)
  with self.assertRaises(ValueError):sources_for_person(Path('nonexistent'),2,[4,12])
  with self.assertRaises(ValueError):sources_for_person(Path('nonexistent'),2,[8])
 def test_rest_and_movement_constraints(self):
  initial={'recall':[.8,.5,.6]}
  self.assertTrue(admissible(initial,{'recall':[.8,.5,.6]},.09))
  self.assertFalse(admissible(initial,{'recall':[.77,.5,.6]},.01))
  self.assertFalse(admissible(initial,{'recall':[1.,0.,0.]},.01))
  self.assertFalse(admissible(initial,initial,.11))
 def test_electrode_only_features_and_no_fitting(self):
  self.assertEqual(list(inspect.signature(extract_features).parameters),['artifact','electrodes'])
  before=copy.deepcopy(self.a);x=np.zeros((2,64,320),dtype='float32')
  f=extract_features(self.a,x)
  self.assertEqual(tuple(f.shape),(2,16))
  self.assertFalse(f.requires_grad)
  for k in before['weights']:self.assertTrue(torch.equal(before['weights'][k],self.a['weights'][k]))
  self.assertTrue(torch.equal(before['mean'],self.a['mean']))
  with self.assertRaises(ValueError):extract_features(self.a,np.zeros((2,65,320)))
 def test_supervised_same_budget(self):
  a,trajectory=train_head(self.a,self.f,self.y,'supervised',101,updates=5)
  self.assertEqual(len(a['head_training_curves']),5)
  self.assertEqual(a['trainable_parameters'],51)
  self.assertEqual(trajectory,[])

if __name__=='__main__':unittest.main()
