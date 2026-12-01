import unittest,torch
from neuralduck.human_rl import reward
class RewardTests(unittest.TestCase):
 def test_reward_priorities(self):
  self.assertEqual(reward(torch.tensor([0,1,2,0,2]),torch.tensor([0,0,0,1,1])).tolist(),[1.,-4.,-4.,-1.,-2.])
 def test_policy_gradient_updates_head(self):
  torch.manual_seed(7);head=torch.nn.Linear(4,3);x=torch.randn(30,4);before=head.weight.detach().clone();p=head(x).softmax(1);d=torch.distributions.Categorical(p);a=d.sample();r=reward(a,torch.arange(30)%3);loss=-(d.log_prob(a)*(r-r.mean()).detach()).mean();loss.backward();torch.optim.SGD(head.parameters(),lr=.1).step();self.assertFalse(torch.equal(before,head.weight))
