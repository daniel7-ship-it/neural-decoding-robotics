import unittest
from neuralduck.rest_weight_summary import summarize
class SummaryTests(unittest.TestCase):
 def row(self,arm,timely,rest):
  return dict(subject=2,arm=arm,raw={'balanced_accuracy':1/3},gates={'0.5':{'classification':{'balanced_accuracy':1/3},'command':dict(rest_command_occupancy=rest,timely_movement_fraction=timely,established_new_rest_events_per_minute=0.,timely_sustained_stop_fraction=1.)}})
 def test_always_rest_cannot_pass_despite_relative_improvement(self):
  result=summarize([self.row('reference',.01,.1),self.row('rest_weighted',0.,0.)]);self.assertFalse(result['paired'][0]['accepted'])
