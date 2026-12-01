import unittest
from neuralduck.transition_training_stop_audit import sustained_delay
class StopAuditTests(unittest.TestCase):
 def test_early_interruption_then_timely_sustained_stop(self):self.assertEqual(sustained_delay([0,16,32,48],[0,1,0,0],0),.2)
 def test_later_burst_invalidates_early_stop(self):self.assertEqual(sustained_delay([0,160,320,480],[0,0,1,0],0),3.)
 def test_no_stop_is_missing(self):self.assertIsNone(sustained_delay([0,16],[1,1],0))
