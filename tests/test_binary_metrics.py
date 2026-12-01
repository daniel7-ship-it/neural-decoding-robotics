import unittest
from neuralduck.binary_metrics import binary_metrics,check_boundaries
class MetricsTest(unittest.TestCase):
 def test_metrics(self):
  self.assertEqual(binary_metrics([0,1],[0,1])['balanced_accuracy'],1)
  for p in ([0,0],[1,1]):self.assertEqual(binary_metrics([0,1],p)['balanced_accuracy'],.5)
  self.assertEqual(binary_metrics([0,0,1,1],[0,1,1,0])['confusion'],[[1,1],[1,1]])
  self.assertIsNone(binary_metrics([0],[0])['balanced_accuracy'])
  self.assertIsNone(binary_metrics([0],[0])['precision'])
 def test_boundaries(self):
  with self.assertRaises(ValueError):check_boundaries([{'run':8}],[{'run':8}],{}, {})
  with self.assertRaises(ValueError):check_boundaries([{'run':4}],[{'run':4}],{'units':'x'}, {})
