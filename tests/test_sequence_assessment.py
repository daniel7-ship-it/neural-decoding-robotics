import unittest

from neuralduck.sequence_assess import first_sustained


class SequenceAssessmentTests(unittest.TestCase):
    def test_stop_must_remain_stopped(self):
        rows = [
            {"time": 0., "applied_vx": 1.},
            {"time": .1, "applied_vx": 0.},
            {"time": .2, "applied_vx": 1.},
            {"time": .3, "applied_vx": 0.},
        ]
        self.assertAlmostEqual(first_sustained(rows, lambda r: r["applied_vx"] == 0), .3)

    def test_no_sustained_stop_is_failure(self):
        rows = [{"time": 0., "applied_vx": 1.}, {"time": .1, "applied_vx": 1.}]
        self.assertIsNone(first_sustained(rows, lambda r: r["applied_vx"] == 0))
