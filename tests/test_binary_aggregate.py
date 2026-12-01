import unittest,json,copy
from pathlib import Path
from neuralduck.binary_consolidate import aggregate
class AggregateTest(unittest.TestCase):
 def test_order_missing_and_counts(self):
  base=Path(__file__).resolve().parents[1]/'artifacts/binary-movement/c3ac6ddecc6f40fca6234e83133eb0f1';v=base.parents[2]/(base/'verification-current.txt').read_text();rows=json.loads((v/'corrected-results.json').read_text());self.assertEqual(aggregate(rows),aggregate(list(reversed(rows))))
  rows=copy.deepcopy(rows)
  for r in rows:
   if r['subject']==2:r['score']['command']['delay_median_seconds']=None
  result=aggregate(rows);item=next(r for r in result if r['subject']==2 and r['metric']=='delay_median_seconds');self.assertIsNone(item['value']);self.assertEqual(item['valid_count'],0)
  del rows[0]['score']['command']['interruptions']
  with self.assertRaises(KeyError):aggregate(rows)
