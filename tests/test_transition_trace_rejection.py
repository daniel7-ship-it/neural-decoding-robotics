import contextlib, copy, io, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from neuralduck import transition_assess as assess
from neuralduck.demo import ROOT

class TraceRejectionTests(unittest.TestCase):
 def test_corruptions_are_rejected(self):
  source=ROOT/(ROOT/'artifacts/transition-sequence-current.txt').read_text().strip()
  protocol=json.loads((source/'protocol.json').read_text()); protocol['repetitions']=1
  original=json.loads((source/'trace-1.json').read_text())
  mutations={
   'missing_command': lambda r: r.update(applied_vx=0.) if r['segment']=='forward' else None,
   'wrong_direction': lambda r: r.update(measured_vx=-1.) if r['segment']=='forward' else None,
   'late_stop': lambda r: r.update(applied_vx=.3) if r['segment']=='rest_after_forward' and r['time']<12 else None,
   'post_stop_burst': lambda r: r.update(applied_vx=.3) if r['segment']=='rest_after_forward' and r['time']>14.8 else None,
   'latched_motion': lambda r: r.update(applied_vx=.3) if r['emergency'] else None,
  }
  for name, mutate in mutations.items():
   with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); out=root/'result';out.mkdir();(root/'artifacts').mkdir()
    (root/'artifacts/transition-sequence-current.txt').write_text('result')
    (out/'protocol.json').write_text(json.dumps(protocol))
    (out/'events-1.json').write_text((source/'events-1.json').read_text())
    trace=copy.deepcopy(original)
    for row in trace:mutate(row)
    (out/'trace-1.json').write_text(json.dumps(trace))
    with patch.object(assess,'ROOT',root),contextlib.redirect_stdout(io.StringIO()):assess.main()
    self.assertFalse(json.loads((out/'assessment.json').read_text())[0]['pass_all'])
