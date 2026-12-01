import unittest,tempfile,subprocess,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class RunnerTest(unittest.TestCase):
 def test_resume_changes_failure(self):
  with tempfile.TemporaryDirectory() as tmp:
   t=Path(tmp);inp=t/'input';out=t/'output';code=t/'job.py';inp.write_text('a');code.write_text('from pathlib import Path\nimport sys\nPath(sys.argv[2]).write_text(Path(sys.argv[1]).read_text())')
   cfg=t/'jobs.json';cfg.write_text(json.dumps({'jobs':[{'id':'copy','args':[str(code),str(inp),str(out)],'inputs':[str(inp),str(code)],'outputs':[str(out)]}]}));run=t/'run'
   def execute(resume=True):return subprocess.run([sys.executable,str(ROOT/'tools/run_jobs.py'),str(cfg),*(['--resume',str(run)] if resume else [])],capture_output=True,text=True)
   # Establish explicit runner state using the same config identity.
   import hashlib
   run.mkdir();(run/'status.json').write_text(json.dumps(dict(config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),python=sys.executable,results={})))
   self.assertEqual(execute().returncode,0);self.assertEqual(execute().returncode,0)
   self.assertEqual(json.loads((run/'status.json').read_text())['results']['copy']['attempt'],1)
   inp.write_text('b');self.assertEqual(execute().returncode,0);out.unlink();self.assertEqual(execute().returncode,0);out.write_text('tampered');self.assertEqual(execute().returncode,0)
   code.write_text('raise RuntimeError("fixture failure")');self.assertNotEqual(execute().returncode,0);self.assertTrue((run/'copy-1.log').exists())
