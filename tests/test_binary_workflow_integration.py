import unittest,tempfile,json,subprocess,sys,hashlib
from pathlib import Path
class IntegrationTest(unittest.TestCase):
 def test_stage_isolation(self):
  runner=Path(__file__).resolve().parents[1]/'tools/run_jobs.py'
  with tempfile.TemporaryDirectory() as tmp:
   t=Path(tmp);source=t/'source';source.write_text('one');verify=t/'verify.py';figure=t/'figure.py';report=t/'report.py'
   for p in [verify,figure,report]:p.write_text('from pathlib import Path\nimport sys\np=Path(sys.argv[2]);p.write_text(Path(sys.argv[1]).read_text()+"'+p.stem+'")')
   a=t/'a';b=t/'b';c=t/'c';cfg=t/'cfg.json';jobs=[]
   for i,(code,inp,out) in enumerate([(verify,source,a),(figure,a,b),(report,b,c)]):jobs.append(dict(id=code.stem,args=[str(code),str(inp),str(out)],inputs=[str(code),str(inp)],outputs=[str(out)]))
   cfg.write_text(json.dumps(dict(jobs=jobs)));run=t/'run';run.mkdir();(run/'status.json').write_text(json.dumps(dict(config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest(),python=sys.executable,results={})))
   def execute():return subprocess.run([sys.executable,str(runner),str(cfg),'--resume',str(run)],capture_output=True)
   def counts():return {k:v['attempt'] for k,v in json.loads((run/'status.json').read_text())['results'].items()}
   self.assertEqual(execute().returncode,0);original=c.read_text();self.assertEqual(execute().returncode,0);self.assertEqual(counts(),dict(verify=1,figure=1,report=1))
   report.write_text(report.read_text()+'\n#report edit');self.assertEqual(execute().returncode,0);self.assertEqual(counts()['verify'],1)
   figure.write_text(figure.read_text().replace('figure','changedfigure'));self.assertEqual(execute().returncode,0);self.assertEqual(counts()['verify'],1);self.assertGreater(counts()['report'],2)
   b.unlink();self.assertEqual(execute().returncode,0);self.assertTrue(b.exists())
   source.write_text('two');self.assertEqual(execute().returncode,0);self.assertEqual(counts()['verify'],2);self.assertTrue(c.read_text().startswith('two'));self.assertTrue((run/'verify-1.log').exists())
   verify.write_text('raise RuntimeError("test failure")');before=counts()['report'];self.assertNotEqual(execute().returncode,0);self.assertEqual(counts()['report'],before)
