import hashlib,json,os,subprocess,sys,unittest
from pathlib import Path
from html.parser import HTMLParser
from unittest.mock import patch
import joblib,numpy as np
from pyriemann.classification import MDM
from neuralduck.covariance_experiment import ROOT,infer,source_hashes,sha

class Resources(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.images=[];self.ids=set()
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id' in a:self.ids.add(a['id'])
  if tag=='a':self.links.append(a['href'])
  if tag=='img':self.images.append(a['src'])

class CovarianceArtifactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.out=ROOT/Path((ROOT/'artifacts/covariance-current.txt').read_text().strip())
 def test_locked_sources_and_final_rerun_guard(self):
  lock=json.loads((self.out/'selection-lock.json').read_text());self.assertEqual(lock['sources'],source_hashes());self.assertEqual(lock['protocol_hash'],sha(self.out/'protocol.json'))
  before=sha(self.out/'final-results.json');run=subprocess.run([sys.executable,'-m','neuralduck.covariance_experiment',str(self.out),'final'],cwd=ROOT,capture_output=True,text=True)
  self.assertNotEqual(run.returncode,0);self.assertIn('Final evaluation already started',run.stderr);self.assertEqual(before,sha(self.out/'final-results.json'))
 def test_real_saved_covariance_inference_does_not_fit(self):
  r=next(r for r in json.loads((self.out/'final-results.json').read_text()) if r['kind']=='mdm');a=joblib.load(self.out/r['checkpoint']);cfg=a['configuration'];x=np.random.default_rng(700).normal(0,1e-5,(2,64,320)).astype('float32')
  with patch.object(MDM,'fit',side_effect=AssertionError('Inference must not fit')):
   p=infer(a,x,cfg['channels'],160)
  self.assertEqual(p.shape,(2,2));np.testing.assert_allclose(p.sum(1),1,atol=1e-8)
 def test_report_launcher_preserves_results_weights_and_links(self):
  files=list(self.out.glob('*.joblib'))+[self.out/'final-results.json',self.out/'development-results.json',self.out/'protocol.json',self.out/'selection-lock.json'];before={p:sha(p) for p in files}
  run=subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c','Open-Covariance-EEG-Report.cmd','--no-open'],cwd=ROOT,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr)
  self.assertEqual(before,{p:sha(p) for p in files});parser=Resources();parser.feed((self.out/'report.html').read_text(encoding='utf-8'));self.assertEqual(len(parser.images),2)
  for link in parser.links+parser.images:
   if link.startswith('https://'):continue
   if link.startswith('#'):self.assertIn(link[1:],parser.ids)
   else:self.assertTrue((self.out/link).is_file(),link)
  summary=json.loads((self.out/'summary.json').read_text());self.assertFalse(summary['joint_acceptance']);self.assertAlmostEqual(summary['mdm']['mean_balanced_accuracy'],.4928571428571429)
if __name__=='__main__':unittest.main()
