import hashlib,json,os,subprocess,sys,unittest
from pathlib import Path
from html.parser import HTMLParser
from unittest.mock import patch
import numpy as np,torch
from neuralduck.human_rest_experiment import ROOT,load_artifact,predict,sources,sha
from neuralduck.human_rest_report import group_summary,paired,joint_criteria
from neuralduck.rest_control import class_metrics,summarize_commands

class ResourceParser(HTMLParser):
 def __init__(self):super().__init__();self.links=[];self.images=[];self.ids=set()
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if 'id' in a:self.ids.add(a['id'])
  if tag=='a':self.links.append(a['href'])
  if tag=='img':self.images.append(a['src'])

class HumanRestSummaryTests(unittest.TestCase):
 def test_always_rest_cannot_pass_and_seed_exposure_not_tripled(self):
  ends=np.arange(0,2560,160);annotations=[dict(trial_id=i,start_sample=i*640,end_sample=(i+1)*640,label=l) for i,l in enumerate([0,1,2,0])];labels=np.repeat([0,1,2,0],4);cmd=np.zeros(16,dtype=int);classification=class_metrics(labels,cmd);command=summarize_commands(annotations,ends,cmd,2560);rows=[]
  for person in [1,2]:
   for arm in ['one_run','two_runs']:
    for kind in ['cnn','lda']:
     for seed in [101,202,303] if kind=='cnn' else [0]:rows.append(dict(subject=person,arm=arm,kind=kind,seed=seed,raw=classification,raw_pure_windows=classification,raw_command=command,quality_pass=1.,gates={'0.5':dict(classification=classification,command=command)}))
  groups={k+'_'+a:group_summary(rows,k,a,.5) for k in ['cnn','lda'] for a in ['one_run','two_runs']};self.assertEqual(groups['cnn_two_runs']['total_rest_seconds'],16);self.assertEqual(groups['cnn_two_runs']['total_established_rest_seconds'],8);self.assertGreater(groups['cnn_two_runs']['zero_event_one_sided95_upper_per_minute'],1)
  pretend_gain=dict(mean=.1,ci95=[.01,.2]);self.assertFalse(joint_criteria(groups,pretend_gain)['passed']);self.assertAlmostEqual(groups['cnn_two_runs']['gated_ba'],1/3)

class HumanRestArtifactTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.out=ROOT/Path((ROOT/'artifacts/human-rest-current.txt').read_text().strip())
 def test_actual_training_boundaries_complete_manifests_and_locks(self):
  self.assertEqual(sources(),json.loads((self.out/'source-lock.json').read_text()));lock=json.loads((self.out/'gate-lock.json').read_text());self.assertEqual(lock['sources'],sources())
  for phase in ['development','final']:
   manifest=json.loads((self.out/f'{phase}-manifest.json').read_text());rows=json.loads((self.out/f'{phase}-results.json').read_text())
   for r in rows:
    a=load_artifact(self.out/r['checkpoint']);self.assertEqual(a['manifest_hash'],manifest['hash']);runs=[4] if r['arm']=='one_run' else [4,8];self.assertEqual(a['training_runs'],runs);self.assertEqual({w['run'] for w in a['training_windows']},set(runs));self.assertNotIn(12,a['training_runs']);self.assertEqual(a['classes'],['rest','left','right']);self.assertEqual(r['training_windows'],90 if r['arm']=='one_run' else 180)
 def test_fresh_process_neural_reload_electrode_only(self):
  torch.set_num_threads(2);r=next(r for r in json.loads((self.out/'final-results.json').read_text()) if r['kind']=='cnn');a=load_artifact(self.out/r['checkpoint']);x=np.random.default_rng(31).normal(0,1e-5,(2,64,320)).astype('float32');expected=predict(a,x,a['configuration']['channels'],160)
  import tempfile
  with tempfile.TemporaryDirectory() as td:
   xp=Path(td)/'x.npy';yp=Path(td)/'p.npy';np.save(xp,x);code="import sys,numpy as np,torch;torch.set_num_threads(2);from neuralduck.human_rest_experiment import load_artifact,predict;a=load_artifact(sys.argv[1]);np.save(sys.argv[3],predict(a,np.load(sys.argv[2]),a['configuration']['channels'],160))";run=subprocess.run([sys.executable,'-c',code,str(self.out/r['checkpoint']),str(xp),str(yp)],cwd=ROOT,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr);np.testing.assert_allclose(expected,np.load(yp),atol=1e-7,rtol=0)
 def test_final_rerun_refused_without_modification(self):
  before=sha(self.out/'final-results.json');run=subprocess.run([sys.executable,'-m','neuralduck.human_rest_experiment','final','--experiment',str(self.out)],cwd=ROOT,capture_output=True,text=True);self.assertNotEqual(run.returncode,0);self.assertIn('Final evaluation already started',run.stderr);self.assertEqual(before,sha(self.out/'final-results.json'))
 def test_saved_report_launcher_does_not_train_or_open_desktop(self):
  paths=list(self.out.glob('*.pt'))+list(self.out.glob('*.joblib'))+[self.out/'final-results.json',self.out/'gate-lock.json',self.out/'protocol.json'];before={p:sha(p) for p in paths};run=subprocess.run([os.environ.get('COMSPEC','cmd.exe'),'/d','/c','Open-Rest-Inclusive-EEG-Report.cmd'],cwd=ROOT,capture_output=True,text=True);self.assertEqual(run.returncode,0,run.stderr);self.assertEqual(before,{p:sha(p) for p in paths});launcher=(ROOT/'Open-Rest-Inclusive-EEG-Report.cmd').read_text().lower();self.assertNotIn('start ""',launcher)
  parser=ResourceParser();parser.feed((self.out/'report.html').read_text(encoding='utf-8'));self.assertEqual(len(parser.images),4)
  for path in parser.links+parser.images:
   if path.startswith('https://'):continue
   if path.startswith('#'):self.assertIn(path[1:],parser.ids)
   else:self.assertTrue((self.out/path).is_file(),path)
if __name__=='__main__':unittest.main()
