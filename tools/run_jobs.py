"""Run a trusted local experiment job list, preserving logs and resumable results.
Usage: python tools/run_jobs.py jobs.json [--resume RUN_DIRECTORY]
Job file: {"jobs":[{"id":"test","args":["-m","unittest",...]}]}
Arguments run with this Python interpreter, never through a shell. No AI calls.
"""
import argparse,datetime,hashlib,json,os,subprocess,sys,uuid,glob
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def required_files(patterns):
 files=[]
 for pattern in patterns:
  matches=[p for p in map(Path,glob.glob(str(ROOT/pattern),recursive=True)) if p.is_file()]
  if not matches:raise FileNotFoundError('Required input matched nothing: '+pattern)
  files.extend(matches)
 return files

def main():
 p=argparse.ArgumentParser();p.add_argument('jobs',type=Path);p.add_argument('--resume',type=Path);a=p.parse_args()
 raw=a.jobs.read_bytes();config=json.loads(raw);jobs=config['jobs'];ids=[j['id'] for j in jobs]
 if len(ids)!=len(set(ids)) or not jobs:raise ValueError('Require unique, nonempty jobs')
 for j in jobs:
  if not j['id'].replace('-','').replace('_','').isalnum() or not isinstance(j['args'],list) or not all(isinstance(v,str) for v in j['args']):raise ValueError('Invalid job')
 digest=hashlib.sha256(raw).hexdigest();out=a.resume or ROOT/'artifacts/job-runs'/uuid.uuid4().hex
 if a.resume:
  state=json.loads((out/'status.json').read_text())
  if state['config_sha256']!=digest:raise ValueError('Cannot resume changed job configuration')
  if state['python']!=sys.executable:raise ValueError('Interpreter changed')
 else:
  out.mkdir(parents=True,exist_ok=False);(out/'jobs.json').write_bytes(raw);state=dict(config_sha256=digest,python=sys.executable,results={})
 def save():
  temp=out/'status.tmp';temp.write_text(json.dumps(state,indent=2));temp.replace(out/'status.json')
 env=os.environ.copy();env['PYTHONPATH']=str(ROOT/'src');save();print('Evidence:',out,flush=True)
 for job in jobs:
  key=job['id'];previous=state['results'].get(key,{})
  dependencies={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in required_files(job.get('inputs',config.get('dependency_globs',[])))}
  outputs={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() if (ROOT/name).is_file() else None for name in job.get('outputs',[])}
  if job.get('outputs') and all(v is not None for v in outputs.values()) and previous.get('returncode')==0 and previous.get('dependencies')==dependencies and previous.get('outputs')==outputs:continue
  attempt=previous.get('attempt',0)+1;record=dict(attempt=attempt,started=datetime.datetime.now(datetime.timezone.utc).isoformat(),args=job['args']);state['results'][key]=record;save()
  log=out/f'{key}-{attempt}.log';print('Running',key,flush=True)
  try:
   with log.open('w',encoding='utf-8') as f:
    result=subprocess.run([sys.executable,*job['args']],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
   record['returncode']=result.returncode
  except BaseException as e:
   record['error']=repr(e);save();raise
  record['dependencies']=dependencies;record['outputs']={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() if (ROOT/name).is_file() else None for name in job.get('outputs',[])}
  if result.returncode==0 and any(v is None for v in record['outputs'].values()):
   record['returncode']=1;save();raise RuntimeError('Job did not create required outputs')
  record['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat();record['log']=log.name;save()
  if result.returncode:print('Stopped after failure. Inspect',log);return result.returncode
 print('All configured jobs passed. Research acceptance must still be reviewed.');return 0
if __name__=='__main__':sys.exit(main())
