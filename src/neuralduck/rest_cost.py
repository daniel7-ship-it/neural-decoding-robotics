"""Validation-only rest-cost selection for frozen own-decoder candidates."""
import json,uuid,copy
import numpy as np,torch,joblib
from .reliability_training import ROOT,read_stream,read_bilateral_stream,continuous_windows,predict,bilateral_predict,load_artifact,gate_trace,class_metrics,summarize_commands

def rest_adjust(probabilities,cost):
 p=np.asarray(probabilities,dtype=np.float64)
 if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(1),1):raise ValueError('Invalid probabilities')
 if not np.isfinite(cost) or cost<0:raise ValueError('Invalid cost')
 p=p.copy();p[:,0]*=np.exp(cost);return p/p.sum(1,keepdims=True)
def score(p,stream):
 _,ends,truth,*_=continuous_windows(stream);cmd=gate_trace(p,ends,.5)
 return dict(classification=class_metrics(truth,cmd),command=summarize_commands(stream['metadata']['annotations'],ends,cmd,stream['metadata']['evaluation_end_sample']))
def feasible(r):
 c=r['command'];return c['rest_command_occupancy']<=.05 and c['timely_movement_fraction']>=.7 and min(r['classification']['recall'][1:])>=.5 and c['timely_sustained_stop_fraction']>=.8
def main():
 torch.set_num_threads(2);out=ROOT/'artifacts/rest-cost'/uuid.uuid4().hex;out.mkdir(parents=True);source=ROOT/(ROOT/'artifacts/reliability-current.txt').read_text().strip()
 protocol=dict(source_experiment=str(source),subject=2,costs=[0.,.5,1.,1.5,2.],seeds=[101,202,303],tasks={'turn':[8,12],'forward_backward':[10,14]},method='multiply P(rest) by exp(cost), renormalize; fixed .5 gate; own saved models; no retraining or RL',selection='validation only: feasible first; then highest minimum movement recall among feasible; otherwise highest gated BA and explicitly unqualified; ties lower rest occupancy then lower cost',acceptance='validation and evaluation must both have rest occupancy<=5%, timely movements>=70%, both movement decision recalls>=50%, timely sustained stopping>=80%',scope='Repeatedly inspected single participant development; evaluation not confirmatory; no automatic deployment')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));results=[];validation=[];locks={};manifest=[]
 for task,runs in protocol['tasks'].items():
  loader=read_stream if task=='turn' else read_bilateral_stream
  streams={r:loader(next((ROOT/'data/physionet').rglob(f'S002R{r:02}.edf')),2,r,ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache')) for r in runs}
  manifest.extend([dict(split='validation' if r==runs[0] else 'evaluation',**s['metadata']) for r,s in streams.items()]);entries=[]
  for seed in protocol['seeds']:
   path=source/f'{task}-{seed}'+'' if False else source/f'{task}-{seed}.pt';path=path if task=='turn' else path.with_suffix('.joblib');a=load_artifact(path) if task=='turn' else joblib.load(path);x=continuous_windows(streams[runs[0]])[0];p=predict(a,x,a['configuration']['channels'],160) if task=='turn' else bilateral_predict(a,x)
   for cost in protocol['costs']:
    r=score(rest_adjust(p,cost),streams[runs[0]]);entry=dict(seed=seed,cost=cost,model=str(path),**r);entries.append(entry);validation.append(dict(task=task,**entry))
  def key(r):return (feasible(r),min(r['classification']['recall'][1:]) if feasible(r) else r['classification']['balanced_accuracy'],-r['command']['rest_command_occupancy'],-r['cost'])
  chosen=max(entries,key=key);locks[task]=dict(model=chosen['model'],cost=chosen['cost'],validation_qualified=feasible(chosen));(out/'selection-lock.json').write_text(json.dumps(locks,indent=2));a=load_artifact(chosen['model']) if task=='turn' else joblib.load(chosen['model']);s=streams[runs[1]];x,ends,y,*_=continuous_windows(s);p=predict(a,x,a['configuration']['channels'],160) if task=='turn' else bilateral_predict(a,x)
  for name,cost in [('unadjusted',0.),('validation_selected',chosen['cost'])]:
   adjusted=rest_adjust(p,cost);r=score(adjusted,s);results.append(dict(task=task,method=name,cost=cost,qualified=feasible(r),**r));np.savez_compressed(out/f'{task}-{name}.npz',probabilities=adjusted,ends=ends,labels=y,commands=gate_trace(adjusted,ends,.5))
 (out/'validation.json').write_text(json.dumps(validation,indent=2));(out/'results.json').write_text(json.dumps(results,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));(ROOT/'artifacts/rest-cost-current.txt').write_text(str(out.relative_to(ROOT)));print(out,flush=True)
 for r in results:print(r['task'],r['method'],r['cost'],r['qualified'],r['classification']['balanced_accuracy'],r['command']['rest_command_occupancy'],r['command']['timely_movement_fraction'],flush=True)
if __name__=='__main__':main()
