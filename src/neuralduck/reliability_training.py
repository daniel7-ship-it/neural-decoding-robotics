"""Locked longer-training comparison using our existing CNN and real recordings."""
import copy,json,uuid
import numpy as np,torch,joblib
from .human_rest_experiment import ROOT,architecture,load_artifact,predict,sha
from .eeg_stream import read_stream,continuous_windows
from .bilateral_stream import read_bilateral_stream
from .bilateral_experiment import predict as bilateral_predict
from .rest_control import gate_trace,class_metrics,summarize_commands

def main():
 torch.set_num_threads(2);out=ROOT/'artifacts/reliability'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(subject=2,tasks={'turn':[4,8,12],'forward_backward':[6,10,14]},seeds=[101,202,303],updates=200,batch=96,learning_rate=.0002,checkpoints=[50,100,200],initialization='existing own CNN seed101; all layers fine-tuned; same architecture',training='continuous causal windows, labels at decision endpoint including transitions; normalization frozen from original training recording',selection='highest validation gated BA among checkpoints at fixed original threshold; no evaluation selection',acceptance='evaluation gated BA >= original + .02 AND timely movement >= original AND rest occupancy <= min(.05,original+.01); both direction recalls >=.5',scope='Previously inspected single participant development; no new-generalization claim',loss='balanced cross entropy; supervised comparison after failed RL; no RL claim')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));(out/'source-lock.json').write_text(json.dumps({'source':sha(__file__)}));results=[];manifest=[]
 for task,runs in protocol['tasks'].items():
  loader=read_stream if task=='turn' else read_bilateral_stream
  streams={run:loader(next((ROOT/'data/physionet').rglob(f'S002R{run:02}.edf')),2,run,ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache')) for run in runs}
  for run,s in streams.items():manifest.append(dict(split=['training','validation','evaluation'][runs.index(run)],**s['metadata']))
  if task=='turn':
   directory=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip();original=load_artifact(directory/'development-2-one_run-cnn-101.pt');mean=original['mean'].numpy();scale=original['scale'].numpy();threshold=.5
  else:
   directory=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip();original=joblib.load(directory/'2-full-cnn-101.joblib');mean=original['mean'];scale=original['scale'];threshold=original['threshold']
  def probabilities(a,x):return predict(a,x,a['configuration']['channels'],160) if task=='turn' else bilateral_predict(a,x)
  arrays={run:continuous_windows(s)[:3] for run,s in streams.items()};x,_,y=arrays[runs[0]];z=torch.tensor((x-mean)/scale);labels=torch.tensor(y);weights=torch.tensor((len(y)/(3*np.bincount(y,minlength=3))).astype('float32'))
  for seed in protocol['seeds']:
   torch.manual_seed(seed);net=architecture();net.load_state_dict(original['weights']);opt=torch.optim.Adam(net.parameters(),lr=protocol['learning_rate']);curves=[];best=None;bestscore=-1
   for step in range(1,201):
    idx=torch.randint(len(y),(96,));net.train();loss=torch.nn.functional.cross_entropy(net(z[idx]),labels[idx],weight=weights);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();curves.append(float(loss.detach()))
    if step in protocol['checkpoints']:
     a=copy.deepcopy(original);a['weights']=copy.deepcopy(net.state_dict());vx,ve,vy=arrays[runs[1]];p=probabilities(a,vx);score=class_metrics(vy,gate_trace(p,ve,threshold))['balanced_accuracy']
     if score>bestscore:bestscore=score;best=a;selected=step
   path=out/f'{task}-{seed}'+'' if False else out/f'{task}-{seed}.pt'
   if task=='turn':torch.save(best,path);loaded=load_artifact(path)
   else:path=path.with_suffix('.joblib');joblib.dump(best,path);loaded=joblib.load(path)
   ex,ends,truth=arrays[runs[2]];assert np.allclose(probabilities(best,ex[:8]),probabilities(loaded,ex[:8]),atol=1e-7)
   for name,a in [('frozen',original),('longer_training',loaded)]:
    p=probabilities(a,ex);cmd=gate_trace(p,ends,threshold);row=dict(task=task,seed=seed,method=name,selected_update=selected,validation_ba=bestscore,raw=class_metrics(truth,p.argmax(1)),gated=class_metrics(truth,cmd),command=summarize_commands(streams[runs[2]]['metadata']['annotations'],ends,cmd,streams[runs[2]]['metadata']['evaluation_end_sample']));results.append(row);np.savez_compressed(out/f'{task}-{seed}-{name}.npz',probabilities=p,commands=cmd,ends=ends,labels=truth)
   (out/f'{task}-{seed}-loss.json').write_text(json.dumps(curves));(out/'results.json').write_text(json.dumps(results,indent=2));print(task,seed,selected,bestscore,flush=True)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));(ROOT/'artifacts/reliability-current.txt').write_text(str(out.relative_to(ROOT)));print(out,flush=True)
if __name__=='__main__':main()
