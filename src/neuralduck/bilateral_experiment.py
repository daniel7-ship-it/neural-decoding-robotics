"""Bounded bilateral development experiment. No evaluation-based selection."""
import json,uuid,argparse
from pathlib import Path
import numpy as np,torch,joblib
from torch import nn
from mne.datasets import eegbci
from threadpoolctl import threadpool_limits
from .human_rest_experiment import fit_lda,sha,write_json
from .bilateral_stream import read_bilateral_stream,training_windows,continuous_windows
from .bilateral_eeg import EIGHT,CLASSES
from .rest_control import class_metrics,gate_trace,summarize_commands
ROOT=Path(__file__).resolve().parents[2]
def network(c):
 return nn.Sequential(nn.Conv1d(c,16,25,padding=12),nn.ReLU(),nn.AvgPool1d(8),nn.Conv1d(16,16,9,padding=4),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Linear(16,3))
def predict(a,x):
 if x.shape[1:]!=(len(a['channels']),320) or not np.isfinite(x).all():raise ValueError('Electrode contract')
 if a['kind']=='lda':
  from .feature_benchmark import bandpower
  return a['classifier'].predict_proba(a['scaler'].transform(bandpower(x)))
 net=network(len(a['channels']));net.load_state_dict(a['weights']);net.eval()
 with torch.inference_mode():return np.concatenate([net(torch.tensor((b-a['mean'])/a['scale'])).softmax(1).numpy() for b in np.array_split(x,max(1,int(np.ceil(len(x)/64))))])
def score(p,s,t):
 x,e,y,stable,q=continuous_windows(s);cmd=gate_trace(p,e,t)
 return dict(raw=class_metrics(y,p.argmax(1)),gated=class_metrics(y,cmd),command=summarize_commands(s['metadata']['annotations'],e,cmd,s['metadata']['evaluation_end_sample']),quality_fraction=float(q.mean())),dict(probabilities=p,ends=e,labels=y,commands=cmd,stable=stable,quality=q)
def run():
 out=ROOT/'artifacts/bilateral'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(subjects=list(range(2,7)),splits={'train':6,'validation':10,'evaluation':14},seeds=[101,202,303],updates=40,lr=.001,architecture='Conv channels->16 k25;ReLU;pool8;Conv16->16 k9;ReLU;global average;Linear16->3',channels8=list(EIGHT),rationale='Fixed bilateral motor-area coverage including midline Cz; provisional, not optimized; reference and ground require additional physical contacts.',reference='select raw montage then within-montage average',filter='causal Butterworth4 8-30Hz160Hz',windows='2s; train anchors ending3/3.5/4s; continuous100ms',gate_candidates=[.5,.65,.8],selection='validation gated balanced accuracy; tie higher threshold; final40 weights',acceptance={'balanced_accuracy':.6,'movement_recall':.7,'timely_fraction':.7,'rest_occupancy_max':.05,'sustained_stop_fraction':.8},scope='Previously inspected development participants; no confirmatory generalization',sources=['https://physionet.org/content/eegmmidb/1.0.0/'],license='Open Data Commons Attribution 1.0')
 write_json(out/'protocol.json',protocol);(ROOT/'artifacts/bilateral-current.txt').write_text(str(out.relative_to(ROOT)));rows=[];manifest=[]
 for subject in protocol['subjects']:
  paths=eegbci.load_data(subject,[6,10,14],path=str(ROOT/'data/physionet'),update_path=False,verbose=False)
  for montage,selected in [('eight',EIGHT),('full',None)]:
   streams={r:read_bilateral_stream(p,subject,r,ROOT/'data/bilateral-cache',selected) for r,p in zip([6,10,14],paths)}
   manifest.extend([dict(montage=montage,split=next(k for k,v in protocol['splits'].items() if v==r),**s['metadata']) for r,s in streams.items()]);write_json(out/'manifest.json',manifest)
   X,y,bounds=training_windows(streams[6]);V=continuous_windows(streams[10])[0];names=streams[6]['metadata']['configuration']['channels']
   for kind in ['cnn','lda']:
    for seed in protocol['seeds'] if kind=='cnn' else [0]:
     if kind=='lda':a=fit_lda(X,y)
     else:
      torch.manual_seed(seed);net=network(len(names));mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8);z=torch.tensor((X-mean)/scale);target=torch.tensor(y);opt=torch.optim.Adam(net.parameters(),lr=.001);losses=[];validation_losses=[];weights=torch.tensor((len(y)/(3*np.bincount(y,minlength=3))).astype('float32'))
      for _ in range(40):
       net.train();opt.zero_grad();loss=nn.functional.cross_entropy(net(z),target,weight=weights);loss.backward();opt.step();losses.append(float(loss.item()))
      a=dict(kind='cnn',weights=net.state_dict(),mean=mean,scale=scale,losses=losses,parameters=sum(p.numel() for p in net.parameters()))
     a.update(channels=names,classes=list(CLASSES),subject=subject,seed=seed,training_boundaries=bounds,protocol_hash=sha(out/'protocol.json'),recording_hashes={str(r):s['metadata']['sha256'] for r,s in streams.items()})
     vp=predict(a,V);candidates=[(score(vp,streams[10],t)[0]['gated']['balanced_accuracy'],t) for t in protocol['gate_candidates']];threshold=max(candidates)[1];a['threshold']=threshold
     stem=f'{subject}-{montage}-{kind}-{seed}';joblib.dump(a,out/(stem+'.joblib'));write_json(out/(stem+'-selection.json'),dict(candidates=candidates,threshold=threshold))
     p=predict(a,continuous_windows(streams[14])[0]);metrics,trace=score(p,streams[14],threshold);np.savez_compressed(out/(stem+'-trace.npz'),**trace);rows.append(dict(subject=subject,montage=montage,kind=kind,seed=seed,checkpoint=stem+'.joblib',trace=stem+'-trace.npz',threshold=threshold,metrics=metrics));write_json(out/'results.json',rows);print(stem,metrics['raw']['balanced_accuracy'],flush=True)
 write_json(out/'manifest-hash.json',dict(sha256=sha(out/'manifest.json')))
 print(out,flush=True)
if __name__=='__main__':
 torch.set_num_threads(2)
 with threadpool_limits(limits=2):run()
