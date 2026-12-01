"""Locked binary movement experiment; development recordings only."""
import json,uuid,time
import numpy as np,torch
from torch import nn
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream,training_windows,continuous_windows
from .gate_development import score,aggregate
from .feature_benchmark import bandpower

def fit(X,y,seed):
 torch.manual_seed(seed);net=h.architecture();net[-1]=nn.Linear(16,2);mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8);x=torch.tensor((X-mean)/scale);target=torch.tensor((y!=0).astype('int64'));weights=len(y)/(2*np.bincount(target.numpy(),minlength=2));opt=torch.optim.Adam(net.parameters(),lr=.001);losses=[]
 for _ in range(40):
  net.train();opt.zero_grad();loss=nn.functional.cross_entropy(net(x),target,weight=torch.tensor(weights,dtype=torch.float32));loss.backward();opt.step();losses.append(float(loss))
 return dict(weights=net.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),losses=losses,parameters=sum(p.numel() for p in net.parameters()))
def probability(a,X):
 net=h.architecture();net[-1]=nn.Linear(16,2);net.load_state_dict(a['weights']);net.eval()
 with torch.inference_mode():return np.concatenate([net(torch.tensor((x-a['mean'].numpy())/a['scale'].numpy())).softmax(1).numpy()[:,1] for x in np.array_split(X,max(1,int(np.ceil(len(X)/64))))])
def compose(direction,movement):
 side=direction[:,1:];side=side/side.sum(1,keepdims=True).clip(1e-12);return np.column_stack((1-movement,side*movement[:,None]))
def main():
 torch.set_num_threads(2);out=h.ROOT/'artifacts/binary-movement'/uuid.uuid4().hex;out.mkdir(parents=True);(h.ROOT/'artifacts/binary-movement-current.txt').write_text(str(out.relative_to(h.ROOT)))
 old=h.ROOT/(h.ROOT/'artifacts/human-rest-current.txt').read_text().strip();manifest=json.loads((old/'development-manifest.json').read_text());protocol=dict(subjects=list(range(2,7)),seeds=[101,202],train=4,validation=8,evaluation=12,updates=40,architecture='existing CNN with two outputs',loss='class-balanced cross entropy',composition='P(rest)=1-P(move); movement mass divided by frozen left/right probabilities',gate='fixed original .5 gate; no threshold search',qualification='movement>=.5,rest<=.05,events<=1,stop>=.8',scope='previously inspected exploratory development only',source_sha256=h.sha(__file__))
 h.write_json(out/'protocol.json',protocol);h.write_json(out/'dataset-manifest.json',manifest);allrows=[];verified=[]
 def stream(s,r):
  source=next(v for v in manifest['manifest']['recordings'] if v['subject']==s and v['run']==r)
  if h.sha(source['source'])!=source['sha256']:raise ValueError('Source changed')
  return read_stream(source['source'],s,r,h.ROOT/'data/human-rest-stream-cache')
 with threadpool_limits(limits=2):
  for s in protocol['subjects']:
   train=stream(s,4);X,y,boundaries=training_windows(train);scaler=StandardScaler();features=scaler.fit_transform(bandpower(X));lda=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=[.5,.5]).fit(features,y!=0)
   import joblib
   joblib.dump(dict(scaler=scaler,classifier=lda,training_windows=boundaries),out/f'{s}-lda.joblib')
   for seed in protocol['seeds']:
    path=old/f'development-{s}-one_run-cnn-{seed}.pt';direction=h.load_artifact(path)
    if direction['training_runs']!=[4]:raise ValueError('Split violation')
    a=fit(X,y,seed);a.update(configuration=train['metadata']['configuration'],training_windows=boundaries,training_runs=[4],classes=['rest','movement'],direction_sha256=h.sha(path));dest=out/f'{s}-{seed}.pt';torch.save(a,dest);reloaded=torch.load(dest,weights_only=True);np.testing.assert_array_equal(probability(a,X),probability(reloaded,X));verified.append(str(dest.name))
    for phase,run in [('validation',8),('evaluation',12)]:
     if phase=='evaluation':h.write_json(out/f'{s}-{seed}-lock.json',dict(gate='original .5 fixed before evaluation',selection='no candidates'))
     st=stream(s,run);xx,ends,labels,*_=continuous_windows(st);p=h.predict(direction,xx,direction['configuration']['channels'],160);t=time.perf_counter();q=probability(reloaded,xx);elapsed=time.perf_counter()-t;z=lda.predict_proba(scaler.transform(bandpower(xx)))[:,1]
     for method,pp in [('reference',p),('binary_cnn',compose(p,q)),('binary_lda',compose(p,z))]:
      scored,cmd=score(st,ends,labels,pp,None);row=dict(subject=s,seed=seed,phase=phase,method=method,score=scored,binary_metrics=h.class_metrics((labels!=0).astype(int),(1-pp[:,0]>=.5).astype(int)) if method!='reference' else None,inference_seconds=elapsed if method=='binary_cnn' else None);allrows.append(row);np.savez_compressed(out/f'{s}-{seed}-{phase}-{method}.npz',probabilities=pp,commands=cmd,ends=ends,labels=labels)
    print('Finished',s,seed,flush=True)
    h.write_json(out/'results.json',allrows)
 summary={phase:{method:aggregate([r for r in allrows if r['phase']==phase and r['method']==method]) for method in ['reference','binary_cnn','binary_lda']} for phase in ['validation','evaluation']};h.write_json(out/'summary.json',summary);h.write_json(out/'reload-verification.json',verified);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
