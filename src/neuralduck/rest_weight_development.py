"""Fixed development comparison of rest-weighted supervised EEG training."""
import json,time,datetime,hashlib
from pathlib import Path
import numpy as np,torch,joblib
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream,continuous_windows
from .rest_control import class_metrics

def train(X,y,seed,multiplier):
 if multiplier not in (1.,2.):raise ValueError('Only the two locked loss weights are supported')
 torch.manual_seed(seed);X=np.asarray(X,dtype='float32');y=np.asarray(y,dtype='int64')
 if X.ndim!=3 or X.shape[1:]!=(64,320) or not np.isfinite(X).all() or set(np.unique(y))!={0,1,2}:raise ValueError('Invalid training data')
 mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8)
 weights=(len(y)/(3*np.bincount(y,minlength=3))).astype('float32');weights[0]*=multiplier
 x=torch.tensor((X-mean)/scale);target=torch.tensor(y);net=h.architecture();opt=torch.optim.Adam(net.parameters(),lr=.001);curves=[];started=time.perf_counter()
 for _ in range(40):
  net.train();opt.zero_grad();loss=torch.nn.functional.cross_entropy(net(x),target,weight=torch.tensor(weights));loss.backward();opt.step();curves.append(float(loss.item()))
 net.eval()
 return dict(kind='cnn',weights=net.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),class_weights=torch.tensor(weights),training_loss=curves,parameters=sum(p.numel() for p in net.parameters()),training_seconds=time.perf_counter()-started)

def validate_protocol(protocol):
 if protocol['training_runs'] != [4,8] or protocol['evaluation_run'] != 12 or protocol['updates'] != 40 or protocol['gate_threshold'] != .5:
  raise ValueError('Unsupported settings: this experiment implements runs4+8->12,40updates,gate0.5 only')
 if protocol['seeds'] != [101,202] or protocol['subjects'] != [2,3,4,5,6]:
  raise ValueError('Only the locked development cohort and initializations are supported')

def main():
 started=time.perf_counter();torch.set_num_threads(2)
 out=h.ROOT/(h.ROOT/'artifacts/rest-weight-development-current.txt').read_text().strip();protocol=json.loads((out/'protocol.json').read_text());old=h.ROOT/(h.ROOT/'artifacts/human-rest-current.txt').read_text().strip()
 if (out/"results.json").exists():raise ValueError("Completed evidence exists; create a unique new experiment")
 validate_protocol(protocol)
 manifest=json.loads((old/'development-manifest.json').read_text());records=manifest['manifest']['recordings'];selected=[r for r in records if r['subject'] in protocol['subjects']]
 h.write_json(out/'dataset-manifest.json',dict(recordings=selected,hash=h.digest(selected),historical='all evaluation recordings previously inspected; development only'))
 rows=[]
 with threadpool_limits(limits=2):
  for subject in protocol['subjects']:
   streams={}
   for run in [4,8,12]:
    record=next(r for r in selected if r['subject']==subject and r['run']==run)
    if h.sha(record['source'])!=record['sha256']:raise ValueError('Source changed')
    streams[run]=read_stream(record['source'],subject,run,h.ROOT/'data/human-rest-stream-cache')
   X,y,boundaries=h.assemble_training(streams,[4,8]);test=continuous_windows(streams[12])[0]
   for arm in ['reference','rest_weighted','lda']:
    for seed in protocol['seeds'] if arm!='lda' else [0]:
     a=h.fit_lda(X,y) if arm=='lda' else train(X,y,seed,2. if arm=='rest_weighted' else 1.)
     a.update(configuration=streams[4]['metadata']['configuration'],classes=h.CLASS_NAMES,training_windows=boundaries,manifest_hash=h.digest(selected),protocol_hash=h.sha(out/'protocol.json'),seed=seed,subject=subject,arm=arm)
     name=f'{subject}-{arm}-{seed}';path=out/(name+('.joblib' if arm=='lda' else '.pt'))
     if arm=='lda':joblib.dump(a,path)
     else:torch.save(a,path)
     before=h.predict(a,test,a['configuration']['channels'],160);restored=h.load_artifact(path);after=h.predict(restored,test,a['configuration']['channels'],160);np.testing.assert_array_equal(before,after)
     result,trace=h.evaluate(restored,streams[12],[.5]);np.savez_compressed(out/(name+'-trace.npz'),**trace)
     rows.append(dict(subject=subject,arm=arm,seed=seed,checkpoint=path.name,checkpoint_hash=h.sha(path),reload_max_error=float(np.max(abs(before-after))),training_loss=a.get('training_loss'),parameters=a.get('parameters'),**result));h.write_json(out/'results.json',rows)
     print(subject,arm,seed,result['raw']['balanced_accuracy'],flush=True)
 h.write_json(out/'execution.json',dict(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.perf_counter()-started,source_hash=h.sha(__file__)))
if __name__=='__main__':main()
