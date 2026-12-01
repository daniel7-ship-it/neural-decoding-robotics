"""Protocol-locked within-person covariance comparison; CPU only."""
import argparse,copy,datetime,hashlib,json,platform,time
from pathlib import Path
import joblib,numpy as np,torch
from torch import nn
from threadpoolctl import threadpool_limits
from mne.datasets import eegbci
from sklearn.metrics import balanced_accuracy_score,classification_report,confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from .human_eeg_benchmark import ROOT,model
from .feature_benchmark import bandpower
from .eeg_pipeline import recording,manifest_document
from .covariance_decoder import CovarianceDecoder

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def source_hashes():return {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/neuralduck/covariance_decoder.py',ROOT/'src/neuralduck/eeg_pipeline.py',ROOT/'src/neuralduck/eeg_config.py',ROOT/'src/neuralduck/feature_benchmark.py',ROOT/'src/neuralduck/human_eeg_benchmark.py']}
def save_json(path,value):Path(path).write_text(json.dumps(value,indent=2))
def score(y,p):
 pred=p.argmax(1)
 return dict(balanced_accuracy=float(balanced_accuracy_score(y,pred)),classification=classification_report(y,pred,output_dict=True,zero_division=0),confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),predicted_counts=np.bincount(pred,minlength=2).tolist())
def train_cnn(X,y,V,vy,seed,budget):
 torch.manual_seed(seed);mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8)
 x=torch.tensor((X-mean)/scale);v=torch.tensor((V-mean)/scale);target=torch.tensor(y);net=model();opt=torch.optim.Adam(net.parameters(),lr=.001);best=float('inf');curves=[];start=time.perf_counter()
 for epoch in range(budget):
  net.train();opt.zero_grad();loss=nn.functional.cross_entropy(net(x),target);loss.backward();opt.step();net.eval()
  with torch.no_grad():val=nn.functional.cross_entropy(net(v),torch.tensor(vy)).item()
  curves.append([loss.item(),val])
  if val<best:best=val;weights=copy.deepcopy(net.state_dict());selected_epoch=epoch+1
 net.load_state_dict(weights);net.eval()
 return dict(kind='time_cnn',weights=weights,mean=torch.tensor(mean),scale=torch.tensor(scale),curves=curves,selected_epoch=selected_epoch,parameters=sum(p.numel() for p in net.parameters()),training_seconds=time.perf_counter()-start)
def infer(artifact,X,channels,sampling_hz):
 c=artifact['configuration']
 if list(channels)!=c['channels'] or sampling_hz!=c['sampling_hz'] or X.shape[1:]!=(len(channels),int(sampling_hz*c['window']['duration_seconds'])) or not np.isfinite(X).all():raise ValueError('Saved decoder input contract mismatch')
 if artifact['kind'] in ('mdm','tangent_logistic'):return artifact['decoder'].predict_proba(X,channels,sampling_hz)
 if artifact['kind']=='bandpower_lda':return artifact['classifier'].predict_proba(artifact['scaler'].transform(bandpower(X)))
 if artifact['kind']=='time_cnn':
  net=model();net.load_state_dict(artifact['weights']);net.eval()
  with torch.inference_mode():return net(torch.tensor((X-artifact['mean'].numpy())/artifact['scale'].numpy())).softmax(1).numpy()
 raise ValueError('Unknown artifact kind')
def load_data(out,phase,subjects):
 data={};records=[]
 for subject in subjects:
  files=eegbci.load_data(subject,[4,8,12],path=str(ROOT/'data/physionet'),update_path=False,verbose=False);data[subject]={}
  for run,file in zip([4,8,12],files):
   split={4:'train',8:'validation',12:'evaluation'}[run];x,y,g,m,_=recording(file,subject,run,f'{phase}-{split}',ROOT/'data/eeg-cache-v3');data[subject][run]=(x,y,g,m);records.append(m)
  print('Loaded',phase,subject,flush=True)
 doc,key=manifest_document(records);save_json(out/f'{phase}-manifest.json',dict(manifest=doc,hash=key));return data,key

def fit_phase(out,phase,data,manifest_hash,kinds):
 protocol=json.loads((out/'protocol.json').read_text());rows=[];diagnostics=[];artifacts=[]
 for subject,split in data.items():
  X,y,_,trainmeta=split[4];V,vy,_,_=split[8];T,ty,good,tm=split[12];cfg=trainmeta['configuration']
  if X.shape[1:]!=(64,320) or cfg['sampling_hz']!=160:raise ValueError('Unexpected dataset shape/rate')
  for run,(z,labels,g,meta) in split.items():
   rawcov=np.cov(z[0].astype('float64'));from pyriemann.estimation import Covariances
   cov=Covariances(estimator='lwf').transform(z.astype('float64')*1e6)
   trace=np.trace(cov,axis1=1,axis2=2)
   diagnostics.append(dict(subject=subject,run=run,quality_pass=float(g.mean()),trials=len(labels),class_counts=np.bincount(labels,minlength=2).tolist(),sample_covariance_rank=int(np.linalg.matrix_rank(rawcov)),shrinkage_min_eigenvalue=float(np.linalg.eigvalsh(cov).min()),reference_common_mode_ratio=float(np.std(z.mean(1))/np.std(z)),mean_log_trace_by_class=[float(np.log(trace[labels==k]).mean()) for k in [0,1]],label_logpower_correlation=float(np.corrcoef(labels,np.log(trace))[0,1])))
  for kind in kinds:
   seeds=protocol['seeds'] if kind=='time_cnn' else [0]
   for seed in seeds:
    started=time.perf_counter()
    if kind=='time_cnn':artifact=train_cnn(X,y,V,vy,seed,60)
    elif kind=='bandpower_lda':
     A=bandpower(X);scaler=StandardScaler().fit(A);clf=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto').fit(scaler.transform(A),y);artifact=dict(kind=kind,scaler=scaler,classifier=clf)
    else:artifact=dict(kind=kind,decoder=CovarianceDecoder(kind,cfg).fit(X,y))
    artifact.update(configuration=cfg,subject=subject,phase=phase,seed=seed,manifest_hash=manifest_hash,protocol_hash=sha(out/'protocol.json'),sources=source_hashes(),classes=['left','right'],training_runs=[4],validation_run=8,evaluation_run=12)
    path=out/f'{phase}-{subject}-{kind}-{seed}.joblib';joblib.dump(artifact,path);artifacts.append(dict(file=path.name,sha256=sha(path)))
    p=infer(artifact,T,cfg['channels'],160);vp=infer(artifact,V,cfg['channels'],160);tp=infer(artifact,X,cfg['channels'],160);restored=joblib.load(path);rp=infer(restored,T,cfg['channels'],160);np.testing.assert_allclose(p,rp,atol=1e-7,rtol=0)
    times=[]
    for _ in range(3):infer(restored,T,cfg['channels'],160)
    for _ in range(10):
     start=time.perf_counter();infer(restored,T,cfg['channels'],160);times.append(time.perf_counter()-start)
    row=dict(subject=subject,kind=kind,seed=seed,**score(ty,p),validation=score(vy,vp),training=score(y,tp),labels=ty.tolist(),probabilities=p.tolist(),quality=good.tolist(),trials=tm['trials'],checkpoint=path.name,checkpoint_sha256=sha(path),elapsed_training_save_evaluation_seconds=time.perf_counter()-started,inference_batch_median_seconds=float(np.median(times)),reload_max_probability_error=float(np.abs(p-rp).max()),curves=artifact.get('curves'),parameters=artifact.get('parameters'))
    rows.append(row);save_json(out/f'{phase}-results.json',rows);print(phase,subject,kind,seed,'val',row['validation']['balanced_accuracy'],'eval',row['balanced_accuracy'],flush=True)
 save_json(out/f'{phase}-diagnostics.json',diagnostics);save_json(out/f'{phase}-artifact-manifest.json',dict(dataset_manifest_hash=manifest_hash,protocol_hash=sha(out/'protocol.json'),artifacts=artifacts));return rows

def sanity(out,data,selected):
 results=[]
 for subject,split in data.items():
  X,y,_,m=split[4];T,ty,_,_=split[12];cfg=m['configuration'];d=CovarianceDecoder(selected,cfg).fit(X,y);p=d.predict_proba(T,cfg['channels'],160)
  perm=np.random.default_rng(611).permutation(T.shape[-1]);q=d.predict_proba(T[:,:,perm],cfg['channels'],160)
  for seed in range(901,906):
   shuffled=np.random.default_rng(seed).permutation(y);model_=CovarianceDecoder(selected,cfg).fit(X,shuffled);pred=model_.predict_proba(T,cfg['channels'],160);results.append(dict(subject=subject,permutation_seed=seed,balanced_accuracy=score(ty,pred)['balanced_accuracy'],sample_permutation_max_probability_error=float(np.abs(p-q).max())))
 save_json(out/'development-sanity.json',results)

def verify(out):
 verification=[]
 for phase in ['development','final']:
  manifest_path=out/f'{phase}-manifest.json'
  if not manifest_path.exists():continue
  document=json.loads(manifest_path.read_text());records=document['manifest']['recordings'];models=json.loads((out/f'{phase}-artifact-manifest.json').read_text())
  for r in json.loads((out/f'{phase}-results.json').read_text()):
   path=out/r['checkpoint']
   if sha(path)!=r['checkpoint_sha256']:raise ValueError('Checkpoint changed')
   m=next(m for m in records if m['subject']==r['subject'] and m['run']==12)
   if sha(m['source'])!=m['sha256']:raise ValueError('Recording changed')
   x,y,_,_,_=recording(m['source'],r['subject'],12,'independent-verification',out/'verification-cache',m['configuration']);a=joblib.load(path)
   if a['manifest_hash']!=document['hash'] or a['protocol_hash']!=sha(out/'protocol.json'):raise ValueError('Provenance mismatch')
   p=infer(a,x,m['configuration']['channels'],160);err=float(np.abs(p-np.array(r['probabilities'])).max());assert err<=1e-7;assert np.array_equal(y,r['labels']);assert np.array_equal(p.argmax(1),np.argmax(r['probabilities'],axis=1));verification.append(dict(phase=phase,checkpoint=path.name,max_error=err))
 save_json(out/'independent-verification.json',verification);print('Verified',len(verification),'max',max(r['max_error'] for r in verification),flush=True)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('experiment');parser.add_argument('phase',choices=['develop','final','verify']);args=parser.parse_args();out=Path(args.experiment);protocol=json.loads((out/'protocol.json').read_text());torch.set_num_threads(2)
 with threadpool_limits(limits=2):
  if args.phase=='verify':verify(out);return
  if args.phase=='develop':
   if (out/'selection-lock.json').exists() or (out/'development-results.json').exists():raise ValueError('Development already started; preserve history')
   data,key=load_data(out,'development',protocol['development_subjects']);rows=fit_phase(out,'development',data,key,['mdm','tangent_logistic','bandpower_lda','time_cnn']);scores={k:float(np.mean([r['validation']['balanced_accuracy'] for r in rows if r['kind']==k])) for k in protocol['candidates']};selected=max(['mdm','tangent_logistic'],key=lambda k:scores[k])
   lock=dict(selected=selected,development_validation=scores,protocol_hash=sha(out/'protocol.json'),sources=source_hashes(),locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),final_subjects=protocol['final_subjects']);save_json(out/'selection-lock.json',lock);sanity(out,data,selected);print('LOCKED',selected,scores,flush=True)
  else:
   lock=json.loads((out/'selection-lock.json').read_text())
   if lock['protocol_hash']!=sha(out/'protocol.json') or lock['sources']!=source_hashes():raise ValueError('Locked protocol/source changed')
   if (out/'final-started.json').exists():raise ValueError('Final evaluation already started; no rerun/tuning')
   for s in protocol['final_subjects']:
    if list((ROOT/'data/physionet').rglob(f'S{s:03}')):raise ValueError('Fresh subject already present before final download')
   save_json(out/'final-started.json',dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selection=lock));data,key=load_data(out,'final',protocol['final_subjects']);fit_phase(out,'final',data,key,[lock['selected'],'bandpower_lda','time_cnn'])
if __name__=='__main__':main()
