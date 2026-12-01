"""Locked rest-inclusive recording-budget comparison; CPU only."""
import argparse,datetime,hashlib,json,time,uuid
from pathlib import Path
import joblib,numpy as np,torch
from torch import nn
from threadpoolctl import threadpool_limits
from mne.datasets import eegbci
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from .human_eeg_benchmark import ROOT,model
from .feature_benchmark import bandpower
from .eeg_stream import read_stream,training_windows,continuous_windows,CLASS_NAMES
from .rest_control import gate_trace,class_metrics,summarize_commands
from .eeg_pipeline import digest

ARMS={'one_run':[4],'two_runs':[4,8]}
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
def sources():
 return {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/neuralduck/eeg_stream.py',ROOT/'src/neuralduck/rest_control.py',ROOT/'src/neuralduck/eeg_config.py',ROOT/'src/neuralduck/human_eeg_benchmark.py',ROOT/'src/neuralduck/feature_benchmark.py']}
def architecture():
 net=model();net[-1]=nn.Linear(16,3);return net

def initialize():
 out=ROOT/'artifacts/human-rest'/uuid.uuid4().hex;out.mkdir(parents=True)
 inventory=sorted({p.name for p in (ROOT/'data/physionet').rglob('S[0-9][0-9][0-9]') if p.is_dir()})
 if any(f'S{s:03}' in inventory for s in range(28,36)):raise ValueError('Confirmation people already downloaded')
 protocol=dict(schema=1,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),question='Does a second rest-inclusive training recording improve a fixed small neural decoder?',scope='personalized cross-run replay, not subject-independent transfer or live control',development_subjects=[2,3,4,5,6],final_subjects=list(range(28,36)),previously_inspected_subjects=list(range(1,28)),inventory_before_download=inventory,arms=ARMS,evaluation_run=12,classes=CLASS_NAMES,annotation_map={'T0':0,'T1':1,'T2':2},preprocessing='historical average reference, causal Butterworth4 8-30Hz,64channels,160Hz,volts; real-EDF parity required',training_windows='2s pure-state anchors ending3/3.5/4s after onset; start>=onset+1s; runs split before windows; overlap is not independent data',continuous_windows='2s causal lookback every100ms; initial2s acquisition excluded; end-exclusive samples available at decision; hold commands to recording end',neural=dict(parameters=27987,updates=40,learning_rate=.001,batch='full',seeds=[101,202,303],checkpoint='final40-update weights; no final-person early selection',normalization='training-only channel mean/std, scale clip1e-8',class_weights='training n/(3*class_count)'),statistical='192 bandpowers; train StandardScaler; shrinkage-auto lsqr LDA, uniform3class priors',maximum_configurations='two recording arms, one architecture,3seeds, one LDA per arm; no filter/channel/architecture sweep',gate=dict(threshold_candidates=[.50,.65,.80],consecutive=2,expiry_seconds=.25,selection='average gated macroBA equally over people and CNN/LDA x arm groups, averaging seeds first; prefer candidates with movement recalls>=.70 each, timely movement>=.70, rest occupancy<=.05, establishednewrest<=1/min; if none choose highest macroBA and mark unqualified; tie higher threshold; one global gate',movement_deadline_seconds=3.,stop_deadline_seconds=1.,established_rest_after_seconds=2.),metric_definitions=dict(classification='all-decision and pure-window confusion/recall separate',command='integer-sample piecewise hold, split at annotation boundaries',rest='0->nonzero activation; direction switches not new; intersectingT0 count includes carryover; start beforeT0 is carryover; new start>=T0+2s established; earlier new separate',exposure='exact observedT0 after initial2s; established afterT0+2s; no long-uninterrupted-rest claim',movement='complete observed intervals; already-correct command at onset gives delay0 but rest errors counted; misses separate from responder delay quantiles',occupancy='duration-weighted correct fraction; interruptions departures from correct; wrong direction opposite nonzero',stop='first zero begins<=1s AND all subsequent commands remain zero throughT0; partial initialT0 excluded; incoming-moving subset recorded'),primary='paired participant-mean gated3class BA gain two-run minus one-run CNN; seed means within people',uncertainty=dict(bootstrap=10000,seed=712,unit='participant',ci95=True,rest_rate='person bootstrap plus descriptive one-sided Poisson zero-event upper bound; dependence caveat'),acceptance='CNNtwo gain>=.05 with positive paired95% lower bound; each movement class recall>=.70, timely movement>=.70, rest occupancy<=.05, establishednewrest<=1/min, timely sustained stops>=.80, no increase wrong-direction episode fraction vs one-run',quality='all trials/people retained despite flags; nonfinite source fails without replacement',sanity='person2 one-run CNN401 fixed901 training-label permutation,40updates; descriptive capacity control only',cpu='2Torch/BLASthreads;30development+48confirmationCNNfits40updates,10+16LDAfits,1development shufflefit',download='24EDFs28-35 runs4/8/12 only after gate/source lock;~62MB,max100MB,no replacements',final_policy='one execution, refuse final-started.json; no final tuning',browser='in-app only, never auto-open desktop browser',sources=['https://physionet.org/content/eegmmidb/1.0.0/','https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html'])
 protocol['unlabeled_padding']='Preserve full source and physical sample count; score contiguous annotated extent only; record unlabelled EOF padding<=1s separately, never label it rest. Internal gaps or larger padding fail without replacing people.'
 write_json(out/'protocol.json',protocol);write_json(out/'source-lock.json',sources());write_json(ROOT/'docs/human-rest-protocol.json',dict(experiment=str(out.relative_to(ROOT)),**protocol));(ROOT/'artifacts/human-rest-current.txt').write_text(str(out.relative_to(ROOT)));return out

def fit_neural(training_electrodes,training_labels,seed,updates=40):
 torch.manual_seed(seed);X=np.asarray(training_electrodes,dtype='float32');y=np.asarray(training_labels,dtype='int64')
 if X.ndim!=3 or X.shape[1:]!=(64,320) or not np.isfinite(X).all() or set(np.unique(y))!={0,1,2}:raise ValueError('Invalid training data')
 mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8);weights=(len(y)/(3*np.bincount(y,minlength=3))).astype('float32');x=torch.tensor((X-mean)/scale);target=torch.tensor(y);net=architecture();opt=torch.optim.Adam(net.parameters(),lr=.001);curves=[];started=time.perf_counter()
 for _ in range(updates):
  net.train();opt.zero_grad();loss=nn.functional.cross_entropy(net(x),target,weight=torch.tensor(weights));loss.backward();opt.step();curves.append(float(loss.item()))
 net.eval();return dict(kind='cnn',weights=net.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),class_weights=torch.tensor(weights),training_loss=curves,parameters=sum(p.numel() for p in net.parameters()),training_seconds=time.perf_counter()-started)
def fit_lda(X,y):
 a=bandpower(X);scaler=StandardScaler().fit(a);classifier=LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto',priors=np.ones(3)/3).fit(scaler.transform(a),y);return dict(kind='lda',scaler=scaler,classifier=classifier)
def predict(artifact,electrodes,channels,sampling_hz):
 c=artifact['configuration'];x=np.asarray(electrodes)
 if list(channels)!=c['channels'] or sampling_hz!=160 or x.ndim!=3 or not len(x) or x.shape[1:]!=(64,320) or not np.isfinite(x).all():raise ValueError('Electrode-only input contract mismatch')
 if artifact['classes']!=CLASS_NAMES:raise ValueError('Class ordering mismatch')
 if artifact['kind']=='lda':return artifact['classifier'].predict_proba(artifact['scaler'].transform(bandpower(x)))
 net=architecture();net.load_state_dict(artifact['weights']);net.eval();pieces=[]
 with torch.inference_mode():
  for batch in np.array_split(x,max(1,int(np.ceil(len(x)/64)))):pieces.append(net(torch.tensor((batch-artifact['mean'].numpy())/artifact['scale'].numpy())).softmax(1).numpy())
 return np.concatenate(pieces)
def load_artifact(path):return torch.load(path,weights_only=True) if Path(path).suffix=='.pt' else joblib.load(path)

def assemble_training(streams,runs):
 if list(runs) not in ([4],[4,8]):raise ValueError('Only the two locked training-run budgets are supported')
 parts=[training_windows(streams[r]) for r in runs];X=np.concatenate([p[0] for p in parts]);y=np.concatenate([p[1] for p in parts]);boundaries=sum([p[2] for p in parts],[])
 if any(r['run'] not in runs or r['run']==12 for r in boundaries):raise ValueError('Training/evaluation leakage')
 return X,y,boundaries

def collect(out,phase,subjects):
 data={};records=[];new_size=0
 for subject in subjects:
  paths=eegbci.load_data(subject,[4,8,12],path=str(ROOT/'data/physionet'),update_path=False,verbose=False);data[subject]={}
  for run,path in zip([4,8,12],paths):
   new_size+=Path(path).stat().st_size
   if phase=='final' and new_size>100_000_000:raise ValueError('Download budget exceeded')
   s=read_stream(path,subject,run,ROOT/'data/human-rest-stream-cache');data[subject][run]=s;records.append(dict(**s['metadata'],usage='training both arms' if run==4 else 'training two-run arm' if run==8 else ('development gate selection' if phase=='development' else 'final evaluation')))
  names=[data[subject][r]['metadata']['configuration']['channels'] for r in [4,8,12]]
  if names[1:]!=[names[0],names[0]]:raise ValueError('Channel order differs across runs')
  print('Loaded',phase,subject,flush=True)
 document=dict(recordings=records);key=digest(document);write_json(out/f'{phase}-manifest.json',dict(manifest=document,hash=key));return data,key

def evaluate(artifact,stream,thresholds):
 X,ends,labels,stable,quality=continuous_windows(stream);cfg=artifact['configuration'];started=time.perf_counter();p=predict(artifact,X,cfg['channels'],160);elapsed=time.perf_counter()-started;raw=p.argmax(1);meta=stream['metadata'];result=dict(raw=class_metrics(labels,raw),raw_pure_windows=class_metrics(labels[stable],raw[stable]),raw_command=summarize_commands(meta['annotations'],ends,raw,meta['evaluation_end_sample']),quality_pass=float(quality.mean()),inference_batch_seconds=elapsed,gates={});commands={}
 for t in thresholds:
  cmd=gate_trace(p,ends,t);key=str(t);result['gates'][key]=dict(classification=class_metrics(labels,cmd),pure_windows=class_metrics(labels[stable],cmd[stable]),command=summarize_commands(meta['annotations'],ends,cmd,meta['evaluation_end_sample']));commands['commands_'+key]=cmd
 return result,dict(ends=ends,labels=labels,stable=stable,quality=quality,probabilities=p,**commands)

def fit_phase(out,phase,data,manifest_hash,thresholds):
 protocol=json.loads((out/'protocol.json').read_text());rows=[];artifacts=[]
 for subject,streams in data.items():
  for arm,runs in ARMS.items():
   X,y,boundaries=assemble_training(streams,runs)
   for kind in ['cnn','lda']:
    for seed in protocol['neural']['seeds'] if kind=='cnn' else [0]:
     artifact=fit_neural(X,y,seed) if kind=='cnn' else fit_lda(X,y);artifact.update(configuration=streams[4]['metadata']['configuration'],classes=CLASS_NAMES,subject=subject,arm=arm,seed=seed,training_runs=runs,training_windows=boundaries,training_class_counts=np.bincount(y,minlength=3).tolist(),manifest_hash=manifest_hash,protocol_hash=sha(out/'protocol.json'),source_hashes=sources(),phase=phase)
     stem=f'{phase}-{subject}-{arm}-{kind}-{seed}';path=out/(stem+('.pt' if kind=='cnn' else '.joblib'))
     if kind=='cnn':torch.save(artifact,path)
     else:joblib.dump(artifact,path)
     restored=load_artifact(path);train_p=predict(restored,X,artifact['configuration']['channels'],160);evaluation,trace=evaluate(restored,streams[12],thresholds);check=predict(restored,continuous_windows(streams[12])[0],artifact['configuration']['channels'],160);np.testing.assert_allclose(trace['probabilities'],check,atol=1e-7,rtol=0)
     np.savez_compressed(out/(stem+'-trace.npz'),**trace);row=dict(subject=subject,arm=arm,kind=kind,seed=seed,checkpoint=path.name,checkpoint_hash=sha(path),trace=stem+'-trace.npz',training_windows=len(y),training_class_counts=np.bincount(y,minlength=3).tolist(),training=class_metrics(y,train_p.argmax(1)),training_loss=artifact.get('training_loss'),parameters=artifact.get('parameters'),reload_max_error=float(np.abs(check-trace['probabilities']).max()),**evaluation);rows.append(row);artifacts.append(dict(file=path.name,sha256=sha(path)));write_json(out/f'{phase}-results.json',rows)
     print(phase,subject,arm,kind,seed,'rawBA',row['raw']['balanced_accuracy'],flush=True)
 write_json(out/f'{phase}-artifact-manifest.json',dict(protocol_hash=sha(out/'protocol.json'),dataset_manifest_hash=manifest_hash,artifacts=artifacts));return rows

def select_gate(rows,thresholds):
 scores=[];subjects=sorted({r['subject'] for r in rows})
 for t in thresholds:
  groups=[]
  for s in subjects:
   for arm in ARMS:
    for kind in ['cnn','lda']:
     selected=[r['gates'][str(t)] for r in rows if r['subject']==s and r['arm']==arm and r['kind']==kind];groups.append(dict(ba=float(np.mean([r['classification']['balanced_accuracy'] for r in selected])),recall=np.mean([r['classification']['recall'] for r in selected],axis=0).tolist(),timely=float(np.mean([r['command']['timely_movement_fraction'] for r in selected])),rest=float(np.mean([r['command']['rest_command_occupancy'] for r in selected])),rate=float(np.mean([r['command']['established_new_rest_events_per_minute'] for r in selected]))))
  recall=np.mean([g['recall'] for g in groups],axis=0);qualified=bool(min(recall[1:])>=.7 and np.mean([g['timely'] for g in groups])>=.7 and np.mean([g['rest'] for g in groups])<=.05 and np.mean([g['rate'] for g in groups])<=1.)
  scores.append(dict(threshold=t,balanced_accuracy=float(np.mean([g['ba'] for g in groups])),qualified=qualified,recall=recall.tolist(),rest_occupancy=float(np.mean([g['rest'] for g in groups])),established_events_per_minute=float(np.mean([g['rate'] for g in groups]))))
 eligible=[r for r in scores if r['qualified']] or scores;chosen=max(eligible,key=lambda r:(r['balanced_accuracy'],r['threshold']));return chosen,scores

def development_sanity(out,stream,cfg,evaluation_stream):
 X,y,b=training_windows(stream);shuffled=np.random.default_rng(901).permutation(y);a=fit_neural(X,shuffled,401);a.update(configuration=cfg,classes=CLASS_NAMES);p=predict(a,X,cfg['channels'],160)
 T,ends,labels,stable,good=continuous_windows(evaluation_stream);ep=predict(a,T,cfg['channels'],160)
 write_json(out/'development-sanity.json',dict(person=2,seed=401,permutation_seed=901,description='Fixed-label-shuffle development training capacity and held-out run12 control; no final-person control or tuning',shuffled_training=class_metrics(shuffled,p.argmax(1)),true_training=class_metrics(y,p.argmax(1)),heldout=class_metrics(labels,ep.argmax(1)),training_loss=a['training_loss']))
 np.savez_compressed(out/'development-sanity-trace.npz',ends=ends,labels=labels,probabilities=ep)

def verify(out):
 result=[]
 for phase in ['development','final']:
  if not (out/f'{phase}-results.json').exists():continue
  manifest=json.loads((out/f'{phase}-manifest.json').read_text());records=manifest['manifest']['recordings']
  if digest(manifest['manifest'])!=manifest['hash']:raise ValueError('Dataset manifest changed')
  for r in json.loads((out/f'{phase}-results.json').read_text()):
   path=out/r['checkpoint']
   if sha(path)!=r['checkpoint_hash']:raise ValueError('Saved model changed')
   a=load_artifact(path)
   if a['manifest_hash']!=manifest['hash'] or a['protocol_hash']!=sha(out/'protocol.json'):raise ValueError('Model provenance mismatch')
   record=next(m for m in records if m['subject']==r['subject'] and m['run']==12)
   if sha(record['source'])!=record['sha256']:raise ValueError('Source recording changed')
   stream=read_stream(record['source'],r['subject'],12,out/'verification-cache');thresholds=[float(k) for k in r['gates']];scored,trace=evaluate(a,stream,thresholds)
   with np.load(out/r['trace'],allow_pickle=False) as old:
    error=float(np.abs(trace['probabilities']-old['probabilities']).max());assert error<=1e-7
    for name in trace:
     if name!='probabilities':np.testing.assert_array_equal(trace[name],old[name])
   for k in ['raw','raw_pure_windows','raw_command','gates','quality_pass']:
    if scored[k]!=r[k]:raise AssertionError('Saved scoring mismatch: '+k)
   result.append(dict(phase=phase,checkpoint=path.name,max_probability_error=error,predictions_commands_scoring='exact'))
 write_json(out/'independent-verification.json',result);print('Verified',len(result),'max error',max(r['max_probability_error'] for r in result),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['initialize','develop','final','verify']);p.add_argument('--experiment');args=p.parse_args();torch.set_num_threads(2)
 with threadpool_limits(limits=2):
  if args.phase=='initialize':print(initialize());return
  out=Path(args.experiment or (ROOT/'artifacts/human-rest-current.txt').read_text().strip());protocol=json.loads((out/'protocol.json').read_text())
  if args.phase=='verify':verify(out);return
  if sources()!=json.loads((out/'source-lock.json').read_text()):raise ValueError('Source changed after protocol creation')
  if args.phase=='develop':
   if (out/'development-started.json').exists():raise ValueError('Development already started; preserve evidence')
   if not (out/'preprocessing-parity.json').exists():raise ValueError('Real EEG preprocessing parity required before training')
   write_json(out/'development-started.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat()));data,key=collect(out,'development',protocol['development_subjects']);rows=fit_phase(out,'development',data,key,protocol['gate']['threshold_candidates']);chosen,scores=select_gate(rows,protocol['gate']['threshold_candidates']);write_json(out/'gate-lock.json',dict(chosen=chosen,all_development_candidates=scores,protocol_hash=sha(out/'protocol.json'),sources=sources(),locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()));development_sanity(out,data[2][4],data[2][4]['metadata']['configuration'],data[2][12]);print('GATE LOCKED',chosen,flush=True)
  else:
   lock=json.loads((out/'gate-lock.json').read_text())
   if lock['protocol_hash']!=sha(out/'protocol.json') or lock['sources']!=sources():raise ValueError('Gate/source lock mismatch')
   if (out/'final-started.json').exists():raise ValueError('Final evaluation already started; no retuning/rerun')
   for s in protocol['final_subjects']:
    if list((ROOT/'data/physionet').rglob(f'S{s:03}')):raise ValueError('Confirmation source already locally present')
   write_json(out/'final-started.json',dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),gate_lock=lock));data,key=collect(out,'final',protocol['final_subjects']);fit_phase(out,'final',data,key,[lock['chosen']['threshold']])
if __name__=='__main__':main()
