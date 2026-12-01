"""Frozen-model gate selection on run8, evaluation on run12; no training."""
import datetime,json,time,uuid
import numpy as np,torch
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream,continuous_windows
from .probability_gate import replay
from .rest_scoring import summarize_commands

def score(stream,ends,labels,p,config):
 cmd=replay(p,ends,config);return dict(classification=h.class_metrics(labels,cmd),command=summarize_commands(stream['metadata']['annotations'],ends,cmd,stream['metadata']['evaluation_end_sample'])),cmd

def aggregate(rows):
 people=[]
 for subject in sorted({r['subject'] for r in rows}):
  selected=[r for r in rows if r['subject']==subject];people.append(dict(ba=np.mean([r['score']['classification']['balanced_accuracy'] for r in selected]),movement=np.mean([r['score']['command']['timely_movement_fraction'] for r in selected]),rest=np.mean([r['score']['command']['rest_command_occupancy'] for r in selected]),events=np.mean([r['score']['command']['established_new_rest_events_per_minute'] for r in selected]),stop=np.mean([r['score']['command']['timely_sustained_stop_fraction'] for r in selected])))
 return {k:float(np.mean([r[k] for r in people])) for k in people[0]}

def main():
 torch.set_num_threads(2);out=h.ROOT/'artifacts/probability-gate'/uuid.uuid4().hex;out.mkdir(parents=True);(h.ROOT/'artifacts/probability-gate-current.txt').write_text(str(out.relative_to(h.ROOT)))
 old=h.ROOT/(h.ROOT/'artifacts/human-rest-current.txt').read_text().strip();manifest=json.loads((old/'development-manifest.json').read_text());configs=[None,dict(enter=.65,retain=.5,rest=.5),dict(enter=.8,retain=.5,rest=.5)]
 protocol=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),subjects=[2,3,4,5,6],seeds=[101,202],training_run=4,validation_run=8,evaluation_run=12,scope='exploratory development-only, previously inspected participants',configs=configs,selection='qualify movement>=.5,rest<=.05,events<=1,stop>=.8; select highest BA then lower rest; if no candidate qualifies retain original',acceptance='evaluation BA gain>=.02, movement>=.5 and drop<=.05, rest occupancy decrease>=.05, event rate no increase, stopping drop<=.05, median/p95 response delay increase<=.2s; nonresponses separate',scoring='v2;v1 preserved',implementation_revision='expiry-before-retention correction; repeated development data',gate_sha256=h.sha(h.ROOT/'src/neuralduck/probability_gate.py'),scorer_sha256=h.sha(h.ROOT/'src/neuralduck/rest_scoring.py'))
 h.write_json(out/'protocol.json',protocol);h.write_json(out/'dataset-manifest.json',manifest)
 models=[]
 for s in protocol['subjects']:
  for seed in protocol['seeds']:
   path=old/f'development-{s}-one_run-cnn-{seed}.pt';a=h.load_artifact(path)
   if a['training_runs']!=[4] or any(b['run']!=4 for b in a['training_windows']):raise ValueError('Training split violation')
   models.append((s,seed,path,a))
 h.write_json(out/'model-manifest.json',[dict(subject=s,seed=seed,path=str(path),sha256=h.sha(path),training_runs=a['training_runs']) for s,seed,path,a in models]);validation=[];evaluation=[];probability_audit=[]
 with threadpool_limits(limits=2):
  for phase,run in [('validation',8),('evaluation',12)]:
   if phase=='evaluation':
    summaries=[aggregate([r for r in validation if r['config_index']==i]) for i in range(len(configs))];eligible=[i for i in (1,2) if summaries[i]['movement']>=.5 and summaries[i]['rest']<=.05 and summaries[i]['events']<=1 and summaries[i]['stop']>=.8];chosen=max(eligible,key=lambda i:(summaries[i]['ba'],-summaries[i]['rest'])) if eligible else 0
    h.write_json(out/'gate-lock.json',dict(locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),selected_index=chosen,selected=configs[chosen],validation=summaries,qualified=bool(eligible)));print('Locked gate',chosen,flush=True)
   for subject,seed,path,a in models:
    source=next(r for r in manifest['manifest']['recordings'] if r['subject']==subject and r['run']==run);stream=read_stream(source['source'],subject,run,h.ROOT/'data/human-rest-stream-cache');X,ends,labels,stable,quality=continuous_windows(stream);p=h.predict(a,X,a['configuration']['channels'],160)
    correct=p.argmax(1)==labels;probability_audit.append(dict(phase=phase,subject=subject,seed=seed,raw=h.class_metrics(labels,p.argmax(1)),correct_max_probability_quantiles=np.quantile(p.max(1)[correct],[.1,.5,.9]).tolist() if correct.any() else None,incorrect_max_probability_quantiles=np.quantile(p.max(1)[~correct],[.1,.5,.9]).tolist() if (~correct).any() else None,high_probability_errors=int(((p.max(1)>=.8)&~correct).sum())))
    for i in range(len(configs)) if phase=='validation' else sorted(set([0,chosen])):
     scored,cmd=score(stream,ends,labels,p,configs[i]);row=dict(subject=subject,seed=seed,config_index=i,raw=h.class_metrics(labels,p.argmax(1)),score=scored);(validation if phase=='validation' else evaluation).append(row)
     np.savez_compressed(out/f'{phase}-{subject}-{seed}-{i}.npz',ends=ends,labels=labels,stable=stable,probabilities=p,commands=cmd)
    h.write_json(out/f'{phase}-results.json',validation if phase=='validation' else evaluation);h.write_json(out/'probability-audit.json',probability_audit);print(phase,subject,seed,flush=True)
 h.write_json(out/'summary.json',dict(selected_index=chosen,reference=aggregate([r for r in evaluation if r['config_index']==0]),selected=aggregate([r for r in evaluation if r['config_index']==chosen]),qualified=bool(eligible)));h.write_json(out/'finished.json',dict(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
if __name__=='__main__':main()
