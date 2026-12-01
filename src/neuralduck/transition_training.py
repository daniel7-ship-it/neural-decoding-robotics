"""Matched-budget pure versus transition-inclusive EEG development experiment."""
import datetime,json,uuid
from pathlib import Path
import numpy as np
from . import human_rest_experiment as h
from .eeg_stream import training_windows

START='2026-11-09T18:23:01.0346935+00:00'

def create_experiment(root):
 out=Path(root)/uuid.uuid4().hex;out.mkdir(parents=True,exist_ok=False);return out

def transition_pool(stream):
 meta=stream['metadata'];xs=[];ys=[];bounds=[]
 if meta['run'] not in (4,8):raise ValueError('Training recordings only')
 if meta['sampling_hz'] != 160 or np.asarray(stream['electrodes']).ndim != 2 or stream['electrodes'].shape[0] != 64:raise ValueError('Expected64-channel160Hz training stream')
 for a in meta['annotations']:
  for offset in (.2,.5,1.,1.5):
   end=a['start_sample']+round(offset*160);start=end-320
   if start<0 or end>a['end_sample']:continue
   xs.append(stream['electrodes'][:,start:end]);ys.append(a['label']);bounds.append(dict(subject=meta['subject'],run=meta['run'],trial_id=a['trial_id'],label=a['label'],start_sample=start,end_sample=end,transition=True))
 return np.stack(xs),np.array(ys),bounds

def matched(streams):
 pure=[training_windows(streams[r]) for r in (4,8)];trans=[transition_pool(streams[r]) for r in (4,8)]
 X=np.concatenate([a[0] for a in pure]);y=np.concatenate([a[1] for a in pure]);b=sum([a[2] for a in pure],[])
 T=np.concatenate([a[0] for a in trans]);ty=np.concatenate([a[1] for a in trans]);tb=sum([a[2] for a in trans],[])
 rng=np.random.default_rng(712);mixed=X.copy();mb=list(b)
 for label in (0,1,2):
  indices=np.flatnonzero(y==label);replace=rng.choice(indices,len(indices)//2,replace=False);pool=np.flatnonzero(ty==label);chosen=rng.choice(pool,len(replace),replace=len(pool)<len(replace))
  mixed[replace]=T[chosen]
  for i,j in zip(replace,chosen):mb[i]=tb[j]
 return dict(pure=(X,y,b),mixed=(mixed,y.copy(),mb))

def initialize():
 out=create_experiment(h.ROOT/'artifacts/transition-training');p=dict(started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),locked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),subjects=[2,3,4,5,6],seeds=[101,202],training_runs=[4,8],evaluation_run=12,scope='development only, previously inspected subjects',window='320past samples ending0.2/0.5/1/1.5s after instruction; target annotation at decision; no future samples',sampling='seed712 replace half of each pure class with transition windows; exact same sample count and class labels/order',normalization='train-only per-arm sampled window channel mean/std, identical fitting rule',updates=40,architecture=27987,loss='original class-balanced cross entropy',gate=.5,acceptance=dict(gain_ba=.02,gain_timely=.05,max_rest_increase=.02,max_events_increase=1.,max_stop_drop=.05,max_delay_increase=.2,min_timely=.5),source_hash=h.sha(__file__))
 h.write_json(out/'protocol.json',p)
 locks={}
 for name in ['transition_training.py','transition_training_run.py','rest_weight_development.py','human_rest_experiment.py','eeg_stream.py','rest_control.py']:
  source=h.ROOT/'src/neuralduck'/name;(out/name).write_bytes(source.read_bytes());locks[name]=h.sha(source)
 h.write_json(out/'implementation-lock.json',locks)
 (h.ROOT/'artifacts/transition-training-current.txt').write_text(str(out.relative_to(h.ROOT)));return out

if __name__=='__main__':print(initialize())
