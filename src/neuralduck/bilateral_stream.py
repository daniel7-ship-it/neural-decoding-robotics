"""Isolated continuous EEG path, parity-checked against the historical epoch loader.

Source annotations are metadata/supervision only. Filters use past/present samples;
no labels or cue times are appended to electrode windows.
"""
import copy,hashlib,json
from pathlib import Path
import mne,numpy as np
from mne.datasets import eegbci
from scipy.signal import butter,sosfilt
from .eeg_config import CONFIG
from .eeg_research import fingerprint

CLASS_MAP={'T0':0,'T1':1,'T2':2}
CLASS_NAMES=['rest','both_hands','both_feet']

def read_bilateral_stream(path,subject,run,cache,selected=None):
 if run not in (6,10,14):raise ValueError('Only bilateral imagery runs6/10/14 supported')
 path=Path(path);cfg=copy.deepcopy(CONFIG);cfg['annotations']=CLASS_MAP.copy();cfg['selected_channels']=list(selected) if selected is not None else None;cfg['sampling_hz']=160.;cfg['implementation_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 key=fingerprint([path],cfg);cached=Path(cache)/f'{key}.npz';cached.parent.mkdir(parents=True,exist_ok=True)
 if cached.exists():
  with np.load(cached,allow_pickle=False) as d:return dict(electrodes=d['electrodes'],referenced=d['referenced'],metadata=json.loads(str(d['metadata'])),cache_hit=True)
 raw=mne.io.read_raw_edf(path,preload=True,verbose=False);eegbci.standardize(raw);raw.pick('eeg');sf=float(raw.info['sfreq'])
 if sf!=160 or len(raw.ch_names)!=64 or len(set(raw.ch_names))!=64:raise ValueError('Expected64 unique EEG channels at160Hz')
 
 if selected is not None:raw.pick(list(selected));raw.reorder_channels(list(selected))
 data=raw.get_data()
 if not np.isfinite(data).all():raise ValueError('Nonfinite source recording; preserve failure, do not replace subject')
 data-=data.mean(axis=0,keepdims=True);f=cfg['filter'];electrodes=sosfilt(butter(f['order'],[f['low_hz'],f['high_hz']],btype='bandpass',fs=sf,output='sos'),data,axis=-1).astype('float32');annotations=[]
 for i,(onset,duration,label) in enumerate(zip(raw.annotations.onset,raw.annotations.duration,raw.annotations.description)):
  if label not in CLASS_MAP:raise ValueError('Unsupported annotation')
  a=max(0,int(round((float(onset)-raw.first_time)*sf)));b=int(min(raw.n_times,int(round((float(onset)+float(duration)-raw.first_time)*sf))))
  if b<=a:continue
  if annotations and a<annotations[-1]['end_sample']:raise ValueError('Overlapping task annotations')
  annotations.append(dict(trial_id=i,annotation=label,label=CLASS_MAP[label],start_sample=a,end_sample=b))
 if not annotations or {a['label'] for a in annotations}!={0,1,2}:raise ValueError('Missing required rest/left/right annotations')
 covered=sum(a['end_sample']-a['start_sample'] for a in annotations);evaluation_end=annotations[-1]['end_sample'];tail=int(raw.n_times)-evaluation_end
 if annotations[0]['start_sample']!=0 or covered!=evaluation_end or tail<0 or tail>int(sf):raise ValueError('Unsupported annotation gap/padding; do not invent labels')
 cfg['channels']=list(raw.ch_names);meta=dict(source=str(path.resolve()),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),subject=int(subject),run=int(run),sampling_hz=sf,n_samples=int(raw.n_times),evaluation_end_sample=evaluation_end,unlabeled_tail_samples=tail,configuration=cfg,class_names=CLASS_NAMES,cache_fingerprint=key,annotations=annotations)
 referenced=data.astype('float32');np.savez_compressed(cached,electrodes=electrodes,referenced=referenced,metadata=json.dumps(meta))
 return dict(electrodes=electrodes,referenced=referenced,metadata=meta,cache_hit=False)

def training_windows(stream):
 """Three predeclared pure-state anchors per interval; callers split runs first."""
 meta=stream['metadata'];sf=meta['sampling_hz'];length=int(2*sf);xs=[];ys=[];trials=[]
 for a in meta['annotations']:
  for offset in (3.,3.5,4.):
   end=a['start_sample']+int(round(offset*sf));start=end-length
   if start<a['start_sample']+int(sf) or end>a['end_sample']:continue
   xs.append(stream['electrodes'][:,start:end]);ys.append(a['label']);trials.append(dict(subject=meta['subject'],run=meta['run'],trial_id=a['trial_id'],label=a['label'],start_sample=start,end_sample=end))
 if not xs:raise ValueError('No training windows')
 return np.stack(xs),np.asarray(ys,dtype='int64'),trials

def continuous_windows(stream):
 meta=stream['metadata'];sf=meta['sampling_hz'];length=int(2*sf);step=int(.1*sf);ends=np.arange(length,meta['evaluation_end_sample'],step,dtype='int64');x=np.stack([stream['electrodes'][:,end-length:end] for end in ends]);labels=np.full(len(ends),-1,dtype='int64');stable=np.zeros(len(ends),dtype=bool)
 for a in meta['annotations']:
  mask=(ends>=a['start_sample'])&(ends<a['end_sample']);labels[mask]=a['label'];stable[mask]=ends[mask]-length>=a['start_sample']
 q=meta['configuration']['quality'];good=np.array([bool(np.max(np.abs(stream['referenced'][:,end-length:end]))<=q['peak_volts'] and np.all(np.ptp(stream['referenced'][:,end-length:end],axis=1)>=q['minimum_ptp_volts'])) for end in ends])
 if np.any(labels<0):raise ValueError('Unlabeled decision time')
 return x,ends,labels,stable,good
