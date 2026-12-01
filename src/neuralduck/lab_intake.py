"""Validated lab EEG intake. This module never issues robot commands."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
SCALES={'V':1.,'mV':1e-3,'uV':1e-6}
CLASSES={'rest','left_hand','right_hand','both_hands','both_feet'}

def load_session(folder):
 folder=Path(folder);meta=json.loads((folder/'session.json').read_text(encoding='utf-8'));required=['subject_id','session_id','sampling_hz','channels','reference','ground','units','data_file','layout']
 if any(k not in meta for k in required):raise ValueError('Missing metadata: '+','.join(k for k in required if k not in meta))
 channels=meta['channels'];sf=float(meta['sampling_hz'])
 if not isinstance(channels,list) or not channels or any(not isinstance(c,str) or not c.strip() for c in channels) or len(set(channels))!=len(channels):raise ValueError('Unique ordered channel names required')
 if not np.isfinite(sf) or sf<=60:raise ValueError('Sampling rate must exceed60Hz for planned8-30Hz processing')
 if any('REPLACE' in str(meta[k]) for k in ['reference','ground']):raise ValueError('Replace template acquisition fields with actual values')
 if not meta['reference'] or not meta['ground'] or not meta['subject_id'] or not meta['session_id']:raise ValueError('Reference, ground and session identity required')
 path=(folder/meta['data_file']).resolve()
 if not path.is_relative_to(folder.resolve()):raise ValueError('Recording must reside inside session folder')
 if meta['layout'] not in ['channels_by_samples','samples_by_channels']:raise ValueError('Explicit layout required')
 timestamps=None
 if path.suffix.lower()=='.npz':
  with np.load(path,allow_pickle=False) as d:
   x=d['samples'].copy();timestamps=d['timestamps'].copy() if 'timestamps' in d else None
 elif path.suffix.lower()=='.csv':x=np.loadtxt(path,delimiter=',',skiprows=int(meta.get('csv_header_rows',0)))
 elif path.suffix.lower()=='.edf':
  import mne
  raw=mne.io.read_raw_edf(path,preload=True,verbose=False)
  if raw.ch_names!=channels or not np.isclose(raw.info['sfreq'],sf):raise ValueError('EDF channel order or sampling rate differs from metadata')
  if meta['units']!='V' or meta['layout']!='channels_by_samples':raise ValueError('EDF intake uses MNE SI volts, channels_by_samples')
  x=raw.get_data()
 else:raise ValueError('Supported formats: NPZ(samples), numeric CSV, EDF')
 if meta['layout']=='samples_by_channels':x=x.T
 if x.ndim!=2 or x.shape[0]!=len(channels) or x.shape[1]<round(sf*2) or not np.isfinite(x).all():raise ValueError('Invalid shape, fewer than2seconds, or nonfinite samples')
 if meta['units']=='ADC_counts':
  scale=np.asarray(meta.get('volts_per_count',[]),dtype=float);offset=np.asarray(meta.get('offset_counts',[]),dtype=float)
  if scale.shape!=(len(channels),) or offset.shape!=scale.shape or not np.isfinite(scale).all() or np.any(scale<=0) or not np.isfinite(offset).all():raise ValueError('ADC requires positive volts_per_count and offset_counts for each channel')
  x=(x-offset[:,None])*scale[:,None]
 elif meta['units'] in SCALES:x=x*SCALES[meta['units']]
 else:raise ValueError('Units must be V,mV,uV,ADC_counts')
 if timestamps is not None:
  if timestamps.shape!=(x.shape[1],) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps)<=0) or not np.allclose(np.diff(timestamps),1/sf,rtol=.05,atol=1e-6):raise ValueError('Timestamp gap, duplicate, or incompatible sampling rate')
 events=json.loads((folder/'events.json').read_text(encoding='utf-8'));last=0
 for event in events:
  a,b=event['start_sample'],event['end_sample']
  if type(a)!=int or type(b)!=int or a<last or b<=a or b>x.shape[1] or event['instruction'] not in CLASSES:raise ValueError('Invalid, overlapping or out-of-bounds event')
  last=b
 quality=dict(flat_channels=[channels[i] for i in range(len(channels)) if np.ptp(x[i])<1e-9],peak_microvolts=np.max(np.abs(x),axis=1).tolist())
 quality['peak_microvolts']=(np.max(np.abs(x),axis=1)*1e6).tolist()
 return x,meta,events,dict(data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),metadata_sha256=hashlib.sha256((folder/'session.json').read_bytes()).hexdigest(),events_sha256=hashlib.sha256((folder/'events.json').read_bytes()).hexdigest(),quality=quality,timestamps='checked' if timestamps is not None else 'not supplied; gaps cannot be verified')

def main():
 p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();x,m,e,provenance=load_session(a.folder)
 if a.output.exists():raise FileExistsError('Preserve previous intake; choose new output folder')
 a.output.mkdir(parents=True);np.savez_compressed(a.output/'validated-volts.npz',samples=x);report=dict(status='validated recording; not approved for robot control',channels=m['channels'],sampling_hz=m['sampling_hz'],samples=x.shape[1],duration_seconds=x.shape[1]/m['sampling_hz'],reference=m['reference'],instructions=sorted(set(v['instruction'] for v in e)),provenance=provenance,model_compatibility='not assessed: requires personal calibration and matching montage/rate/reference',robot_enabled=False);(a.output/'intake-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');(a.output/'session.json').write_text(json.dumps(m,indent=2));(a.output/'events.json').write_text(json.dumps(e,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
