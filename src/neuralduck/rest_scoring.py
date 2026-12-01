"""Versioned real EEG scoring; legacy v1 outputs remain byte-compatible."""
import numpy as np
from .rest_control import summarize_commands as legacy

def summarize_commands(annotations,ends,commands,n_samples,sampling_hz=160,version='v2'):
 result=legacy(annotations,ends,commands,n_samples,sampling_hz)
 if version=='v1':return result
 if version!='v2':raise ValueError('Unknown scoring version')
 ends=np.asarray(ends);commands=np.asarray(commands);stops=np.r_[ends[1:],n_samples]
 for rest in result['rests']:
  a=next(a for a in annotations if a['trial_id']==rest['trial_id']);mask=(stops>a['start_sample'])&(ends<a['end_sample']);starts=np.maximum(ends[mask],a['start_sample']);values=commands[mask]
  suffix=np.flatnonzero(np.logical_and.accumulate((values==0)[::-1])[::-1]);delay=float((starts[suffix[0]]-a['start_sample'])/sampling_hz) if len(suffix) else None
  rest['first_zero_delay_seconds']=rest['delay_seconds'];rest['delay_seconds']=delay;rest['sustained']=delay is not None;rest['timely_sustained']=delay is not None and delay<=1.
 result['timely_sustained_stop_fraction']=sum(r['timely_sustained'] for r in result['rests'])/len(result['rests']) if result['rests'] else None
 result['scoring_version']='v2';return result
