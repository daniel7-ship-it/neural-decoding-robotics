"""Supplemental sustained-stop audit; never changes locked primary scoring."""
import json,numpy as np
from . import human_rest_experiment as h

def sustained_delay(starts,commands,onset,sampling_hz=160):
 for i,t in enumerate(starts):
  if np.all(np.asarray(commands)[i:]==0):return float((t-onset)/sampling_hz)
 return None

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());rows=json.loads((out/'results.json').read_text());audit=[]
 for row in rows:
  meta=next(r for r in manifest['recordings'] if r['subject']==row['subject'] and r['run']==12)
  with np.load(out/(row['checkpoint'].rsplit('.',1)[0]+'-trace.npz')) as trace:
   ends=trace['ends'];commands=trace['commands_0.5'];stops=np.r_[ends[1:],meta['evaluation_end_sample']];details=[]
   for a in meta['annotations']:
    if a['label']!=0 or a['start_sample']<ends[0]:continue
    mask=(stops>a['start_sample'])&(ends<a['end_sample']);starts=np.maximum(ends[mask],a['start_sample']);delay=sustained_delay(starts,commands[mask],a['start_sample']);details.append(dict(trial_id=a['trial_id'],first_sustained_delay=delay,timely=delay is not None and delay<=1.))
   supplemental=float(np.mean([d['timely'] for d in details]));primary=row['gates']['0.5']['command']['timely_sustained_stop_fraction'];audit.append(dict(subject=row['subject'],arm=row['arm'],seed=row['seed'],locked_primary=primary,supplemental=supplemental,details=details))
 h.write_json(out/'supplemental-stop-audit.json',dict(note='Descriptive correction diagnostic only; primary criteria/results unchanged',models=audit))
 print('Models with changed stop fraction',sum(r['locked_primary']!=r['supplemental'] for r in audit))
if __name__=='__main__':main()
