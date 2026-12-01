"""Descriptive decision-level errors by time since instructed transition."""
import json
import numpy as np
from . import human_rest_experiment as h
from .rest_control import class_metrics

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());rows=json.loads((out/'results.json').read_text());result=[]
 for row in rows:
  record=next(r for r in manifest['recordings'] if r['subject']==row['subject'] and r['run']==12)
  with np.load(out/(row['checkpoint'].rsplit('.',1)[0]+'-trace.npz')) as trace:
   ends=trace['ends'];age=np.full(len(ends),np.nan)
   for a in record['annotations']:
    mask=(ends>=a['start_sample'])&(ends<a['end_sample']);age[mask]=(ends[mask]-a['start_sample'])/160
   assert np.isfinite(age).all()
   bins=[]
   for left,right in [(0,.5),(.5,1),(1,2),(2,10)]:
    mask=(age>=left)&(age<right);labels=trace['labels'];commands=trace['commands_0.5'];rest=mask&(labels==0);movement=mask&(labels!=0)
    bins.append(dict(start_seconds=left,end_seconds=right,count=int(mask.sum()),raw=class_metrics(labels[mask],trace['probabilities'][mask].argmax(1)),gated=class_metrics(labels[mask],commands[mask]),rest_decisions_nonzero=float(np.mean(commands[rest]!=0)) if rest.any() else None,movement_decisions_correct=float(np.mean(commands[movement]==labels[movement])) if movement.any() else None))
   result.append(dict(subject=row['subject'],arm=row['arm'],seed=row['seed'],bins=bins))
 h.write_json(out/'transition-time-profile.json',result)
 for arm in ['pure','mixed']:
  selected=[r for r in result if r['arm']==arm]
  print(arm,[(i,round(float(np.mean([r['bins'][i]['rest_decisions_nonzero'] for r in selected])),3),round(float(np.mean([r['bins'][i]['movement_decisions_correct'] for r in selected])),3)) for i in range(4)])
if __name__=='__main__':main()
