"""Paired development summaries: seeds averaged within each participant."""
import json
import numpy as np
from . import human_rest_experiment as h

def summarize(rows):
 fields={'gated_ba':lambda r:r['gates']['0.5']['classification']['balanced_accuracy'],'raw_ba':lambda r:r['raw']['balanced_accuracy'],'rest_occupancy':lambda r:r['gates']['0.5']['command']['rest_command_occupancy'],'timely_movement':lambda r:r['gates']['0.5']['command']['timely_movement_fraction'],'rest_events_per_minute':lambda r:r['gates']['0.5']['command']['established_new_rest_events_per_minute'],'sustained_stopping':lambda r:r['gates']['0.5']['command']['timely_sustained_stop_fraction']}
 people={}
 for subject in sorted({r['subject'] for r in rows}):
  people[str(subject)]={}
  for arm in ['reference','rest_weighted','lda']:
   selected=[r for r in rows if r['subject']==subject and r['arm']==arm]
   if selected:people[str(subject)][arm]={key:float(np.mean([extract(r) for r in selected])) for key,extract in fields.items()}
 paired=[]
 for subject,arms in people.items():
  if 'reference' not in arms or 'rest_weighted' not in arms:continue
  delta={k:arms['rest_weighted'][k]-arms['reference'][k] for k in fields}
  passed=arms['rest_weighted']['timely_movement'] > 0 and delta['rest_occupancy']<=-.05 and delta['gated_ba']>=-.02 and delta['timely_movement']>=-.05 and delta['rest_events_per_minute']<=0
  paired.append(dict(subject=subject,delta=delta,accepted=passed))
 means={arm:{k:float(np.mean([a[arm][k] for a in people.values() if arm in a])) for k in fields} for arm in ['reference','rest_weighted','lda'] if any(arm in a for a in people.values())}
 return dict(scope='exploratory development only; recording-run held out, subjects previously inspected',per_subject=people,paired=paired,means=means,complete_subjects=len(paired))

def main():
 out=h.ROOT/(h.ROOT/'artifacts/rest-weight-development-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());h.write_json(out/'summary.json',summarize(rows));print(json.dumps(summarize(rows),indent=2))
if __name__=='__main__':main()
