"""Score matched transition training without choosing thresholds."""
import json,numpy as np
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());protocol=json.loads((out/'protocol.json').read_text());people={};pairs=[]
 fields={'ba':lambda r:r['gates']['0.5']['classification']['balanced_accuracy'],'timely':lambda r:r['gates']['0.5']['command']['timely_movement_fraction'],'rest':lambda r:r['gates']['0.5']['command']['rest_command_occupancy'],'events':lambda r:r['gates']['0.5']['command']['established_new_rest_events_per_minute'],'stop':lambda r:r['gates']['0.5']['command']['timely_sustained_stop_fraction'],'p95':lambda r:r['gates']['0.5']['command']['delay_p95_seconds']}
 for subject in protocol['subjects']:
  people[str(subject)]={}
  for arm in ['pure','mixed']:
   selected=[r for r in rows if r['subject']==subject and r['arm']==arm]
   if len(selected)!=len(protocol['seeds']):continue
   people[str(subject)][arm]={k:float(np.mean([fn(r) for r in selected])) if all(fn(r) is not None for r in selected) else None for k,fn in fields.items()}
  if len(people[str(subject)])!=2:continue
  a,b=people[str(subject)]['pure'],people[str(subject)]['mixed'];d={k:b[k]-a[k] if b[k] is not None and a[k] is not None else None for k in fields};c=protocol['acceptance']
  passed=(d['ba']>=c['gain_ba'] or d['timely']>=c['gain_timely']) and b['timely']>=c['min_timely'] and d['rest']<=c['max_rest_increase'] and d['events']<=c['max_events_increase'] and d['stop']>=-c['max_stop_drop'] and d['p95'] is not None and d['p95']<=c['max_delay_increase']
  pairs.append(dict(subject=subject,delta=d,accepted=bool(passed)))
 means={arm:{k:float(np.mean([v[arm][k] for v in people.values() if arm in v and v[arm][k] is not None])) for k in fields} for arm in ['pure','mixed']}
 h.write_json(out/'summary.json',dict(scope='exploratory development only',subjects=people,paired=pairs,means=means,complete=len(pairs)));print(json.dumps(means,indent=2))
if __name__=='__main__':main()
