"""Participant-level paired tables generated only from saved gate scores."""
import json,csv,numpy as np
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/probability-gate-current.txt').read_text().strip();rows=json.loads((out/'evaluation-results.json').read_text());chosen=json.loads((out/'gate-lock.json').read_text())['selected_index'];pairs=[]
 for subject in [2,3,4,5,6]:
  arms={}
  for name,index in [('original',0),('selected',chosen)]:
   selected=[r for r in rows if r['subject']==subject and r['config_index']==index];cmds=[r['score']['command'] for r in selected];arm=dict(ba=float(np.mean([r['score']['classification']['balanced_accuracy'] for r in selected])),recall=np.mean([r['score']['classification']['recall'] for r in selected],axis=0).tolist())
   for key in ['timely_movement_fraction','missed_movement_episodes','wrong_direction_episodes','correct_command_occupancy','interruptions','timely_sustained_stop_fraction','rest_command_occupancy','established_new_rest_events_per_minute','carryover_rest_events','early_new_rest_events','delay_median_seconds','delay_p95_seconds']:
    values=[r[key] for r in cmds if r[key] is not None];arm[key]=float(np.mean(values)) if values else None
   arm['no_responder_models']=sum(r['delay_median_seconds'] is None for r in cmds);arms[name]=arm
  pairs.append(dict(subject=subject,**arms))
 h.write_json(out/'paired-participant-table.json',pairs)
 with (out/'paired-participant-table.csv').open('w',newline='') as f:
  writer=csv.writer(f);keys=[k for k in pairs[0]['original'] if k!='recall'];writer.writerow(['subject','arm']+keys)
  for p in pairs:
   for arm in ['original','selected']:writer.writerow([p['subject'],arm]+[p[arm][k] for k in keys])
 print('Paired table participants',len(pairs))
if __name__=='__main__':main()
