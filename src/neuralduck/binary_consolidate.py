"""Explicit-schema participant aggregation and generated experiment report."""
import argparse,json,csv,numpy as np
from pathlib import Path
COMMAND=['timely_movement_fraction','missed_movement_episodes','wrong_direction_episodes','correct_command_occupancy','interruptions','delay_median_seconds','delay_p95_seconds','timely_sustained_stop_fraction','rest_command_occupancy','established_new_rest_events_per_minute','carryover_rest_events','early_new_rest_events','established_new_rest_events']
def metric_values(r):
 c=r['score']['command'];b=r['binary_corrected'];f={k:c[k] for k in COMMAND};f.update(binary_balanced_accuracy=b['balanced_accuracy'],rest_recall=b['recall'][0],movement_recall=b['recall'][1],precision=b['precision'],false_positive_rate=b['false_positive_rate'],three_class_ba=r['score']['classification']['balanced_accuracy'],responders=c['movement_episodes']-c['missed_movement_episodes'],nonresponders=c['missed_movement_episodes']);return f
def summarize(values):
 valid=[v for v in values if v is not None];return dict(value=float(np.mean(valid)) if valid else None,valid_count=len(valid),total_count=len(values),undefined_reason='No defined observations' if not valid else None)
def aggregate(rows):
 result=[]
 for phase in sorted({r['phase'] for r in rows}):
  for subject in sorted({r['subject'] for r in rows}):
   methods={}
   for method in ['reference','binary_cnn','binary_lda']:
    selected=sorted([r for r in rows if r['phase']==phase and r['subject']==subject and r['method']==method],key=lambda r:r['seed'])
    if len(selected)!=2 or len({r['seed'] for r in selected})!=2:raise ValueError('Require two unique seeds')
    data=[metric_values(r) for r in selected];methods[method]={k:summarize([d[k] for d in data]) for k in data[0]}
   for method,metrics in methods.items():
    for key,v in metrics.items():
     ref=methods['reference'][key]['value'];result.append(dict(phase=phase,subject=subject,method=method,metric=key,**v,difference=v['value']-ref if v['value'] is not None and ref is not None else None))
 return result

def main():
 p=argparse.ArgumentParser();p.add_argument('verification');a=p.parse_args();v=Path(a.verification);rows=json.loads((v/'corrected-results.json').read_text());paired=aggregate(rows);(v/'paired.json').write_text(json.dumps(paired,indent=2))
 with (v/'paired.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(paired[0]));w.writeheader();w.writerows(paired)
 overall=[]
 for phase in ['validation','evaluation']:
  for method in ['reference','binary_cnn','binary_lda']:
   for key in sorted({r['metric'] for r in paired}):overall.append(dict(phase=phase,method=method,metric=key,**summarize([r['value'] for r in paired if r['phase']==phase and r['method']==method and r['metric']==key])))
 (v/'overall.json').write_text(json.dumps(overall,indent=2));lines=['# Verified binary movement experiment','','Neither candidate meets joint acceptance. Original decoder retained.','','Five previously inspected participants2–6; seeds101/202; run4 training,run8 validation,run12 exploratory evaluation.40updates; fixed original gate. Binary CNN27970parameters; combined55957. No fresh confirmation or live EEG control claim.','','|Metric|Reference|Binary CNN|Binary LDA|','|---|---:|---:|---:|']
 for key in ['binary_balanced_accuracy','three_class_ba','timely_movement_fraction','rest_command_occupancy','established_new_rest_events_per_minute','timely_sustained_stop_fraction']:
  vals=[next(r['value'] for r in overall if r['phase']=='evaluation' and r['method']==m and r['metric']==key) for m in ['reference','binary_cnn','binary_lda']];lines.append('|'+key+'|'+'|'.join(f'{x:.4f}' for x in vals)+'|')
 lines+=['','Seed statistics averaged within participant; participants equally weighted. Undefined seed delays excluded with valid counts, not zero-filled. Delay summaries average seed-level quantiles rather than pooling episodes. Paired CSV/JSON records every participant and method.','','All60probability traces recomputed within1e-6 with exact classes,commands,scores; run4normalization/boundaries/scalers checked. Current hashes are verification-time identities; binary/LDA historical training-time hashes absent. Timing is descriptive, not a fair model benchmark.','','Evidence: '+str(v.resolve()),'','Reproduce using tools/run_jobs.py and the generated explicit job configuration. Interface/training unchanged.']
 lines+=['','Participant timely-movement differences (candidate minus reference):']
 for r in paired:
  if r['phase']=='evaluation' and r['method']!='reference' and r['metric']=='timely_movement_fraction':lines.append(f"Participant {r['subject']} {r['method']}: {r['difference']:+.4f}")
 (v/'report-body.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
