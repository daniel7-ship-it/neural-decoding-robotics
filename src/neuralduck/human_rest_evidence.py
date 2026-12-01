"""Supplement saved experiment metadata without training or changing model files."""
import json,platform
from pathlib import Path
import numpy as np,torch
from .human_rest_experiment import ROOT,load_artifact,sha,write_json

def main():
 out=ROOT/Path((ROOT/'artifacts/human-rest-current.txt').read_text().strip());records=[]
 for phase in ['development','final']:
  for r in json.loads((out/f'{phase}-results.json').read_text()):
   p=out/r['checkpoint']
   if sha(p)!=r['checkpoint_hash']:raise ValueError('Model integrity mismatch')
   a=load_artifact(p);intervals={(w['run'],w['trial_id']) for w in a['training_windows']};records.append(dict(phase=phase,checkpoint=p.name,kind=r['kind'],arm=r['arm'],subject=r['subject'],seed=r['seed'],training_seconds=a.get('training_seconds'),parameters=a.get('parameters',int(a['classifier'].coef_.size+a['classifier'].intercept_.size) if r['kind']=='lda' else None),training_runs=a['training_runs'],correlated_training_windows=len(a['training_windows']),independent_annotated_intervals=len(intervals),protocol_hash=a['protocol_hash'],dataset_manifest_hash=a['manifest_hash']))
 manifest=json.loads((out/'final-manifest.json').read_text())['manifest']['recordings'];rests=[(a['end_sample']-a['start_sample'])/160 for m in manifest if m['run']==12 for a in m['annotations'] if a['label']==0];details=dict(models=records,final_source_bytes=sum(Path(m['source']).stat().st_size for m in manifest),final_task_rest_blocks=len(rests),rest_block_min_seconds=min(rests),rest_block_max_seconds=max(rests),administrative_unlabeled_padding_seconds=sum(m['unlabeled_tail_samples'] for m in manifest)/160,hardware=dict(platform=platform.platform(),processor=platform.processor(),torch=str(torch.__version__),device='CPU',configured_training_threads=2),timing_note='Both arms use40full-batch optimizer updates, not matched total sample presentations or computation. Two-run full batches are twice as large; no pure data-vs-compute causal attribution.',control_note='Development shuffled control saves predictions/losses;104mainmodel checkpoints are independently reload verified.')
 write_json(out/'artifact-details.json',details);print('Audited',len(records),'main artifacts')
if __name__=='__main__':main()
