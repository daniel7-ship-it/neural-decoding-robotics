"""Rescore saved transition experiments using version2, preserving originals."""
import json
import numpy as np
from . import human_rest_experiment as h
from .rest_scoring import summarize_commands

def main():
 source=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();out=h.ROOT/(h.ROOT/'artifacts/probability-gate-current.txt').read_text().strip()/'corrected-transition';out.mkdir(exist_ok=False);manifest=json.loads((source/'dataset-manifest.json').read_text());rows=json.loads((source/'results.json').read_text());results=[]
 for row in rows:
  meta=next(m for m in manifest['recordings'] if m['subject']==row['subject'] and m['run']==12)
  trace=source/(row['checkpoint'].rsplit('.',1)[0]+'-trace.npz')
  with np.load(trace) as t:
   legacy=summarize_commands(meta['annotations'],t['ends'],t['commands_0.5'],meta['evaluation_end_sample'],version='v1');corrected=summarize_commands(meta['annotations'],t['ends'],t['commands_0.5'],meta['evaluation_end_sample'])
  assert legacy==row['gates']['0.5']['command']
  results.append(dict(subject=row['subject'],seed=row['seed'],arm=row['arm'],trace=str(trace),source_hash=h.sha(trace),legacy=legacy,corrected=corrected))
 h.write_json(out/'results.json',results)
 comparison={arm:dict(legacy_stop=float(np.mean([r['legacy']['timely_sustained_stop_fraction'] for r in results if r['arm']==arm])),corrected_stop=float(np.mean([r['corrected']['timely_sustained_stop_fraction'] for r in results if r['arm']==arm]))) for arm in ['pure','mixed']}
 h.write_json(out/'comparison.json',comparison);print(comparison)
if __name__=='__main__':main()
