"""Separate transition, pure-window and quality-stratified development errors."""
import json
import numpy as np
from . import human_rest_experiment as h
from .rest_control import class_metrics

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());results=[]
 for row in rows:
  with np.load(out/(row['checkpoint'].rsplit('.',1)[0]+'-trace.npz')) as t:
   labels=t['labels'];pred=t['probabilities'].argmax(1);groups={}
   for name,mask in [('pure',t['stable']),('transition',~t['stable']),('quality_pass',t['quality']),('quality_flagged',~t['quality'])]:
    groups[name]=dict(n=int(mask.sum()),metrics=class_metrics(labels[mask],pred[mask]) if mask.any() else None)
   results.append(dict(subject=row['subject'],arm=row['arm'],seed=row['seed'],groups=groups))
 h.write_json(out/'error-strata.json',results);print('Stratified',len(results),'models; labels used only to score')
if __name__=='__main__':main()
