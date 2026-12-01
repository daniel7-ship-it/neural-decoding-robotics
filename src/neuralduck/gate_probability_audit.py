"""Descriptive probability diagnostics; no calibration fitting or gate tuning."""
import json,numpy as np
from sklearn.metrics import roc_auc_score
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/probability-gate-current.txt').read_text().strip();rows=[]
 for path in sorted(out.glob('*.npz')):
  phase,subject,seed,index=path.stem.split('-')
  if index!='0':continue
  with np.load(path) as t:
   p=t['probabilities'];labels=t['labels'];correct=p.argmax(1)==labels;peak=p.max(1);stable=t['stable'];bins=[]
   for left,right in zip([0,.2,.4,.6,.8],[.2,.4,.6,.8,1.000001]):
    mask=(peak>=left)&(peak<right);bins.append(dict(left=left,right=min(1.,right),n=int(mask.sum()),mean_probability=float(peak[mask].mean()) if mask.any() else None,accuracy=float(correct[mask].mean()) if mask.any() else None))
   rows.append(dict(correctness_auroc=float(roc_auc_score(correct,peak)) if len(np.unique(correct))==2 else None,movement_rest_auroc=float(roc_auc_score(labels!=0,p[:,1:].max(1))),phase=phase,subject=int(subject),seed=int(seed),brier=float(np.mean(np.sum((p-np.eye(3)[labels])**2,axis=1))),ece=float(sum(b['n']/len(p)*abs(b['mean_probability']-b['accuracy']) for b in bins if b['n'])),bins=bins,incorrect_above_point8_fraction=float(np.mean(peak[~correct]>=.8)) if (~correct).any() else None,pure_accuracy=float(correct[stable].mean()),transition_accuracy=float(correct[~stable].mean()),movement_probability_quantiles={str(label):np.quantile(p[labels==label,1:].max(1),[.1,.5,.9]).tolist() for label in (0,1,2)}))
 h.write_json(out/'calibration-descriptive.json',rows)
 h.write_json(out/'probability-separation.json',[{k:r[k] for k in ['phase','subject','seed','correctness_auroc','movement_rest_auroc']} for r in rows])
 for phase in ['validation','evaluation']:
  group=[r for r in rows if r['phase']==phase];print(phase,'Brier',np.mean([r['brier'] for r in group]),'ECE',np.mean([r['ece'] for r in group]),'incorrect>=.8',np.mean([r['incorrect_above_point8_fraction'] for r in group]))
if __name__=='__main__':main()
