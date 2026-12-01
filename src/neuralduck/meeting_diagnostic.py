"""Saved-prediction diagnostics and explicitly nondeployable oracle references."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .human_eeg_benchmark import ROOT
from .binary_metrics import binary_metrics

def decomposition(truth,command):
 rest=truth==0;move=~rest
 return dict(rest_unwanted=float(np.mean(command[rest]!=0)),movement_missed=float(np.mean(command[move]==0)),movement_wrong=float(np.mean((command[move]!=0)&(command[move]!=truth[move]))),movement_correct=float(np.mean(command[move]==truth[move])))
def oracles(truth,command,direction):
 return np.where(truth==0,0,direction),np.where((truth!=0)&(command!=0),truth,command)
def main():
 base=ROOT/'artifacts/binary-movement/c3ac6ddecc6f40fca6234e83133eb0f1';out=ROOT/'artifacts/meeting-diagnostic';out.mkdir(exist_ok=True);manifest=json.loads((base/'dataset-manifest.json').read_text());rows=[]
 for s in range(2,7):
  meta=next(r for r in manifest['manifest']['recordings'] if r['subject']==s and r['run']==12);n=meta['evaluation_end_sample'];truth=np.full(n,-1,dtype=int)
  for a in meta['annotations']:truth[a['start_sample']:a['end_sample']]=a['label']
  for seed in [101,202]:
   with np.load(base/f'{s}-{seed}-evaluation-reference.npz') as d:
    ends=d['ends'];commands=d['commands'];p=d['probabilities'];labels=d['labels'];direction=1+p[:,1:].argmax(1);move=labels!=0;accepted=move&(commands!=0)
    def ba(y,pred):return binary_metrics(y-1,pred-1)['balanced_accuracy'] if len(y) else None
    expanded=np.repeat(commands,np.diff(np.r_[ends,n]));direxp=np.repeat(direction,np.diff(np.r_[ends,n]));t=truth[ends[0]:];assert len(expanded)==len(t) and np.all(t>=0)
    oracle_m,oracle_d=oracles(t,expanded,direxp)
    rows.append(dict(subject=s,seed=seed,binary=binary_metrics((labels!=0).astype(int),(p[:,0]<.5).astype(int)),direction_all_ba=ba(labels[move],direction[move]),accepted_direction_ba=ba(labels[accepted],commands[accepted]),accepted_coverage=float(np.mean(commands[move]!=0)),actual=decomposition(t,expanded),perfect_movement_ORACLE=decomposition(t,oracle_m),perfect_direction_ORACLE=decomposition(t,oracle_d)))
 people=[]
 for s in range(2,7):
  r=[r for r in rows if r['subject']==s];people.append(dict(subject=s,**{mode:{k:float(np.mean([x[mode][k] for x in r])) for k in r[0][mode]} for mode in ['actual','perfect_movement_ORACLE','perfect_direction_ORACLE']}))
 means={mode:{k:float(np.mean([r[mode][k] for r in people])) for k in people[0][mode]} for mode in ['actual','perfect_movement_ORACLE','perfect_direction_ORACLE']};(out/'analysis.json').write_text(json.dumps(dict(per_seed=rows,participants=people,means=means,scope='Offline oracle diagnostics use labels; not deployable control'),indent=2))
 fig,axes=plt.subplots(1,2,figsize=(10,4));modes=list(means)
 for ax,keys,title in [(axes[0],['movement_correct','movement_missed','movement_wrong'],'During instructed movement'),(axes[1],['rest_unwanted'],'During instructed rest')]:
  bottom=np.zeros(3)
  for key in keys:
   val=np.array([means[m][key] for m in modes])*100;ax.bar(range(3),val,bottom=bottom,label=key.replace('movement_','').replace('_',' '));bottom+=val
  ax.set(xticks=range(3),xticklabels=['Actual','Perfect movement\nORACLE','Perfect direction\nORACLE'],ylabel='Time (%)',title=title,ylim=(0,100));ax.legend(fontsize=8)
  if len(keys)==1:
   for i,m in enumerate(modes):ax.scatter(np.full(5,i),[r[m][keys[0]]*100 for r in people],color='black',s=15,zorder=3)
 fig.suptitle('Offline diagnostic references — oracles use answers, not deployable models');fig.tight_layout();fig.savefig(out/'diagnostic.png',dpi=160)
 print(json.dumps(means,indent=2))
if __name__=='__main__':main()
