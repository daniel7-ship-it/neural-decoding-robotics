"""Post-hoc command-gate comparison on the saved synthetic evaluation session."""
import json,torch,numpy as np
from pathlib import Path
from .synthetic_bandit import recording
from .interactive_demo import SavedElectrodeDecoder
from .closed_loop import CommandGate
from .demo import ROOT

def command_trace(path,x):
 decoder=SavedElectrodeDecoder(path);gate=CommandGate(threshold=.18);commands=[]
 for i,row in enumerate(x):
  p=decoder.predict_proba(row);label=int(p.argmax());g=gate.update(1. if label==1 else -1. if label==2 else 0.,(i+1)*.1);commands.append(1 if g.yaw_rate>0 else 2 if g.yaw_rate<0 else 0)
 return np.asarray(commands)
def metrics(y,c):
 rest=y==0;motion=y!=0;events=int(np.sum((c[1:]!=0)&(c[:-1]==0)&rest[1:]));return dict(rest_command_fraction=float(np.mean(c[rest]!=0)),correct_movement_fraction=float(np.mean(c[motion]==y[motion])),missed_movement_fraction=float(np.mean(c[motion]==0)),wrong_direction_fraction=float(np.mean((c[motion]!=0)&(c[motion]!=y[motion]))),new_rest_events=events)
def main():
 out=ROOT/(ROOT/'artifacts/synthetic-bandit-current.txt').read_text().strip();x,y=recording(203);rows=[]
 for seed in [101,202,303]:
  for kind in ['supervised','bandit']:
   c=command_trace(out/f'{kind}-{seed}.pt',x);np.save(out/f'{kind}-{seed}-gated-trace.npy',c);rows.append(dict(seed=seed,kind=kind,**metrics(y,c)))
 (out/'gated-followup.json').write_text(json.dumps(rows,indent=2));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
