"""Actual EEG decisions through actual MuJoCo runtime; no label-to-command path."""
import json
from contextlib import nullcontext
import numpy as np,torch
from .eeg_workspace import WorkspaceReplay,BilateralWorkspaceReplay,ROOT
from .interactive_demo import DemoRuntime,SavedElectrodeDecoder
from .microduck import create_simulation,MicroduckPolicy
from .demo import RESEARCH
class Viewer:
 def lock(self):return nullcontext()
 def sync(self):pass
def main():
 torch.set_num_threads(1);out=ROOT/'artifacts/human-video';out.mkdir(exist_ok=True)
 a=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip();b=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip();summary=[]
 for replay in [WorkspaceReplay(a/'development-2-one_run-cnn-101.pt',next((ROOT/'data/physionet').rglob('S002R12.edf'))),BilateralWorkspaceReplay(b/'2-full-cnn-101.joblib',next((ROOT/'data/physionet').rglob('S002R14.edf')))]:
  m,d,bam=create_simulation(RESEARCH/'src/mjlab_microduck/robot/microduck/scene.xml');robot=MicroduckPolicy(m,d,bam,ROOT/'models/velstand.onnx');runtime=DemoRuntime(m,d,robot,SavedElectrodeDecoder());trace=[]
  for _ in replay.ends:
   row=replay.step();runtime.apply_eeg(row['command'],replay.task,row['probabilities'])
   for k in range(5):
    runtime.step(Viewer())
   trace.append(dict(**row,applied=list(runtime.applied),velocity=runtime.measured_velocity.tolist(),height=float(d.qpos[2])))
  (out/(replay.task+'-physics-trace.json')).write_text(json.dumps(trace))
  for label in [0,1,2]:
   rows=[r for r in trace if r['dataset_instruction']==label];summary.append(dict(task=replay.task,label=label,decisions=len(rows),correct_commands=sum(r['command']==label for r in rows),movement_commands=sum(r['command']!=0 for r in rows),max_abs_velocity=max(abs(r['velocity'][0 if replay.task=='forward_backward' else 2]) for r in rows)))
  print(replay.task,summary[-3:],flush=True)
 (out/'physics-summary.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':main()
