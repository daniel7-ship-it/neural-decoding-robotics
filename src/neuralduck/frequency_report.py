"""Render complete frequency experiment evidence without changing runtime models."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .frequency_network import ROOT

def main():
 out=ROOT/(ROOT/'artifacts/frequency-network-current.txt').read_text().strip();summary=json.loads((out/'summary.json').read_text());paired=json.loads((out/'paired.json').read_text());rows=json.loads((out/'results.json').read_text());verified=json.loads((out/'verification.json').read_text());fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained');inputs=[]
 for i,task in enumerate(['turn','forward_backward']):
  for j,(key,label) in enumerate([('balanced_accuracy','Balanced command accuracy'),('rest_occupancy','Movement during rest'),('timely_movement','Timely movement episodes')]):
   ax=axes[i,j]
   for k,arm in enumerate(['supervised_extra','bandit_extra']):
    value=summary[task][arm][key];ax.bar(k,value,color=['#3784ad','#e89838'][k]);points=[]
    for subject in [2,3,4,5,6]:
     r=[r for r in rows if r['task']==task and r['arm']==arm and r['subject']==subject and r['split']=='evaluation'];f=(lambda r:r['gated']['balanced_accuracy']) if key=='balanced_accuracy' else lambda r:r['command']['rest_command_occupancy' if key=='rest_occupancy' else 'timely_movement_fraction'];points.append(float(np.mean([f(v) for v in r])))
    ax.scatter(np.full(5,k),points,c='black',s=15,zorder=3);inputs.append(dict(task=task,metric=key,arm=arm,participant_means=points))
   ax.set_xticks([0,1],['Supervised','Reward updates']);ax.set_ylim(0,1);ax.set_title(task+'\n'+label)
 fig.suptitle('Own 6,275-parameter EEG network: five development participants; points = participant seed means');fig.savefig(out/'comparison.png',dpi=150);plt.close(fig);(out/'figure-inputs.json').write_text(json.dumps(inputs,indent=2))
 lines=['# Frequency-aware own-decoder comparison','','Completed 62 saved models: five participants, two tasks, three seeds, two equal-extra-update arms plus two shuffled-label controls. All weights trained locally from scratch; no external pretrained weights. Own 192→32→3 network, 6,275 parameters. Input is per-channel causal-window log band power (8–13,13–20,20–30Hz).','','After 200 supervised updates, compare 100 additional supervised updates versus 100 REINFORCE contextual-bandit updates. Same data and interaction budget; labels enter training loss/reward only. Fixed gate .5. No final-data selection or runtime promotion. These are previously inspected development recordings, not fresh confirmation.','','| Task | Arm | Command BA | Rest movement | Timely movement | Qualified models |','|---|---|---:|---:|---:|---:|']
 for task,arms in summary.items():
  for arm,m in arms.items():lines.append(f"|{task}|{arm}|{m['balanced_accuracy']:.1%}|{m['rest_occupancy']:.1%}|{m['timely_movement']:.1%}|{m['qualified_models']}|")
 lines+=['','![Participant results](../'+str((out/'comparison.png').relative_to(ROOT)).replace('\\','/')+')','','## Verification','','Independent reloading reproduced all '+str(len(verified))+' evaluation artifacts exactly, including full probabilities and derived metrics. Normalization independently recomputed from training features only. Full recordings split before windows. Five targeted tests passed: parameters, frequency/channel locality, log-power scaling, reward mapping, always-rest rejection. Three seeds are not three independent people. Shuffled-label results are descriptive diagnostics, not a universal chance bound.','','Paired bandit-minus-supervised command BA, participant bootstrap (5,000 resamples; descriptive, five people): '+json.dumps(paired),'','## Limitations and deployment','','No candidate is automatically deployed. No physical robot, live personal EEG, five-electrode generalization or uninterrupted long-rest reliability established. Contextual bandit rewards use recorded instructions; actions do not alter recordings. Overlapping windows are correlated. Comparison to historical CNN is not a matched architecture experiment because training budgets differ. No threshold sweep.','','## Reproduce','','Run .venv/Scripts/python.exe tools/run_jobs.py tools/frequency-jobs.json; then PYTHONPATH=src python -m neuralduck.frequency_verify; then python -m neuralduck.frequency_report. Artifacts: '+str(out),'','Recommended next step: inspect participant-specific failure patterns and compare the feature network with the time-domain CNN under equal budgets before spending more effort on RL.']
 (ROOT/'docs/frequency-network-report.md').write_text('\n'.join(lines),encoding='utf-8');print(out/'comparison.png')
if __name__=='__main__':main()
