"""Participant-weighted report for the locked bilateral experiment."""
import json,joblib
import numpy as np
from .bilateral_experiment import ROOT
from .human_rest_experiment import write_json,sha

def main():
 out=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());groups=[]
 for montage in ['eight','full']:
  for kind in ['cnn','lda']:
   persons=[]
   for subject in range(2,7):
    rs=[r for r in rows if r['montage']==montage and r['kind']==kind and r['subject']==subject];assert len(rs)==(3 if kind=='cnn' else 1)
    def avg(f):return float(np.mean([f(r['metrics']) for r in rs]))
    persons.append(dict(subject=subject,raw=avg(lambda m:m['raw']['balanced_accuracy']),gated=avg(lambda m:m['gated']['balanced_accuracy']),timely=avg(lambda m:m['command']['timely_movement_fraction']),rest=avg(lambda m:m['command']['rest_command_occupancy']),stop=avg(lambda m:m['command']['timely_sustained_stop_fraction'])))
   mean={k:float(np.mean([p[k] for p in persons])) for k in ['raw','gated','timely','rest','stop']};groups.append(dict(montage=montage,kind=kind,participants=persons,mean=mean))
 manifest_hash=sha(out/'manifest.json')
 write_json(out/'summary.json',groups)
 lines=['# Bilateral EEG development comparison','','Prerecorded imagined both hands maps to backward; both feet to forward. These assignments do not decode literal walking-direction thoughts.','','| Montage | Model | Raw BA | Gated BA | Timely movement | Rest movement occupancy | Sustained stop |','|---|---|---:|---:|---:|---:|---:|']
 for g in groups:
  m=g['mean'];lines.append('|'+g['montage']+'|'+g['kind']+'|'+'|'.join(f'{100*m[k]:.1f}%' for k in ['raw','gated','timely','rest','stop'])+'|')
 lines+=['','Seeds averaged within each participant, then five participants weighted equally. Individual results, confusion matrices, recalls, response delays, carryover, new rest events, occupancy and interruptions are retained in results.json. This is exploratory development evidence, not new-person confirmation. Short rest blocks do not establish idle reliability.','','Physics: positive 0.3 m/s commands produced approximately 0.08 m/s measured forward velocity across three orientations, without falls, followed by successful stopping. Negative commands at -0.15 and -0.3 m/s did not produce useful backward walking. No policy weights changed.','','Demonstration: predictions only; robot actuation is disabled because backward locomotion failed. Launch Open-Human-EEG-Predictions.cmd. It continuously shows the complete evaluation trace, recorded instruction, predictions, gated action and errors, with stop/reset.','','Eight-channel data select FC3/FCz/FC4/C3/Cz/C4/CP3/CP4 before average reference. Additional physical reference/ground contacts would still be needed. Laboratory electrodes do not establish dry-band performance.','','Reproduce: PYTHONPATH=src; .venv/Scripts/python.exe -m neuralduck.bilateral_experiment (new immutable experiment); verify saved current artifacts with -m neuralduck.bilateral_verify.','','Limitations: no real band, no live EEG, no decoded robot movement, no uncertainty intervals in this report, no validation-loss curves or GUI interaction verification yet.']
 text='\n'.join(lines);(out/'report.md').write_text(text);(ROOT/'docs/forward-backward-report.md').write_text(text)
 print(text)
if __name__=='__main__':main()
