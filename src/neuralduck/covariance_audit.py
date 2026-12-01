"""Read-only posthoc audits: no fitting, downloading or model updates."""
import json,hashlib
from pathlib import Path
import joblib,mne,numpy as np
from .covariance_experiment import ROOT
from .eeg_pipeline import recording

def main():
 out=ROOT/Path((ROOT/'artifacts/covariance-current.txt').read_text().strip());manifest=json.loads((out/'final-manifest.json').read_text())['manifest']['recordings'];rows=json.loads((out/'final-results.json').read_text());drift=[]
 for r in [r for r in rows if r['kind']=='mdm']:
  artifact=joblib.load(out/r['checkpoint']);decoder=artifact['decoder'];cfg=artifact['configuration'];covariances={}
  for run in [4,12]:
   entry=next(m for m in manifest if m['subject']==r['subject'] and m['run']==run);x,y,g,_,_=recording(entry['source'],r['subject'],run,'posthoc-audit',out/'verification-cache',entry['configuration']);covariances[run]=decoder.pipeline[0].transform(x.astype('float64')*1e6)
  means=decoder.pipeline[-1].covmeans_;distance_between_classes=np.linalg.norm(means[0]-means[1]);shift=np.linalg.norm(covariances[12].mean(0)-covariances[4].mean(0));counts=r['predicted_counts']
  drift.append(dict(subject=r['subject'],predicted_counts=counts,dominant_class_fraction=max(counts)/sum(counts),mean_covariance_run_shift_to_class_centroid_separation=float(shift/distance_between_classes),note='posthoc descriptive Frobenius ratio; no adaptation, causal explanation or predictive guarantee'))
 (out/'posthoc-audit.json').write_text(json.dumps(drift,indent=2))
 inventory=[]
 for path in sorted((ROOT/'data/physionet').rglob('*.edf')):
  stem=path.stem
  if not(stem.startswith('S') and 'R' in stem):continue
  subject=int(stem[1:4]);run=int(stem.split('R')[1])
  if run not in [4,8,12]:continue
  raw=mne.io.read_raw_edf(path,preload=False,verbose=False);ann=raw.annotations;counts={}
  for label in sorted(set(ann.description)):
   durations=ann.duration[ann.description==label];counts[label]=dict(intervals=int(len(durations)),seconds=float(durations.sum()),min_seconds=float(durations.min()),max_seconds=float(durations.max()))
  inventory.append(dict(subject=subject,run=run,source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),channels=len(raw.ch_names),sampling_hz=float(raw.info['sfreq']),recording_seconds=float(raw.n_times/raw.info['sfreq']),annotations=counts))
 audit=dict(scope='existing source headers/annotations only; no data downloads or fitting',records=inventory,subjects=sorted({r['subject'] for r in inventory}),current_decoder_labels=['T1','T2'],omitted_task_rest='T0',sources=['https://physionet.org/content/eegmmidb/1.0.0/','https://mne.tools/stable/generated/mne.datasets.eegbci.load_data.html'])
 (out/'signal-diversity-audit.json').write_text(json.dumps(audit,indent=2));print('Audited',len(inventory),'existing recordings; MDM drift',drift)
if __name__=='__main__':main()
