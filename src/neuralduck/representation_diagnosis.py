"""Read-only development representation diagnosis; never fits a decoder."""
import json,uuid
import numpy as np,torch
from sklearn.metrics import balanced_accuracy_score
from .human_eeg_benchmark import ROOT
from .human_rest_experiment import load_artifact,predict,architecture
from .eeg_stream import read_stream,training_windows,continuous_windows

def main():
 torch.set_num_threads(2);base=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip();rows=json.loads((base/'development-results.json').read_text());out=ROOT/'artifacts/representation-diagnosis'/uuid.uuid4().hex;out.mkdir(parents=True);result=[]
 manifest=json.loads((base/'development-manifest.json').read_text())['manifest']['recordings']
 for row in rows:
  if row['kind']!='cnn' or row['arm']!='two_runs':continue
  a=load_artifact(base/row['checkpoint']);net=architecture();net.load_state_dict(a['weights']);net.eval();subject=row['subject']
  for run in (4,8,12):
   m=next(m for m in manifest if m['subject']==subject and m['run']==run);s=read_stream(m['source'],subject,run,ROOT/'data/human-rest-stream-cache');x,ends,y,stable,good=continuous_windows(s);p=predict(a,x,a['configuration']['channels'],160);pred=p.argmax(1)
   overlap=np.zeros(len(ends))
   for annotation in s['metadata']['annotations']:
    mask=(ends>=annotation['start_sample'])&(ends<annotation['end_sample']);overlap[mask]=np.minimum(320,ends[mask]-annotation['start_sample'])/320
   features=[]
   with torch.inference_mode():
    for batch in np.array_split(x,max(1,len(x)//64)):
     features.append(net[:-1](torch.tensor((batch-a['mean'].numpy())/a['scale'].numpy())).numpy())
   z=np.concatenate(features);centers=np.array([z[y==c].mean(0) for c in range(3)]);within=np.mean(np.sum((z-centers[y])**2,axis=1));between=np.mean(np.sum((centers-centers.mean(0))**2,axis=1))
   r=dict(subject=subject,seed=row['seed'],run=run,all_accuracy=float(balanced_accuracy_score(y,pred)),stable_accuracy=float(balanced_accuracy_score(y[stable],pred[stable])),transition_accuracy=float(balanced_accuracy_score(y[~stable],pred[~stable])),transition_current_instruction_fraction=float(overlap[~stable].mean()),feature_between_within=float(between/max(within,1e-12)),feature_mean=z.mean(0).tolist(),quality_pass=float(good.mean()),peak_microvolts=float(np.max(np.abs(s['referenced']))*1e6),flat_channels=int(np.sum(np.ptp(s['referenced'],axis=1)<1e-7)))
   result.append(r);(out/'results.json').write_text(json.dumps(result,indent=2));print(subject,row['seed'],run,flush=True)
 summary={str(run):{key:float(np.mean([r[key] for r in result if r['run']==run])) for key in ['all_accuracy','stable_accuracy','transition_accuracy','transition_current_instruction_fraction','feature_between_within','quality_pass']} for run in (4,8,12)}
 (out/'summary.json').write_text(json.dumps(summary,indent=2));(ROOT/'artifacts/representation-diagnosis-current.txt').write_text(str(out.relative_to(ROOT)));print(json.dumps(summary))
if __name__=='__main__':main()
