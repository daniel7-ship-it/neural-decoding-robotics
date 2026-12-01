"""Training-free prediction and preprocessing verification of explicit artifacts."""
import argparse,json,uuid
import numpy as np,torch,joblib
from . import human_rest_experiment as h
from .binary_movement import probability,compose
from .binary_metrics import binary_metrics,check_boundaries
from .eeg_stream import read_stream,training_windows,continuous_windows
from .feature_benchmark import bandpower
from .gate_development import score

def main():
 p=argparse.ArgumentParser();p.add_argument('experiment');p.add_argument('--destination');p.add_argument('--direction-directory');args=p.parse_args();out=h.ROOT/args.experiment;dest=h.ROOT/args.destination if args.destination else out/'verification'/uuid.uuid4().hex;dest.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
 rows=json.loads((out/'results.json').read_text());manifest=json.loads((out/'dataset-manifest.json').read_text());old=h.ROOT/args.direction_directory if args.direction_directory else h.ROOT/(h.ROOT/'artifacts/human-rest-current.txt').read_text().strip();verified=[];corrected=[];identities={}
 def stream(s,run):
  src=next(r for r in manifest['manifest']['recordings'] if r['subject']==s and r['run']==run);assert h.sha(src['source'])==src['sha256'];return read_stream(src['source'],s,run,h.ROOT/'data/human-rest-stream-cache')
 for subject in range(2,7):
  train=stream(subject,4);X,y,bounds=training_windows(train);stat=joblib.load(out/f'{subject}-lda.joblib');assert stat['training_windows']==bounds;assert list(stat['classifier'].classes_)==[False,True];features=bandpower(X);np.testing.assert_allclose(stat['scaler'].mean_,features.astype(float).mean(0));np.testing.assert_allclose(stat['scaler'].var_,features.astype(float).var(0),atol=1e-12)
  for seed in [101,202]:
   path=out/f'{subject}-{seed}.pt';a=torch.load(path,weights_only=True);dpath=old/f'development-{subject}-one_run-cnn-{seed}.pt';d=h.load_artifact(dpath);assert h.sha(dpath)==a['direction_sha256']
   for model in [a,d]:
    check_boundaries(model['training_windows'],bounds,model['configuration'],train['metadata']['configuration']);np.testing.assert_array_equal(model['mean'].numpy(),X.mean((0,2),keepdims=True));np.testing.assert_array_equal(model['scale'].numpy(),X.std((0,2),keepdims=True).clip(1e-8))
   identities[str(path)]=h.sha(path);identities[str(dpath)]=h.sha(dpath)
   for phase,run in [('validation',8),('evaluation',12)]:
    st=stream(subject,run);xx,ends,labels,*_=continuous_windows(st);direction=h.predict(d,xx,d['configuration']['channels'],160);q=probability(a,xx);z=stat['classifier'].predict_proba(stat['scaler'].transform(bandpower(xx)))[:,1]
    for method,pp in [('reference',direction),('binary_cnn',compose(direction,q)),('binary_lda',compose(direction,z))]:
     with np.load(out/f'{subject}-{seed}-{phase}-{method}.npz') as saved:
      error=float(np.abs(pp-saved['probabilities']).max());np.testing.assert_allclose(pp,saved['probabilities'],atol=1e-6,rtol=0);np.testing.assert_array_equal(pp.argmax(1),saved['probabilities'].argmax(1));scored,cmd=score(st,ends,labels,pp,None);np.testing.assert_array_equal(cmd,saved['commands'])
     original=next(r for r in rows if r['subject']==subject and r['seed']==seed and r['phase']==phase and r['method']==method);assert scored==original['score'];corrected.append(dict(**original,binary_corrected=binary_metrics((labels!=0).astype(int),(1-pp[:,0]>=.5).astype(int))));verified.append(dict(subject=subject,seed=seed,phase=phase,method=method,maximum_probability_difference=error))
   print('Verified',subject,seed,flush=True)
 h.write_json(dest/'predictions.json',verified);h.write_json(dest/'corrected-results.json',corrected);h.write_json(dest/'identities.json',dict(current_hashes=identities,limitation='Binary and LDA hashes recorded now; historical training-time hashes absent'));(out/'verification-current.txt').write_text(str(dest.relative_to(h.ROOT)));print(dest)
if __name__=='__main__':main()

