"""Matched statistical references and independent normalization audit."""
import json,numpy as np,joblib
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream
from .transition_training import matched

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());results=[]
 with threadpool_limits(limits=2):
  for subject in [2,3,4,5,6]:
   streams={r['run']:read_stream(r['source'],subject,r['run'],h.ROOT/'data/human-rest-stream-cache') for r in manifest['recordings'] if r['subject']==subject};datasets=matched(streams)
   for arm,(X,y,bounds) in datasets.items():
    artifact=h.fit_lda(X,y);artifact.update(configuration=streams[4]['metadata']['configuration'],classes=h.CLASS_NAMES,training_windows=bounds,manifest_hash=manifest['hash'],protocol_hash=h.sha(out/'protocol.json'))
    path=out/f'{subject}-{arm}-lda.joblib'
    if path.exists():raise ValueError('Preserve existing baseline')
    joblib.dump(artifact,path);scored,trace=h.evaluate(h.load_artifact(path),streams[12],[.5]);np.savez_compressed(out/f'{subject}-{arm}-lda-trace.npz',**trace);results.append(dict(subject=subject,arm=arm,checkpoint=path.name,**scored));h.write_json(out/'statistical-results.json',results)
    for seed in [101,202]:
     p=out/f'{subject}-{arm}-{seed}.pt'
     if p.exists():
      a=h.load_artifact(p);np.testing.assert_array_equal(a['mean'].numpy(),X.mean((0,2),keepdims=True));np.testing.assert_array_equal(a['scale'].numpy(),X.std((0,2),keepdims=True).clip(1e-8))
 print('Statistical models',len(results),'training-only normalization checked for available CNNs')
if __name__=='__main__':main()
