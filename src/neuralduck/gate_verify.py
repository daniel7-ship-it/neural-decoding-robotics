"""Independent frozen EEG/probability/gate/scoring verification."""
import json,torch,numpy as np
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream,continuous_windows
from .probability_gate import replay,ProbabilityGate
from .rest_control import RestGate
from .rest_scoring import summarize_commands

def main():
 torch.set_num_threads(2);out=h.ROOT/(h.ROOT/'artifacts/probability-gate-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());protocol=json.loads((out/'protocol.json').read_text());models=json.loads((out/'model-manifest.json').read_text());verified=[]
 for r in manifest['manifest']['recordings']:
  if h.sha(r['source'])!=r['sha256']:raise ValueError('Recording provenance changed')
 with threadpool_limits(limits=2):
  for m in models:
   assert h.sha(m['path'])==m['sha256'];a=h.load_artifact(m['path']);assert a['training_runs']==[4]
   training_record=next(r for r in manifest['manifest']['recordings'] if r['subject']==m['subject'] and r['run']==4)
   training_stream=read_stream(training_record['source'],m['subject'],4,h.ROOT/'data/human-rest-stream-cache')
   training_X,_,_=h.assemble_training({4:training_stream},[4])
   np.testing.assert_array_equal(a['mean'].numpy(),training_X.mean((0,2),keepdims=True))
   np.testing.assert_array_equal(a['scale'].numpy(),training_X.std((0,2),keepdims=True).clip(1e-8))
   for phase,run in [('validation',8),('evaluation',12)]:
    record=next(r for r in manifest['manifest']['recordings'] if r['subject']==m['subject'] and r['run']==run);stream=read_stream(record['source'],m['subject'],run,h.ROOT/'data/human-rest-stream-cache');X,ends,labels,stable,q=continuous_windows(stream);p=h.predict(a,X,a['configuration']['channels'],160)
    for path in out.glob(f"{phase}-{m['subject']}-{m['seed']}-*.npz"):
     index=int(path.stem.rsplit('-',1)[1]);config=protocol['configs'][index]
     with np.load(path) as saved:
      np.testing.assert_array_equal(saved['probabilities'],p);np.testing.assert_array_equal(saved['ends'],ends);np.testing.assert_array_equal(saved['labels'],labels);np.testing.assert_array_equal(saved['commands'],replay(p,ends,config))
      gate=RestGate(.5) if config is None else ProbabilityGate(**config);streamed=np.array([gate.update(prob,int(t)) for prob,t in zip(p,ends)]);np.testing.assert_array_equal(saved['commands'],streamed)
      rows=json.loads((out/f'{phase}-results.json').read_text());row=next(r for r in rows if r['subject']==m['subject'] and r['seed']==m['seed'] and r['config_index']==index)
      assert row['score']['command']==summarize_commands(record['annotations'],ends,streamed,record['evaluation_end_sample'])
     verified.append(dict(trace=path.name,probabilities_commands_scoring='exact',run=run,training_runs=a['training_runs']))
 h.write_json(out/'independent-verification.json',verified);print('Verified traces',len(verified))
if __name__=='__main__':main()
