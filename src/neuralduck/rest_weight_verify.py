"""Independent artifact verification for the rest-weight development experiment."""
import json
import numpy as np,torch
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .eeg_stream import read_stream

def main():
 torch.set_num_threads(2);out=h.ROOT/(h.ROOT/'artifacts/rest-weight-development-current.txt').read_text().strip();manifest=json.loads((out/'dataset-manifest.json').read_text());rows=json.loads((out/'results.json').read_text());verified=[]
 with threadpool_limits(limits=2):
  for r in rows:
   a=h.load_artifact(out/r['checkpoint']);assert h.sha(out/r['checkpoint'])==r['checkpoint_hash'];assert a['manifest_hash']==manifest['hash'];assert a['protocol_hash']==h.sha(out/'protocol.json')
   source=next(x for x in manifest['recordings'] if x['subject']==r['subject'] and x['run']==12);assert h.sha(source['source'])==source['sha256']
   stream=read_stream(source['source'],r['subject'],12,h.ROOT/'data/human-rest-stream-cache');result,trace=h.evaluate(a,stream,[.5])
   with np.load(out/(PathStem(r['checkpoint'])+'-trace.npz')) as saved:
    for k in trace:np.testing.assert_array_equal(saved[k],trace[k])
   for k in ['raw','raw_pure_windows','raw_command','gates','quality_pass']:assert result[k]==r[k],k
   verified.append(dict(checkpoint=r['checkpoint'],predictions_commands_scoring='exact'))
 h.write_json(out/'independent-verification.json',verified);print('Verified',len(verified))
def PathStem(name):return name.rsplit('.',1)[0]
if __name__=='__main__':main()
