"""Independent process verification of bilateral saved artifacts."""
import json,joblib,numpy as np,torch
from .bilateral_experiment import ROOT,predict,score
from .bilateral_stream import read_bilateral_stream,continuous_windows
from .bilateral_eeg import EIGHT
from .human_rest_experiment import sha,write_json

def main():
 torch.set_num_threads(2)
 out=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());manifest=json.loads((out/'manifest.json').read_text());checks=[]
 for r in rows:
  a=joblib.load(out/r['checkpoint']);assert a['complete_manifest_sha256']==sha(out/'manifest.json');record=next(m for m in manifest if m['subject']==r['subject'] and m['run']==14 and m['montage']==r['montage']);assert sha(record['source'])==record['sha256'];assert a['protocol_hash']==sha(out/'protocol.json');assert a['recording_hashes']['14']==record['sha256'];assert all(b['run']==6 for b in a['training_boundaries'])
  s=read_bilateral_stream(record['source'],r['subject'],14,out/'verify-cache',EIGHT if r['montage']=='eight' else None);p=predict(a,continuous_windows(s)[0]);metrics,trace=score(p,s,r['threshold'])
  with np.load(out/r['trace']) as saved:
   for k,v in trace.items():np.testing.assert_allclose(v,saved[k],rtol=0,atol=1e-7 if k=='probabilities' else 0)
  assert metrics==r['metrics'];checks.append(dict(checkpoint=r['checkpoint'],probabilities_commands_metrics='reproduced'))
 write_json(out/'verification.json',checks);print('Verified',len(checks))
if __name__=='__main__':main()
