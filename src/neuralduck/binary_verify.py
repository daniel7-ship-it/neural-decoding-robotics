"""Verify saved binary experiment commands and scoring independently of training."""
import json,numpy as np
from . import human_rest_experiment as h
from .probability_gate import replay
from .rest_scoring import summarize_commands
from .eeg_stream import read_stream

def main():
 out=h.ROOT/(h.ROOT/'artifacts/binary-movement-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());manifest=json.loads((out/'dataset-manifest.json').read_text());n=0
 for r in rows:
  run=8 if r['phase']=='validation' else 12;s=r['subject'];source=next(v for v in manifest['manifest']['recordings'] if v['subject']==s and v['run']==run);st=read_stream(source['source'],s,run,h.ROOT/'data/human-rest-stream-cache')
  with np.load(out/f"{s}-{r['seed']}-{r['phase']}-{r['method']}.npz") as d:
   np.testing.assert_array_equal(replay(d['probabilities'],d['ends'],None),d['commands']);assert summarize_commands(st['metadata']['annotations'],d['ends'],d['commands'],st['metadata']['evaluation_end_sample'])==r['score']['command'];n+=1
 h.write_json(out/'score-verification.json',dict(traces=n,status='exact command and scoring reproduction'));print('Verified',n)
if __name__=='__main__':main()
