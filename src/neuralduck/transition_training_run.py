"""Execute the prelocked transition training protocol once."""
import json,time,datetime,argparse
import numpy as np,torch
from threadpoolctl import threadpool_limits
from . import human_rest_experiment as h
from .rest_weight_development import train
from .eeg_stream import read_stream,continuous_windows
from .transition_training import matched,initialize
def validate_protocol(protocol):
 expected={'subjects':[2,3,4,5,6],'seeds':[101,202],'training_runs':[4,8],'evaluation_run':12,'updates':40,'architecture':27987,'gate':.5}
 if any(protocol.get(k)!=v for k,v in expected.items()):raise ValueError('Unsupported experiment configuration; do not silently use fixed defaults')

def main():
 started=time.perf_counter();torch.set_num_threads(2)
 parser=argparse.ArgumentParser();parser.add_argument('--experiment');args=parser.parse_args()
 out=h.ROOT/args.experiment if args.experiment else initialize()
 if (out/'execution-started.json').exists():raise ValueError('Experiment already started; all existing files preserved')
 protocol=json.loads((out/'protocol.json').read_text());validate_protocol(protocol);old=h.ROOT/(h.ROOT/'artifacts/human-rest-current.txt').read_text().strip()

 manifest=json.loads((old/'development-manifest.json').read_text());records=manifest['manifest']['recordings'];selected=[r for r in records if r['subject'] in protocol['subjects']]
 with (out/'execution-started.json').open('x') as marker:
  json.dump(dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat()),marker)
 h.write_json(out/'dataset-manifest.json',dict(recordings=selected,hash=h.digest(selected),historical='all evaluation recordings previously inspected; development only'))
 rows=[]
 with threadpool_limits(limits=2):
  for subject in protocol['subjects']:
   streams={}
   for run in [4,8,12]:
    record=next(r for r in selected if r['subject']==subject and r['run']==run)
    if h.sha(record['source'])!=record['sha256']:raise ValueError('Source changed')
    streams[run]=read_stream(record['source'],subject,run,h.ROOT/'data/human-rest-stream-cache')
   datasets=matched(streams);test=continuous_windows(streams[12])[0]
   assert np.array_equal(datasets["pure"][1],datasets["mixed"][1])
   for arm in ['pure','mixed']:
    X,y,boundaries=datasets[arm]
    for seed in protocol['seeds']:
     a=train(X,y,seed,1.)
     a.update(configuration=streams[4]['metadata']['configuration'],classes=h.CLASS_NAMES,training_windows=boundaries,manifest_hash=h.digest(selected),protocol_hash=h.sha(out/'protocol.json'),seed=seed,subject=subject,arm=arm)
     name=f'{subject}-{arm}-{seed}';path=out/(name+'.pt')
     torch.save(a,path)
     before=h.predict(a,test,a['configuration']['channels'],160);restored=h.load_artifact(path);after=h.predict(restored,test,a['configuration']['channels'],160);np.testing.assert_array_equal(before,after)
     result,trace=h.evaluate(restored,streams[12],[.5]);np.savez_compressed(out/(name+'-trace.npz'),**trace)
     rows.append(dict(subject=subject,arm=arm,seed=seed,checkpoint=path.name,checkpoint_hash=h.sha(path),reload_max_error=float(np.max(abs(before-after))),training_loss=a.get('training_loss'),parameters=a.get('parameters'),**result));h.write_json(out/'results.json',rows)
     print(subject,arm,seed,result['raw']['balanced_accuracy'],flush=True)
 h.write_json(out/'execution.json',dict(finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.perf_counter()-started,source_hash=h.sha(__file__)))
if __name__=='__main__':main()
