"""Single locked dropout intervention using existing development recordings."""
import json,uuid,copy,argparse,hashlib
import numpy as np,torch
from torch import nn
from .human_rest_experiment import ROOT,architecture,assemble_training,load_artifact,predict,evaluate,sha,write_json
from .eeg_stream import read_stream,CLASS_NAMES

def network():
 old=architecture();return nn.Sequential(*list(old.children())[:-1],nn.Dropout(.5),list(old.children())[-1])
def inference(a,x):
 n=network();n.load_state_dict(a['weights']);n.eval();out=[]
 with torch.inference_mode():
  for b in np.array_split(x,max(1,int(np.ceil(len(x)/64)))):out.append(n(torch.tensor((b-a['mean'].numpy())/a['scale'].numpy())).softmax(1).numpy())
 return np.concatenate(out)
def main():
 import neuralduck.human_rest_experiment as h
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['run','verify']);args=parser.parse_args();torch.set_num_threads(2)
 base=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip();records=json.loads((base/'development-manifest.json').read_text())['manifest']['recordings'];historical=json.loads((base/'development-results.json').read_text())
 if args.mode=='run':
  out=ROOT/'artifacts/dropout-development'/uuid.uuid4().hex;out.mkdir(parents=True);(ROOT/'artifacts/dropout-current.txt').write_text(str(out.relative_to(ROOT)))
  write_json(out/'protocol.json',dict(subjects=[2,3,4,5,6],training_runs=[4,8],evaluation_run=12,seeds=[101,202,303],updates=40,lr=.001,intervention='Dropout0.5 before classifier, all layers trained; otherwise same architecture/training/preprocessing',rationale='stable training89% vs development53%; fixed regularization test',gate=.5,primary='participant paired gated balanced accuracy gain',go='gain>=.05 and each movement recall>=.7 timely>=.7 rest occupancy<=.05 established events<=1/min stops>=.8',configurations=1,source_sha256=sha(__file__)))
  rows=[]
  for subject in [2,3,4,5,6]:
   streams={r:read_stream(next(m['source'] for m in records if m['subject']==subject and m['run']==r),subject,r,ROOT/'data/human-rest-stream-cache') for r in [4,8,12]};X,y,bounds=assemble_training(streams,[4,8]);mean=X.mean((0,2),keepdims=True);scale=X.std((0,2),keepdims=True).clip(1e-8);x=torch.tensor((X-mean)/scale);weights=torch.tensor((len(y)/(3*np.bincount(y))).astype('float32'))
   for seed in [101,202,303]:
    torch.manual_seed(seed);n=network();opt=torch.optim.Adam(n.parameters(),lr=.001);losses=[]
    for _ in range(40):
     n.train();opt.zero_grad();loss=nn.functional.cross_entropy(n(x),torch.tensor(y),weight=weights);loss.backward();opt.step();losses.append(loss.item())
    a=dict(weights=n.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),configuration=streams[4]['metadata']['configuration'],classes=CLASS_NAMES,training_windows=bounds,training_runs=[4,8],seed=seed,subject=subject,loss=losses,protocol_hash=sha(out/'protocol.json'));name=f'{subject}-{seed}.pt';torch.save(a,out/name)
    original=h.predict;h.predict=lambda artifact,electrodes,channels,sampling_hz:inference(artifact,electrodes)
    try:metrics,trace=evaluate(a,streams[12],[.5])
    finally:h.predict=original
    np.savez_compressed(out/f'{subject}-{seed}.npz',**trace);rows.append(dict(subject=subject,seed=seed,checkpoint=name,loss=losses,**metrics));write_json(out/'results.json',rows);print(subject,seed,metrics['raw']['balanced_accuracy'],flush=True)
  write_json(out/'baseline.json',[r for r in historical if r['arm']=='two_runs']);write_json(out/'manifest.json',records)
 else:
  out=ROOT/(ROOT/'artifacts/dropout-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());errors=[]
  from .eeg_stream import continuous_windows
  for r in rows:
   a=torch.load(out/r['checkpoint'],weights_only=True);m=next(m for m in records if m['subject']==r['subject'] and m['run']==12);s=read_stream(m['source'],r['subject'],12,ROOT/'data/human-rest-stream-cache');x=continuous_windows(s)[0];p=inference(a,x)
   with np.load(out/f"{r['subject']}-{r['seed']}.npz") as old:err=float(abs(p-old['probabilities']).max());assert err<=1e-7;errors.append(err)
  write_json(out/'verification.json',dict(models=len(errors),maximum_error=max(errors)));print('Verified',len(errors),max(errors))
if __name__=='__main__':main()
