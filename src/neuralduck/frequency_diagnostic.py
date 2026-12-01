"""Diagnose training fit versus cross-recording transfer without tuning models."""
import json
import numpy as np,torch
from .frequency_network import ROOT,network,bandpower,continuous_windows,read_stream,read_bilateral_stream
from .rest_control import class_metrics

def main():
 torch.set_num_threads(2);out=ROOT/(ROOT/'artifacts/frequency-network-current.txt').read_text().strip();rows=[]
 for subject in [2,3,4,5,6]:
  for task,runs in [('turn',[4,8,12]),('forward_backward',[6,10,14])]:
   a=torch.load(out/f'{subject}-{task}-101-supervised_extra.pt',weights_only=True);net=network();net.load_state_dict(a['weights']);loader=read_stream if task=='turn' else read_bilateral_stream
   for split,run in zip(['training','validation','evaluation'],runs):
    s=loader(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{run:02}.edf')),subject,run,ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache'));x,e,y,stable,*_=continuous_windows(s);f=bandpower(x);z=(f-a['mean'].numpy())/a['scale'].numpy()
    with torch.no_grad():p=net(torch.tensor(z)).softmax(1).numpy()
    rows.append(dict(subject=subject,task=task,split=split,raw=class_metrics(y,p.argmax(1)),pure=class_metrics(y[stable],p[stable].argmax(1)),six_sigma_fraction=float((np.abs(z)>6).mean()),mean_absolute_z=float(np.abs(z).mean())))
 (out/'transfer-diagnostic.json').write_text(json.dumps(rows,indent=2))
 for task in ['turn','forward_backward']:
  for split in ['training','validation','evaluation']:
   a=[r for r in rows if r['task']==task and r['split']==split];print(task,split,'rawBA',np.mean([r['raw']['balanced_accuracy'] for r in a]),'pureBA',np.mean([r['pure']['balanced_accuracy'] for r in a]),'outlier',np.mean([r['six_sigma_fraction'] for r in a]))
if __name__=='__main__':main()
