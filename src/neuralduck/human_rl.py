"""Bounded reward-driven fine tuning of the project's own human EEG decoder."""
import copy,json,uuid
from pathlib import Path
import numpy as np,torch
from .human_rest_experiment import ROOT,architecture,load_artifact,predict,sha
from .eeg_stream import read_stream,continuous_windows
from .rest_control import gate_trace,class_metrics,summarize_commands

def reward(actions,labels):
 return torch.where(actions==labels,1.,torch.where((labels==0)&(actions!=0),-4.,torch.where(actions==0,-1.,-2.)))
def main():
 torch.set_num_threads(2)
 out=ROOT/'artifacts/human-rl'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(method='REINFORCE contextual bandit; recorded EEG actions cannot change recordings; not closed-loop robot RL',subjects=[2,3,4,5,6],seeds=[101,202,303],adaptation_run=4,validation_run=8,evaluation_run=12,scope='Previously inspected development subjects/runs; exploratory, not fresh confirmation',updates=30,lr=.0003,batch=192,kl_weight=.2,trainable='final Linear16->3 head only; own existing feature extractor fixed',reward={'correct':1,'movement_during_rest':-4,'missed_movement':-1,'wrong_direction':-2},gate=.5,selection='final update only; no gate search; retain original unless mean gated BA gains >=.02, movement recalls both >=.5 and rest occupancy increases <=.01',inference='electrode windows only; labels used by training reward and scoring only',original='one_run seed101 personalized decoder; equal recording exposure for frozen comparison',evaluation='updates disabled; all seeds reported; no final tuning')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));(out/'source-lock.json').write_text(json.dumps({'implementation':sha(Path(__file__))}));rows=[];manifest=[]
 base=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip()
 for subject in protocol['subjects']:
  streams={run:read_stream(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{run:02}.edf')),subject,run,ROOT/'data/human-rest-stream-cache') for run in (4,8,12)}
  for run,s in streams.items():manifest.append(dict(split={4:'adaptation',8:'validation',12:'evaluation'}[run],**s['metadata']))
  original=load_artifact(base/f'development-{subject}-one_run-cnn-101.pt')
  X,_,y,*_=continuous_windows(streams[4]);z=torch.tensor((X-original['mean'].numpy())/original['scale'].numpy());labels=torch.tensor(y)
  net=architecture();net.load_state_dict(original['weights']);net.eval()
  with torch.no_grad():features=net[:-1](z).detach();reference=net[-1](features).softmax(1).detach()
  for seed in protocol['seeds']:
   torch.manual_seed(seed);head=copy.deepcopy(net[-1]);opt=torch.optim.Adam(head.parameters(),lr=protocol['lr']);curves=[]
   for update in range(protocol['updates']):
    idx=torch.randint(len(y),(protocol['batch'],));p=head(features[idx]).softmax(1);dist=torch.distributions.Categorical(p);actions=dist.sample();r=reward(actions,labels[idx]);adv=r-r.mean();kl=(p*(p.clamp_min(1e-8).log()-reference[idx].clamp_min(1e-8).log())).sum(1).mean();loss=-(dist.log_prob(actions)*adv.detach()).mean()+protocol['kl_weight']*kl
    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step();curves.append(dict(update=update,loss=float(loss),reward=float(r.mean()),kl=float(kl)))
   candidate=copy.deepcopy(original);adapted=architecture();adapted.load_state_dict(original['weights']);adapted[-1].load_state_dict(head.state_dict());candidate['weights']=adapted.state_dict();candidate['rl_protocol']=protocol;torch.save(candidate,out/f'{subject}-{seed}.pt')
   reloaded=load_artifact(out/f'{subject}-{seed}.pt')
   for run in (8,12):
    stream=streams[run];x,ends,truth,*_=continuous_windows(stream);channels=stream['metadata']['configuration']['channels']
    for name,a in [('frozen',original),('rl',reloaded)]:
     p=predict(a,x,channels,160);cmd=gate_trace(p,ends,.5);metrics=dict(raw=class_metrics(truth,p.argmax(1)),gated=class_metrics(truth,cmd),command=summarize_commands(stream['metadata']['annotations'],ends,cmd,stream['metadata']['evaluation_end_sample']));rows.append(dict(subject=subject,seed=seed,run=run,method=name,**metrics));np.savez_compressed(out/f'{subject}-{seed}-{run}-{name}.npz',probabilities=p,commands=cmd,ends=ends,labels=truth)
   (out/f'{subject}-{seed}-curves.json').write_text(json.dumps(curves));(out/'results.json').write_text(json.dumps(rows,indent=2));print(subject,seed,flush=True)
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));summary={}
 for method in ('frozen','rl'):
  r=[r for r in rows if r['run']==12 and r['method']==method];summary[method]={k:float(np.mean([v for v in values])) for k,values in {'gated_balanced_accuracy':[x['gated']['balanced_accuracy'] for x in r],'rest_occupancy':[x['command']['rest_command_occupancy'] for x in r],'timely_movement':[x['command']['timely_movement_fraction'] for x in r],'left_recall':[x['gated']['recall'][1] for x in r],'right_recall':[x['gated']['recall'][2] for x in r]}.items()}
 a,b=summary['rl'],summary['frozen'];summary['accepted']=a['gated_balanced_accuracy']>=b['gated_balanced_accuracy']+.02 and min(a['left_recall'],a['right_recall'])>=.5 and a['rest_occupancy']<=b['rest_occupancy']+.01
 (out/'summary.json').write_text(json.dumps(summary,indent=2));(ROOT/'artifacts/human-rl-current.txt').write_text(str(out.relative_to(ROOT)));print(out,summary,flush=True)
if __name__=='__main__':main()
