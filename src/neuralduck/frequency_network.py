"""Own frequency-feature network, supervised versus reward-driven updates."""
import copy,json,uuid,time,hashlib
import numpy as np,torch
from torch import nn
from .human_rest_experiment import ROOT,write_json,sha
from .eeg_stream import read_stream,continuous_windows
from .bilateral_stream import read_bilateral_stream
from .feature_benchmark import bandpower
from .rest_control import gate_trace,class_metrics,summarize_commands

def network():return nn.Sequential(nn.Linear(192,32),nn.ReLU(),nn.Linear(32,3))
def rewards(a,y):return torch.where(a==y,1.,torch.where((y==0)&(a!=0),-4.,torch.where(a==0,-1.,-2.)))
def metrics(p,s):
 _,e,y,*_=continuous_windows(s);cmd=gate_trace(p,e,.5);return dict(raw=class_metrics(y,p.argmax(1)),gated=class_metrics(y,cmd),command=summarize_commands(s['metadata']['annotations'],e,cmd,s['metadata']['evaluation_end_sample']))
def qualifies(r):
 c=r['command'];return min(r['gated']['recall'][1:])>=.5 and c['rest_command_occupancy']<=.05 and c['timely_movement_fraction']>=.7 and c['timely_sustained_stop_fraction']>=.8

def main():
 torch.set_num_threads(2);started=time.time();out=ROOT/'artifacts/frequency-network'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(subjects=[2,3,4,5,6],tasks={'turn':[4,8,12],'forward_backward':[6,10,14]},seeds=[101,202,303],architecture=[192,32,3],parameters=6275,features='64channels x Welch log power bands8-13,13-20,20-30Hz; causal2s electrode windows',normalization='train-run features only',gate=.5,initial_training=200,additional_updates=100,batch=128,lr=.001,arms=['supervised_extra','bandit_extra'],bandit='REINFORCE actions sampled from model; reward correct+1, rest false movement-4, missed-1, wrong-2; KL .2 to initial model',selection='fixed final updates, all seeds reported; no model selected on evaluation',acceptance='both movement recalls>=.5; rest occupancy<=.05; timely movement>=.7; sustained stopping>=.8',scope='Previously inspected development participants, not confirmatory; own model architecture, no external weights',sanity='subject2 both tasks label-shuffled initial training seed901')
 write_json(out/'protocol.json',protocol);write_json(out/'source-lock.json',{'implementation':sha(__file__),'features':sha(ROOT/'src/neuralduck/feature_benchmark.py')});manifest=[];results=[]
 for subject in protocol['subjects']:
  for task,runs in protocol['tasks'].items():
   loader=read_stream if task=='turn' else read_bilateral_stream
   streams={r:loader(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{r:02}.edf')),subject,r,ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache')) for r in runs}
   for i,r in enumerate(runs):manifest.append(dict(split=['training','validation','evaluation'][i],**streams[r]['metadata']))
   write_json(out/'manifest.json',manifest)
   data={r:continuous_windows(s)[:3] for r,s in streams.items()};features={r:bandpower(d[0]) for r,d in data.items()};mean=features[runs[0]].mean(0,keepdims=True);scale=features[runs[0]].std(0,keepdims=True).clip(1e-6);z={r:torch.tensor((x-mean)/scale) for r,x in features.items()};y=torch.tensor(data[runs[0]][2]);classweight=torch.tensor((len(y)/(3*np.bincount(y,minlength=3))).astype('float32'))
   for seed in protocol['seeds']+([901] if subject==2 else []):
    torch.manual_seed(seed);target=y[torch.randperm(len(y))] if seed==901 else y;net=network();opt=torch.optim.Adam(net.parameters(),lr=.001);initial=[]
    for update in range(200):
     idx=torch.randint(len(y),(128,));loss=nn.functional.cross_entropy(net(z[runs[0]][idx]),target[idx],weight=classweight);opt.zero_grad();loss.backward();opt.step();initial.append(float(loss.detach()))
    base=copy.deepcopy(net.state_dict())
    with torch.no_grad():reference=net(z[runs[0]]).softmax(1)
    for arm in (['shuffle'] if seed==901 else protocol['arms']):
     net.load_state_dict(base);opt=torch.optim.Adam(net.parameters(),lr=.001);curves=[]
     for update in range(100):
      idx=torch.randint(len(y),(128,));logits=net(z[runs[0]][idx])
      if arm=='bandit_extra':
       p=logits.softmax(1);dist=torch.distributions.Categorical(p);a=dist.sample();reward=rewards(a,target[idx]);kl=(p*(p.clamp_min(1e-8).log()-reference[idx].clamp_min(1e-8).log())).sum(1).mean();loss=-(dist.log_prob(a)*(reward-reward.mean()).detach()).mean()+.2*kl
      else:loss=nn.functional.cross_entropy(logits,target[idx],weight=classweight)
      opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();curves.append(float(loss.detach()))
     stem=f'{subject}-{task}-{seed}-{arm}';path=out/(stem+'.pt');torch.save(dict(weights=net.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),architecture=[192,32,3],classes=streams[runs[0]]['metadata']['class_names'],channels=streams[runs[0]]['metadata']['configuration']['channels'],configuration=streams[runs[0]]['metadata']['configuration'],training_run=runs[0],subject=subject,seed=seed,arm=arm,protocol_sha256=sha(out/'protocol.json')),path);loaded=torch.load(path,weights_only=True);check=network();check.load_state_dict(loaded['weights'])
     for split,r in [('validation',runs[1]),('evaluation',runs[2])]:
      with torch.no_grad():p=net(z[r]).softmax(1).numpy();reloaded=check(z[r]).softmax(1).numpy()
      assert np.array_equal(p,reloaded);row=dict(subject=subject,task=task,seed=seed,arm=arm,split=split,**metrics(p,streams[r]));row['qualified']=qualifies(row);results.append(row);np.savez_compressed(out/f'{stem}-{split}.npz',probabilities=p,ends=data[r][1],labels=data[r][2],commands=gate_trace(p,data[r][1],.5))
     write_json(out/(stem+'-loss.json'),dict(initial=initial,additional=curves));write_json(out/'results.json',results)
    print(subject,task,seed,flush=True)
 write_json(out/'completion.json',dict(seconds=time.time()-started,checkpoints=len(list(out.glob('*.pt'))),reloaded_predictions='exact'));(ROOT/'artifacts/frequency-network-current.txt').write_text(str(out.relative_to(ROOT)));print(out,flush=True)
if __name__=='__main__':main()
