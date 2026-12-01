"""Small synthetic contextual-bandit comparison, never human EEG or locomotion RL."""
import json,uuid,copy
from collections import deque
import numpy as np,torch
from torch import nn
from .interactive_demo import SavedElectrodeDecoder,causal_feature_window
from .closed_loop import ContinuousCircuit
from .demo import ROOT

def recording(session):
 c=ContinuousCircuit(42,session,noise=.5);samples=deque(maxlen=20);xs=[];ys=[]
 schedule=[(0,120),(1,8),(0,8),(2,8),(0,8)]*2
 tick=0
 for label,seconds in schedule:
  for j in range(seconds*100):
   samples.append(c.sample({0:0,1:1,2:-1}[label],tick*.01));tick+=1
   if tick%10==0 and len(samples)==20:xs.append(causal_feature_window(samples));ys.append(label)
 return np.asarray(xs),np.asarray(ys)
def metrics(net,x,y):
 with torch.no_grad():p=net(x).softmax(1);pred=p.argmax(1).numpy()
 recall=[float(np.mean(pred[y==k]==k)) for k in range(3)]
 return dict(recall=recall,balanced_accuracy=float(np.mean(recall)),rest_movement_fraction=float(np.mean(pred[y==0]!=0)))
def main():
 torch.set_num_threads(2);out=ROOT/'artifacts/synthetic-bandit'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(train_session=201,validation_session=202,evaluation_session=203,seeds=[101,202,303],supervised_steps=100,bandit_steps=60,lr=.001,bandit_lr=.0001,method='contextual bandit REINFORCE, action does not influence electrode observations',reward='correct+1; wrong rest movement-5; wrong direction-2; missed movement-1; simulated training labels unavailable with unlabeled real band',acceptance='validation each movement recall>=.7, rest movement<=.01, BA no lower than frozen; no evaluation tuning',feature_extractor='48->32 frozen during bandit',scope='fixed toy anatomy/session electrode variation; not human EEG')
 (out/'protocol.json').write_text(json.dumps(protocol,indent=2));data={s:recording(s) for s in [201,202,203]};mean=data[201][0].mean(0);scale=data[201][0].std(0).clip(1e-6);tensors={s:(torch.tensor((x-mean)/scale),torch.tensor(y)) for s,(x,y) in data.items()};rows=[]
 for seed in protocol['seeds']:
  torch.manual_seed(seed);net=nn.Sequential(nn.Linear(48,32),nn.ReLU(),nn.Linear(32,3));opt=torch.optim.Adam(net.parameters(),lr=.001);x,y=tensors[201];weights=torch.tensor((len(y)/(3*np.bincount(y.numpy()))).astype('float32'));losses=[]
  for _ in range(100):
   opt.zero_grad();loss=nn.functional.cross_entropy(net(x),y,weight=weights);loss.backward();opt.step();losses.append(float(loss.detach()))
  frozen=copy.deepcopy(net);adaptive=copy.deepcopy(net)
  for p in adaptive[0].parameters():p.requires_grad=False
  opt=torch.optim.Adam(adaptive[-1].parameters(),lr=.0001)
  for _ in range(60):
   dist=torch.distributions.Categorical(logits=adaptive(x));action=dist.sample();reward=torch.where(action==y,1.,torch.where(y==0,-5.,torch.where(action==0,-1.,-2.)));loss=-(dist.log_prob(action)*reward).mean();opt.zero_grad();loss.backward();opt.step()
  validation=metrics(adaptive,*tensors[202]);reference=metrics(frozen,*tensors[202]);accepted=min(validation['recall'][1:])>=.7 and validation['rest_movement_fraction']<=.01 and validation['balanced_accuracy']>=reference['balanced_accuracy']
  for name,n in [('supervised',frozen),('bandit',adaptive)]:
   torch.save(dict(state_dict=n.state_dict(),mean=torch.tensor(mean),scale=torch.tensor(scale),architecture=[48,32,3],seed=seed,protocol=protocol),out/f'{name}-{seed}.pt');rows.append(dict(seed=seed,kind=name,validation_accepted=accepted if name=='bandit' else None,validation=metrics(n,*tensors[202]),evaluation=metrics(n,*tensors[203])))
 (out/'results.json').write_text(json.dumps(rows,indent=2));(ROOT/'artifacts/synthetic-bandit-current.txt').write_text(str(out.relative_to(ROOT)));print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
