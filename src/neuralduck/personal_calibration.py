"""Personal calibration training from three disjoint validated lab sessions."""
import argparse,copy,json
from pathlib import Path
import numpy as np,torch
from scipy.signal import butter,sosfilt
from .lab_intake import load_session
from .feature_benchmark import bandpower

def prepare(folder):
 x,m,events,provenance=load_session(folder)
 if m['sampling_hz']!=160:raise ValueError('Calibration currently requires160Hz; other rates need a validated causal processing adapter')
 x=x-x.mean(0,keepdims=True);x=sosfilt(butter(4,[8,30],btype='bandpass',fs=160,output='sos'),x,axis=-1);windows=[];labels=[]
 mapping={'rest':0,'left_hand':1,'right_hand':2}
 if any(e['instruction'] not in mapping for e in events):raise ValueError('Initial personal calibration is rest/left_hand/right_hand only')
 for e in events:
  for end in range(e['start_sample']+480,e['end_sample']+1,80):windows.append(x[:,end-320:end]);labels.append(mapping[e['instruction']])
 if set(labels)!={0,1,2}:raise ValueError('Need sufficient labeled examples of all three classes')
 return bandpower(np.asarray(windows)),np.asarray(labels),m,provenance

def main():
 p=argparse.ArgumentParser();p.add_argument('--train',required=True);p.add_argument('--validation',required=True);p.add_argument('--evaluation',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();parts=[prepare(f) for f in [a.train,a.validation,a.evaluation]]
 if len({v[3]['data_sha256'] for v in parts})!=3 or len({(v[2]['subject_id'],v[2]['session_id']) for v in parts})!=3:raise ValueError('Three distinct recordings/session identities required')
 if len({v[2]['subject_id'] for v in parts})!=1:raise ValueError('Personal calibration requires same participant')
 if any(v[2]['channels']!=parts[0][2]['channels'] or v[2]['reference']!=parts[0][2]['reference'] for v in parts):raise ValueError('Montage/reference mismatch')
 if a.output.exists():raise FileExistsError('Use new output directory')
 a.output.mkdir(parents=True);torch.set_num_threads(2);torch.manual_seed(101);x,y,m,_=parts[0];mean=x.mean(0,keepdims=True);scale=x.std(0,keepdims=True).clip(1e-6);z=[torch.tensor((v[0]-mean)/scale) for v in parts];targets=[torch.tensor(v[1]) for v in parts];net=torch.nn.Sequential(torch.nn.Linear(x.shape[1],32),torch.nn.ReLU(),torch.nn.Linear(32,3));opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=.01);best=None;lossbest=float('inf');curves=[]
 for step in range(150):
  loss=torch.nn.functional.cross_entropy(net(z[0]),targets[0]);opt.zero_grad();loss.backward();opt.step()
  with torch.no_grad():vl=float(torch.nn.functional.cross_entropy(net(z[1]),targets[1]))
  curves.append([float(loss.detach()),vl])
  if vl<lossbest:lossbest=vl;best=copy.deepcopy(net.state_dict())
 net.load_state_dict(best)
 with torch.no_grad():p=net(z[2]).softmax(1).numpy()
 from .rest_control import class_metrics
 torch.save(dict(weights=best,architecture=[x.shape[1],32,3],mean=torch.tensor(mean),scale=torch.tensor(scale),channels=m['channels'],sampling_hz=160,classes=['rest','left_hand','right_hand'],preprocessing='average reference then causalButterworth4 8-30Hz; Welch log-power 3bands;2s',robot_enabled=False),a.output/'personal-decoder.pt');(a.output/'report.json').write_text(json.dumps(dict(evaluation=class_metrics(parts[2][1],p.argmax(1)),provenance=[v[3] for v in parts],losses=curves,robot_enabled=False,limitation='Pure labeled windows only; continuous rest, transitions, streaming and simulator acceptance required before robot control'),indent=2));np.savez_compressed(a.output/'evaluation.npz',probabilities=p,labels=parts[2][1])
if __name__=='__main__':main()
