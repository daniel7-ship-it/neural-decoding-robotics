"""Independent saved-artifact inference/scoring and participant-paired report."""
import json,hashlib
import numpy as np,torch
from .frequency_network import ROOT,network,metrics,read_stream,read_bilateral_stream,continuous_windows,bandpower

def main():
 torch.set_num_threads(2);out=ROOT/(ROOT/'artifacts/frequency-network-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());manifest=json.loads((out/'manifest.json').read_text());verified=[]
 for subject in [2,3,4,5,6]:
  for task,runs in [('turn',[4,8,12]),('forward_backward',[6,10,14])]:
   loader=read_stream if task=='turn' else read_bilateral_stream
   s=loader(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{runs[2]:02}.edf')),subject,runs[2],ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache'));x,ends,y,*_=continuous_windows(s);features=bandpower(x)
   training=loader(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{runs[0]:02}.edf')),subject,runs[0],ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache'));trainfeatures=bandpower(continuous_windows(training)[0]);mean=trainfeatures.mean(0,keepdims=True);scale=trainfeatures.std(0,keepdims=True).clip(1e-6)
   for row in [r for r in rows if r['subject']==subject and r['task']==task and r['split']=='evaluation']:
    stem=f"{subject}-{task}-{row['seed']}-{row['arm']}";path=out/(stem+'.pt');a=torch.load(path,weights_only=True);assert a['training_run']==runs[0];np.testing.assert_array_equal(a['mean'].numpy(),mean);np.testing.assert_array_equal(a['scale'].numpy(),scale);net=network();net.load_state_dict(a['weights'])
    with torch.no_grad():p=net(torch.tensor((features-mean)/scale)).softmax(1).numpy()
    trace=np.load(out/(stem+'-evaluation.npz'));np.testing.assert_array_equal(p,trace['probabilities']);np.testing.assert_array_equal(ends,trace['ends']);np.testing.assert_array_equal(y,trace['labels']);m=metrics(p,s)
    assert all(m[k]==row[k] for k in ['raw','gated','command']);verified.append(dict(checkpoint=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),decisions=len(ends),probabilities_scoring='exact',normalization='training-only exact'))
   print('verified',subject,task,flush=True)
 summary={};paired={};rng=np.random.default_rng(741)
 for task in ['turn','forward_backward']:
  summary[task]={}
  for arm in ['supervised_extra','bandit_extra','shuffle']:
   selected=[r for r in rows if r['task']==task and r['arm']==arm and r['split']=='evaluation'];summary[task][arm]={key:float(np.mean([f(r) for r in selected])) for key,f in {'balanced_accuracy':lambda r:r['gated']['balanced_accuracy'],'rest_occupancy':lambda r:r['command']['rest_command_occupancy'],'timely_movement':lambda r:r['command']['timely_movement_fraction'],'correct_occupancy':lambda r:r['command']['correct_command_occupancy'],'wrong_direction':lambda r:r['command']['wrong_direction_episode_fraction'],'sustained_stop':lambda r:r['command']['timely_sustained_stop_fraction']}.items()};summary[task][arm]['qualified_models']=sum(r['qualified'] for r in selected)
  differences=[]
  for subject in [2,3,4,5,6]:
   mean=lambda arm:np.mean([r['gated']['balanced_accuracy'] for r in rows if r['subject']==subject and r['task']==task and r['arm']==arm and r['split']=='evaluation']);differences.append(float(mean('bandit_extra')-mean('supervised_extra')))
  boot=np.mean(rng.choice(differences,(5000,5),replace=True),axis=1);paired[task]=dict(subject_differences=differences,mean=float(np.mean(differences)),descriptive_ci95=np.quantile(boot,[.025,.975]).tolist(),unit='participant, not seed; five development people')
 (out/'verification.json').write_text(json.dumps(verified,indent=2));(out/'summary.json').write_text(json.dumps(summary,indent=2));(out/'paired.json').write_text(json.dumps(paired,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
