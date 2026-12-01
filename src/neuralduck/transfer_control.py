"""Trial-separated transfer, regularization, multirecording and calibration audit."""
import copy,json,uuid
import numpy as np,torch,mne
from scipy.signal import butter,sosfilt
from mne.datasets import eegbci
from .frequency_network import ROOT,network,bandpower,metrics,qualifies,write_json,read_stream,read_bilateral_stream,continuous_windows
from .rest_control import class_metrics

def trial_masks(stream):
 _,ends,labels,*_=continuous_windows(stream);annotations=stream['metadata']['annotations'];train=np.zeros(len(ends),bool);validation=train.copy();held=train.copy();ids=[]
 for label in range(3):
  group=[a for a in annotations if a['label']==label]
  for i,a in enumerate(group):
   destination=train if i%5<3 else validation if i%5==3 else held
   destination|=(ends-320>=a['start_sample'])&(ends<a['end_sample']);ids.append(dict(trial=a['trial_id'],split='train' if i%5<3 else 'validation' if i%5==3 else 'within_recording_holdout'))
 assert not np.any(train&validation|train&held|validation&held)
 return train,validation,held,ids

def main():
 torch.set_num_threads(2);out=ROOT/'artifacts/transfer-control'/uuid.uuid4().hex;out.mkdir(parents=True)
 protocol=dict(subjects=[2,3,4,5,6],tasks={'turn':[4,8,12],'forward_backward':[6,10,14]},seeds=[101,202,303],architecture=[192,32,3],arms=['current','regularized','multiple_recordings','calibrated'],updates=150,batch=96,lr=.001,regularization='Adam weight_decay .01, normalized feature Gaussian noise .1, 5% channels masked across all3bands',early_selection='minimum validation loss checked every10 updates, fixed maximum150; current final150',within_split='pure2s windows; class-stratified annotation order modulo5:0,1,2train;3validation;4holdout; full trial membership; same continuous filter context',multi='base training trials plus second recording after60seconds; second first60reserved for calibration arm',calibration='regularized model +30 supervised updates on first60seconds second run; base validation selects final10/20/30; normalization fixed; final recording untouched by adaptation',evaluation='third recording complete continuous scoring; previously inspected development only',acceptance='movement recalls>=.5, timely>=.7, rest occupancy<=.05, sustained stop>=.8; both tasks; no automatic simulator promotion',rl='deferred pending recognition and acceptance')
 write_json(out/'protocol.json',protocol);rows=[];audit=[];splits=[];manifest=[]
 for subject in protocol['subjects']:
  for task,runs in protocol['tasks'].items():
   loader=read_stream if task=='turn' else read_bilateral_stream;streams={r:loader(next((ROOT/'data/physionet').rglob(f'S{subject:03}R{r:02}.edf')),subject,r,ROOT/'data'/('human-rest-stream-cache' if task=='turn' else 'bilateral-cache')) for r in runs}
   channels=streams[runs[0]]['metadata']['configuration']['channels']
   for r,s in streams.items():
    meta=s['metadata'];assert meta['configuration']['channels']==channels;raw=mne.io.read_raw_edf(meta['source'],preload=True,verbose=False);eegbci.standardize(raw);raw.pick('eeg');assert raw.ch_names==channels and raw.info['sfreq']==160
    x=raw.get_data();x-=x.mean(0,keepdims=True);filtered=sosfilt(butter(4,[8,30],btype='bandpass',fs=160,output='sos'),x,axis=-1).astype('float32');np.testing.assert_array_equal(filtered,s['electrodes']);assert meta['class_names']==(['rest','left','right'] if task=='turn' else ['rest','both_hands','both_feet']);assert np.max(np.abs(x.mean(0)))<1e-12
    audit.append(dict(subject=subject,task=task,run=r,channels='exact',volts='MNE SI conversion',reference='independently recomputed average',filter='exact causal samples',labels=meta['class_names']));manifest.append(meta)
   arrays={r:continuous_windows(s)[:3] for r,s in streams.items()};features={r:bandpower(a[0]) for r,a in arrays.items()};tr,va,hold,ids=trial_masks(streams[runs[0]]);splits.append(dict(subject=subject,task=task,trials=ids));base=features[runs[0]];target=arrays[runs[0]][2]
   for seed in protocol['seeds']:
    regular=None
    for arm in protocol['arms']:
     torch.manual_seed(seed);trainx=base[tr];trainy=target[tr]
     if arm=='multiple_recordings':
      mask=arrays[runs[1]][1]-320>=9600;trainx=np.concatenate([trainx,features[runs[1]][mask]]);trainy=np.concatenate([trainy,arrays[runs[1]][2][mask]])
     if arm=='calibrated':
      mean,scale,weights=regular;mask=arrays[runs[1]][1]<=9600;trainx=features[runs[1]][mask];trainy=arrays[runs[1]][2][mask]
     else:mean=trainx.mean(0,keepdims=True);scale=trainx.std(0,keepdims=True).clip(1e-6)
     net=network()
     if arm=='calibrated':net.load_state_dict(weights)
     z=torch.tensor((trainx-mean)/scale);y=torch.tensor(trainy);v=torch.tensor((base[va]-mean)/scale);vy=torch.tensor(target[va]);opt=torch.optim.Adam(net.parameters(),lr=.001,weight_decay=0 if arm=='current' else .01);best=None;bestloss=float('inf');curves=[]
     for step in range(1,31 if arm=='calibrated' else 151):
      idx=torch.randint(len(y),(96,));a=z[idx].clone()
      if arm not in ('current','calibrated'):
       a+=torch.randn_like(a)*.1;mask=(torch.rand(len(a),64)>.05).repeat(1,3);a*=mask
      loss=torch.nn.functional.cross_entropy(net(a),y[idx]);opt.zero_grad();loss.backward();opt.step()
      if step%10==0:
       with torch.no_grad():vl=float(torch.nn.functional.cross_entropy(net(v),vy))
       curves.append(dict(step=step,train=float(loss.detach()),validation=vl))
       if vl<bestloss or arm=='current':bestloss=vl;best=copy.deepcopy(net.state_dict())
     net.load_state_dict(best)
     if arm=='regularized':regular=(mean.copy(),scale.copy(),copy.deepcopy(best))
     stem=f'{subject}-{task}-{seed}-{arm}';torch.save(dict(weights=best,mean=torch.tensor(mean),scale=torch.tensor(scale),configuration=streams[runs[0]]['metadata']['configuration']),out/(stem+'.pt'));write_json(out/(stem+'-loss.json'),curves)
     with torch.no_grad():within=net(torch.tensor((base[hold]-mean)/scale)).softmax(1).numpy();p=net(torch.tensor((features[runs[2]]-mean)/scale)).softmax(1).numpy()
     row=dict(subject=subject,task=task,seed=seed,arm=arm,within=class_metrics(target[hold],within.argmax(1)),**metrics(p,streams[runs[2]]));row['qualified']=qualifies(row);rows.append(row);np.savez_compressed(out/(stem+'-evaluation.npz'),probabilities=p,ends=arrays[runs[2]][1],labels=arrays[runs[2]][2]);write_json(out/'results.json',rows)
    print(subject,task,seed,flush=True)
 write_json(out/'audit.json',audit);write_json(out/'splits.json',splits);write_json(out/'manifest.json',manifest);(ROOT/'artifacts/transfer-control-current.txt').write_text(str(out.relative_to(ROOT)));print(out,flush=True)
if __name__=='__main__':main()
