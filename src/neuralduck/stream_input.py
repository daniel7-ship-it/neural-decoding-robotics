"""Causal raw-block input. No labels or task schedule enter this interface."""
import numpy as np
import torch
from scipy.signal import butter,sosfilt
from .human_rest_experiment import architecture
from .rest_control import RestGate
class StreamingDecoder:
 def __init__(self,artifact,channels,sampling_hz=160,units='volts'):
  c=artifact['configuration']
  if channels!=c['channels'] or sampling_hz!=160 or units!='volts':raise ValueError('Channels, rate or units incompatible')
  f=c['filter']
  if f['kind']!='butterworth_sos' or not f['causal'] or c['reference']!='average_all_eeg':raise ValueError('Unsupported preprocessing')
  self.sos=butter(f['order'],[f['low_hz'],f['high_hz']],btype='bandpass',fs=160,output='sos');self.artifact=artifact;self.net=architecture();self.net.load_state_dict(artifact['weights']);self.net.eval();self.reset()
 def reset(self):
  self.zi=np.zeros((len(self.sos),64,2));self.samples=np.empty((64,0),dtype='float32');self.next_end=320;self.gate=RestGate(.5);self.connected=True;self.command=0
 def disconnect(self):self.connected=False;self.command=0;self.gate=RestGate(.5)
 def feed(self,values,start_sample):
  try:
   x=np.asarray(values)
   if not self.connected or start_sample!=self.samples.shape[1] or x.ndim!=2 or x.shape[0]!=64 or not x.shape[1] or not np.isfinite(x).all():raise ValueError('Disconnected, stale or malformed input; reset required')
   y,self.zi=sosfilt(self.sos,x-x.mean(axis=0,keepdims=True),axis=-1,zi=self.zi);self.samples=np.concatenate((self.samples,y.astype('float32')),axis=1);rows=[]
   while self.next_end<=self.samples.shape[1]:
    w=self.samples[:,self.next_end-320:self.next_end][None];a=self.artifact
    with torch.inference_mode():p=self.net(torch.tensor((w-a['mean'].numpy())/a['scale'].numpy())).softmax(1).numpy()[0]
    self.command=int(self.gate.update(p,self.next_end));rows.append(dict(end_sample=self.next_end,probabilities=p,command=self.command));self.next_end+=16
   return rows
  except Exception:self.disconnect();raise
