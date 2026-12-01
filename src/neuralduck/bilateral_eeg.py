"""Separate both-hands/feet preprocessing; omitted channels never enter reference."""
import numpy as np
from scipy.signal import butter,sosfilt

EIGHT=('FC3','FCz','FC4','C3','Cz','C4','CP3','CP4')
CLASSES=('rest','both_hands','both_feet')
def task_labels(run):
 if run not in (6,10,14):raise ValueError('Only bilateral imagery runs6/10/14')
 return {'T0':0,'T1':1,'T2':2}
def prepare_channels(raw_electrodes,names,selected=None,sampling_hz=160):
 if sampling_hz!=160:raise ValueError('Expected160Hz')
 names=list(names);chosen=list(selected or names)
 if len(set(chosen))!=len(chosen) or any(c not in names for c in chosen):raise ValueError('Invalid channel selection')
 x=np.asarray(raw_electrodes)[[names.index(c) for c in chosen]].copy()
 if not np.isfinite(x).all():raise ValueError('Nonfinite EEG')
 x-=x.mean(0,keepdims=True)
 return sosfilt(butter(4,[8,30],btype='bandpass',fs=sampling_hz,output='sos'),x,axis=-1).astype('float32')
def robot_command(label,speed=.05):
 if label not in (0,1,2):raise ValueError('Invalid class')
 return (0. if label==0 else -speed if label==1 else speed,0.,0.)
