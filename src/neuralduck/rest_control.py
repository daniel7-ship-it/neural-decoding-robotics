"""Label-free command gate and integer-sample continuous task scorer."""
import numpy as np
from sklearn.metrics import confusion_matrix

class RestGate:
 def __init__(self,threshold,sampling_hz=160,expiry_seconds=.25):
  self.threshold=float(threshold);self.expiry=int(round(expiry_seconds*sampling_hz));self.command=0;self.pending=0;self.count=0;self.last_seen=None;self.last_confirmation=None
 def update(self,probabilities,end_sample):
  p=np.asarray(probabilities)
  if p.shape!=(3,) or not np.isfinite(p).all() or np.any(p<0) or not np.isclose(p.sum(),1,atol=1e-5):raise ValueError('Invalid class probabilities')
  if self.last_seen is not None and end_sample<=self.last_seen:raise ValueError('Decision times must increase')
  if (self.last_seen is not None and end_sample-self.last_seen>self.expiry) or (self.command and end_sample-self.last_confirmation>self.expiry):self.command=0;self.pending=0;self.count=0
  candidate=int(p.argmax());candidate=candidate if candidate and p[candidate]>=self.threshold else 0
  self.count=self.count+1 if candidate==self.pending else 1;self.pending=candidate
  if self.count>=2:
   self.command=candidate
   if candidate:self.last_confirmation=int(end_sample)
  self.last_seen=int(end_sample);return self.command

def gate_trace(probabilities,ends,threshold):
 gate=RestGate(threshold);return np.array([gate.update(p,int(t)) for p,t in zip(probabilities,ends)],dtype='int64')
def class_metrics(labels,predictions):
 cm=confusion_matrix(labels,predictions,labels=[0,1,2]);den=cm.sum(1);recall=np.divide(cm.diagonal(),den,out=np.zeros(3,dtype=float),where=den!=0)
 return dict(balanced_accuracy=float(recall.mean()),recall=recall.tolist(),confusion=cm.tolist(),class_counts=den.tolist(),predicted_counts=cm.sum(0).tolist())
def summarize_commands(annotations,ends,commands,n_samples,sampling_hz=160):
 ends=np.asarray(ends,dtype='int64');cmd=np.asarray(commands,dtype='int64')
 if len(ends)!=len(cmd) or not len(ends) or np.any(np.diff(ends)<=0) or ends[-1]>=n_samples or ends[0]<0 or not np.isin(cmd,[0,1,2]).all():raise ValueError('Invalid continuous trace')
 stops=np.r_[ends[1:],n_samples];start_observation=int(ends[0]);activations=[];start=None
 for t,c,prior in zip(ends,cmd,np.r_[0,cmd[:-1]]):
  if c and not prior:start=int(t)
  if not c and prior:activations.append((start,int(t)));start=None
 if start is not None:activations.append((start,int(n_samples)))
 rest_seconds=stable_seconds=rest_move=stable_move=0.;events=carryover=new_events=new_stable=early_new=0;movements=[];rests=[];wrong_seconds=correct_seconds=movement_seconds=0.
 for a in annotations:
  left=max(int(a['start_sample']),start_observation);right=min(int(a['end_sample']),int(n_samples))
  if right<=left:continue
  mask=(stops>left)&(ends<right);starts=np.maximum(ends[mask],left);finish=np.minimum(stops[mask],right);values=cmd[mask];durations=(finish-starts)/sampling_hz;label=a['label'];full=a['start_sample']>=start_observation and a['end_sample']<=n_samples
  if label==0:
   boundary=max(left,a['start_sample']+int(2*sampling_hz));rest_seconds+=float(durations.sum());rest_move+=float(durations[values!=0].sum());stable_durations=np.maximum(0,finish-np.maximum(starts,boundary))/sampling_hz;stable_seconds+=float(stable_durations.sum());stable_move+=float(stable_durations[values!=0].sum())
   for begin,end in activations:
    if end<=left or begin>=right:continue
    events+=1
    if begin<a['start_sample']:carryover+=1
    else:
     new_events+=1
     if begin>=a['start_sample']+int(2*sampling_hz):new_stable+=1
     else:early_new+=1
   if full:
    zero=np.flatnonzero(values==0);delay=float((starts[zero[0]]-a['start_sample'])/sampling_hz) if len(zero) else None;sustained=bool(len(zero) and np.all(values[zero[0]:]==0));prior_i=np.searchsorted(ends,a['start_sample'],side='left')-1;incoming=int(cmd[prior_i]) if prior_i>=0 else 0
    rests.append(dict(trial_id=a['trial_id'],delay_seconds=delay,timely_sustained=bool(delay is not None and delay<=1. and sustained),sustained=sustained,incoming_movement=bool(incoming)))
  else:
   correct=values==label;wrong=(values!=0)&~correct;correct_seconds+=float(durations[correct].sum());wrong_seconds+=float(durations[wrong].sum());movement_seconds+=float(durations.sum())
   if full:
    hits=np.flatnonzero(correct);delay=float((starts[hits[0]]-a['start_sample'])/sampling_hz) if len(hits) else None;occupancy=float(durations[correct].sum()/durations.sum());interruptions=int(np.sum(correct[:-1]&~correct[1:])) if len(hits) else 0;wrong_events=int(np.sum(wrong&~np.r_[False,wrong[:-1]]))
    movements.append(dict(trial_id=a['trial_id'],label=label,delay_seconds=delay,missed=not bool(len(hits)),timely=bool(delay is not None and delay<=3.),correct_occupancy=occupancy,at_least_80_percent_correct_occupancy=bool(occupancy>=.8),interruptions=interruptions,wrong_direction_events=wrong_events,wrong_direction_episode=bool(wrong.any())))
 delays=[r['delay_seconds'] for r in movements if r['delay_seconds'] is not None];ratio=lambda a,b:float(a/b) if b else None
 return dict(observation_start_sample=start_observation,observation_end_sample=int(n_samples),rest_seconds=rest_seconds,established_rest_seconds=stable_seconds,rest_command_occupancy=ratio(rest_move,rest_seconds),established_rest_command_occupancy=ratio(stable_move,stable_seconds),false_rest_events=events,carryover_rest_events=carryover,new_rest_events=new_events,early_new_rest_events=early_new,established_new_rest_events=new_stable,all_rest_events_per_minute=ratio(events*60,rest_seconds),established_new_rest_events_per_minute=ratio(new_stable*60,stable_seconds),movements=movements,rests=rests,movement_episodes=len(movements),missed_movement_episodes=sum(r['missed'] for r in movements),timely_movement_fraction=ratio(sum(r['timely'] for r in movements),len(movements)),movement_recall_by_direction=[ratio(sum(not r['missed'] for r in movements if r['label']==label),sum(r['label']==label for r in movements)) for label in [1,2]],correct_command_occupancy=ratio(correct_seconds,movement_seconds),interruptions=sum(r['interruptions'] for r in movements),wrong_direction_episodes=sum(r['wrong_direction_episode'] for r in movements),wrong_direction_episode_fraction=ratio(sum(r['wrong_direction_episode'] for r in movements),len(movements)),wrong_direction_seconds=wrong_seconds,delay_median_seconds=float(np.median(delays)) if delays else None,delay_p95_seconds=float(np.quantile(delays,.95)) if delays else None,timely_sustained_stop_fraction=ratio(sum(r['timely_sustained'] for r in rests),len(rests)),eligible_stop_episodes=len(rests),incoming_movement_stop_episodes=sum(r['incoming_movement'] for r in rests))
