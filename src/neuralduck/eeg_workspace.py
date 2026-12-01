"""Real EEG observation workspace embedded in the existing control panel."""
import json,time,hashlib,threading,queue
from pathlib import Path
import numpy as np
import torch
from .human_eeg_benchmark import ROOT
from .human_rest_experiment import load_artifact,predict
from .eeg_stream import read_stream,continuous_windows
from .probability_gate import ProbabilityReplay

class WorkspaceReplay:
 def __init__(self,checkpoint,recording):
  self.task="turn"
  self.checkpoint=Path(checkpoint);self.recording=Path(recording)
  from .model_package import load
  self.artifact=load(self.checkpoint)[0] if self.checkpoint.is_dir() else load_artifact(self.checkpoint)
  name=self.recording.stem;subject=int(name[1:4]);run=int(name[5:7])
  self.stream=read_stream(self.recording,subject,run,ROOT/'data/human-rest-stream-cache')
  x,self.ends,self.labels,*_=continuous_windows(self.stream)
  started=time.perf_counter()
  from .stream_input import StreamingDecoder
  decoder=StreamingDecoder(self.artifact,self.stream['metadata']['configuration']['channels'])
  rows=[];raw=self.stream['referenced'];limit=int(self.ends[-1])+1
  for start in range(0,limit,73):rows+=decoder.feed(raw[:,start:min(start+73,limit)],start)
  self.probabilities=np.array([row['probabilities'] for row in rows])
  self.inference_seconds=time.perf_counter()-started
  self.engine=ProbabilityReplay(self.probabilities,self.ends);self.reset()
 def reset(self):
  self.engine.reset();self.index=0;self.log=[];self.running=False
 def step(self):
  row=self.engine.step();i=self.index;self.index+=1
  row=dict(row,probabilities=self.probabilities[i].tolist(),prediction=int(self.probabilities[i].argmax()),dataset_instruction=int(self.labels[i]),workspace_output_command=row['command'],robot_state='command proposed; applied state belongs to runtime',observe_only=False)
  self.log.append(row);return row
 def save(self,path):
  Path(path).write_text(json.dumps(dict(model_sha256=hashlib.sha256((self.checkpoint/'weights.pt' if self.checkpoint.is_dir() else self.checkpoint).read_bytes()).hexdigest(),recording_sha256=self.stream['metadata']['sha256'],configuration=self.artifact['configuration'],mode='prerecorded human EEG replay',events=self.log),indent=2))

class BilateralWorkspaceReplay(WorkspaceReplay):
 def __init__(self,checkpoint,recording):
  import joblib
  from .bilateral_stream import read_bilateral_stream,continuous_windows
  from .bilateral_experiment import predict
  self.task='forward_backward';self.checkpoint=Path(checkpoint);self.recording=Path(recording)
  self.artifact=joblib.load(checkpoint)
  name=self.recording.stem
  self.stream=read_bilateral_stream(recording,int(name[1:4]),int(name[5:7]),ROOT/'data/bilateral-cache',self.artifact['channels'])
  x,self.ends,self.labels,*_=continuous_windows(self.stream)
  self.probabilities=predict(self.artifact,x)
  self.engine=ProbabilityReplay(self.probabilities,self.ends)
  from .rest_control import RestGate
  self.engine.gate=RestGate(self.artifact['threshold'])
  self.inference_seconds=0.;self.reset()
 def reset(self):
  self.engine.reset()
  from .rest_control import RestGate
  self.engine.gate=RestGate(self.artifact['threshold'])
  self.index=0;self.log=[];self.running=False

def attach(parent, runtime=None):
 import tkinter as tk
 from tkinter import ttk,filedialog,messagebox
 window=tk.Toplevel(parent);window.title('Recorded human EEG waveforms');window.geometry('850x460')
 box=ttk.LabelFrame(window,text='Real-human EEG workspace • Observe only',padding=8);box.pack(fill='both',expand=True)
 state={'replay':None,'generation':0,'deadline':0.,'finish':0.,'cache':{},'pending':None,'selections':{}};results=queue.Queue();status=tk.StringVar(value='Open a saved CNN and compatible EDF. Hardware adapters unavailable.')
 ttk.Label(box,textvariable=status,wraplength=590).pack(fill='x')
 canvas=tk.Canvas(box,height=150,bg='#101a28',highlightthickness=0);canvas.pack(fill='x')
 def open_recording():
  model=filedialog.askopenfilename(title='Select saved real-EEG CNN',initialdir=ROOT/'artifacts',filetypes=[('PyTorch CNN or exported package weights','*.pt')])
  if not model:return
  if (Path(model).parent/'manifest.json').exists():model=str(Path(model).parent)
  recording=filedialog.askopenfilename(title='Select unilateral imagery EDF (runs 4, 8, 12)',initialdir=ROOT/'data',filetypes=[('EEG recording','*.edf')])
  if not recording:return
  if runtime:runtime.apply_eeg(0)
  state['replay']=None;state['generation']+=1;generation=state['generation'];status.set('Loading and computing predictions in background...')
  def load():
   try:results.put((generation,WorkspaceReplay(model,recording),None))
   except Exception as e:results.put((generation,None,str(e)))
  threading.Thread(target=load,daemon=True).start()
 def play_full():
  r=state['replay']
  if r:
   r.reset();state['finish']=0;state['deadline']=time.monotonic();r.running=True
 def action(name):
  r=state['replay']
  if r is None:return
  if name=='reset':r.reset();canvas.delete('all');status.set('Reset • observe only')
  else:
   r.running=name=='start';state['deadline']=time.monotonic()
  if runtime:runtime.apply_eeg(0)
 def save():
  r=state['replay']
  if r:
   path=filedialog.asksaveasfilename(defaultextension='.json',title='Save EEG observation session')
   if path:r.save(path)
 line=ttk.Frame(box);line.pack(fill='x')
 for label,fn in [('Open model + EEG',open_recording),('Play full recording',play_full),('Pause',lambda:action('pause')),('Reset',lambda:action('reset')),('Save log',save)]:ttk.Button(line,text=label,command=fn).pack(side='left')
 def induce(label,task='turn'):
  r=state['replay']
  if r is None or r.task!=task:
   if r:r.running=False
   if runtime:runtime.apply_eeg(0)
   if task in state['cache']:state['replay']=state['cache'][task];r=state['replay']
   else:
    state['pending']=(label,task);load_task(task);return
  if runtime:runtime.apply_eeg(0,task)
  eligible=[a for a in r.stream['metadata']['annotations'] if a['label']==label and a['end_sample']>320]
  key=(task,label);position=state['selections'].get(key,0);annotation=eligible[position%len(eligible)];state['selections'][key]=position+1
  r.reset()
  while r.index<len(r.ends) and r.ends[r.index]<max(320,annotation['start_sample']):r.step()
  state['finish']=annotation['end_sample'];state['deadline']=time.monotonic();r.running=True
  status.set(f'Chronological trial {position%len(eligible)+1}/{len(eligible)}; model may miss this instruction. Click again for next trial.')
 ttk.Label(box,text='Filtered EEG | microvolts | trailing 2 seconds | prerecorded PhysioNet imagery').pack()
 def draw(r,end):
  canvas.delete('all');channels=r.stream['metadata']['configuration']['channels'];width=max(canvas.winfo_width(),300)
  for j in range(4):
   y=r.stream['electrodes'][j,max(0,end-320):end]*1e6;coords=[]
   for k,v in enumerate(y):coords.extend((70+k*(width-75)/320,22+j*35-float(np.clip(v,-30,30))*.45))
   if len(coords)>=4:canvas.create_line(*coords,fill='#53c7ae')
   canvas.create_text(4,22+j*35,text=channels[j]+' uV',anchor='w',fill='white')
 def tick():
  try:
   while True:
    generation,loaded,error=results.get_nowait()
    if generation==state['generation']:
     state['replay']=loaded
     if loaded:
      state['cache'][loaded.task]=loaded;draw(loaded,320)
      pending=state['pending'];state['pending']=None
      if pending:induce(*pending)
     status.set('Load failed: '+error if error else f'{loaded.checkpoint.name} | 64 channels, 160 Hz | pretrained recording replay | total batch inference {loaded.inference_seconds:.3f}s')
  except queue.Empty:pass
  r=state['replay']
  if r and r.running and time.monotonic() >= state['deadline']:
   try:
    if r.index>=len(r.ends) or (state['finish'] and r.ends[r.index]>=state['finish']):raise StopIteration
    state['deadline']+=.1
    if time.monotonic()-state['deadline']>.25:raise RuntimeError('Replay lag exceeded 250 ms; stopped')
    t=time.perf_counter();row=r.step();
    if runtime:runtime.apply_eeg(row['command'],r.task,row['probabilities'])
    end=row['end_sample'];p=row['probabilities'];names=['rest','both hands -> backward','both feet -> forward'] if r.task=='forward_backward' else ['rest','left','right']
    status.set(f"{end/160:.1f}s | instruction: {names[row['dataset_instruction']]} | prediction: {names[row['prediction']]} | proposed: {row['command']} | EEG command sent to robot (emergency stop overrides)\nProbabilities: {np.round(p,3)} (uncalibrated) • processing {(time.perf_counter()-t)*1000:.1f}ms")
    if row['command']==0 and row['dataset_instruction']!=0:status.set(status.get()+' | MISSED INTENTION: decoder/gate emitted STOP')
    draw(r,end)
   except StopIteration:
    r.running=False
    if runtime:runtime.apply_eeg(0)
    status.set('Recording complete - playback safety STOP')
   except Exception as e:
    r.running=False
    if runtime:runtime.apply_eeg(0)
    status.set('Stopped: '+str(e))
  box.after(15,tick)
 state['induce']=induce
 state['pause']=lambda:action('pause')
 state['cancel']=lambda:cancel()
 def cancel():
  state['generation']+=1;state['pending']=None
  action('pause')
 def load_task(task="turn"):
  if runtime:runtime.apply_eeg(0)
  state['generation']+=1;generation=state['generation'];state['replay']=None;status.set('Loading '+task+' EEG...')
  def load():
   try:
    if task=='turn':
     out=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip()
     model=out/'development-2-one_run-cnn-101.pt'
     recording=next((ROOT/'data/physionet').rglob('S002R12.edf'))
     results.put((generation,WorkspaceReplay(model,recording),None));return
    out=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip()
    rows=json.loads((out/'results.json').read_text());row=next(r for r in rows if r['subject']==2 and r['kind']=='cnn' and r['montage']=='full' and r['seed']==101)
    paths=list((ROOT/'data/physionet').rglob('S002R14.edf'))
    results.put((generation,BilateralWorkspaceReplay(out/row['checkpoint'],paths[0]),None))
   except Exception as e:results.put((generation,None,str(e)))
  threading.Thread(target=load,daemon=True).start()
 ttk.Button(parent,text='Show EEG graph',command=lambda:(window.deiconify(),window.lift())).pack()
 window.geometry('850x460+20+550')
 window.after(300,load_task)
 window.protocol('WM_DELETE_WINDOW',lambda:(action('pause'),window.withdraw()))
 tick();return state
