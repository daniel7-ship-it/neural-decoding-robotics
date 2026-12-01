"""Replay complete held-out EEG predictions, without robot actuation."""
import tkinter as tk,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def main():
 out=ROOT/(ROOT/'artifacts/bilateral-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());root=tk.Tk();root.title('Recorded human EEG predictions');root.geometry('780x380');text=tk.StringVar();tk.Label(root,text='Prerecorded human EEG — predictions only; robot actuation disabled',font=('Arial',14)).pack();tk.Label(root,text='Backward locomotion has not passed verification. Labels never command movement.').pack();options=[r['checkpoint'] for r in rows];choice=tk.StringVar(value=options[0]);state={'start':time.monotonic(),'paused':False,'trace':None}
 def reset(*_):
  row=next(r for r in rows if r['checkpoint']==choice.get());state['trace']=dict(np.load(out/row['trace']));state['start']=time.monotonic();state['paused']=False
 tk.OptionMenu(root,choice,*options,command=reset).pack();tk.Label(root,textvariable=text,font=('Arial',16),justify='left').pack(pady=20)
 def stop():state['paused']=True;text.set('Stopped — issued command: STOP')
 tk.Button(root,text='Stop',command=stop).pack();tk.Button(root,text='Reset recording',command=reset).pack();reset()
 def update():
  if not state['paused']:
   d=state['trace'];elapsed=time.monotonic()-state['start']+2.;i=np.searchsorted(d['ends']/160,elapsed,side='right')-1
   if elapsed >= (d['ends'][-1]+16)/160:state['paused']=True;text.set('Recording complete — issued command: STOP')
   else:
    i=max(0,i);names=['rest','both hands','both feet'];commands=['stop','backward','forward'];p=d['probabilities'][i];label=int(d['labels'][i]);pred=int(p.argmax());cmd=int(d['commands'][i]);text.set(f'Time: {elapsed:.1f}s\nRecorded instruction: {names[label]}\nPrediction: {names[pred]}   probabilities: {p.round(3)}\nDecoded command: {commands[cmd]}\nApplied velocity: 0 (disabled)   prediction error: {pred!=label}')
  root.after(50,update)
 update();root.mainloop()
if __name__=='__main__':main()
