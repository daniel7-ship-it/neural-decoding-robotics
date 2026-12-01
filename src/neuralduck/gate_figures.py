"""Render saved gate-development evidence without fitting or selection."""
import json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/probability-gate-current.txt').read_text().strip();lock=json.loads((out/'gate-lock.json').read_text());fig,axes=plt.subplots(1,3,figsize=(12,4))
 for ax,key,title in zip(axes,['movement','rest','stop'],['Timely movement','Rest movement occupancy','Corrected sustained stop']):
  ax.bar(['Original','.65 entry','.80 entry'],[r[key]*100 for r in lock['validation']],color=['#407cb8','#cd9145','#ca6450']);ax.set_title(title);ax.set_ylim(0,100);ax.tick_params(axis='x',rotation=25);ax.set_ylabel('%')
 fig.suptitle('Run8 gate development: neither candidate qualified');fig.tight_layout();fig.savefig(out/'validation-comparison.png',dpi=150);plt.close(fig)
 audit=json.loads((out/'calibration-descriptive.json').read_text());fig,ax=plt.subplots(figsize=(5,4))
 for phase in ['validation','evaluation']:
  group=[r for r in audit if r['phase']==phase];xs=[];ys=[]
  for i in range(5):
   bins=[r['bins'][i] for r in group if r['bins'][i]['n']]
   if not bins:continue
   xs.append(np.average([b['mean_probability'] for b in bins],weights=[b['n'] for b in bins]));ys.append(np.average([b['accuracy'] for b in bins],weights=[b['n'] for b in bins]))
  ax.plot(xs,ys,'o-',label=phase)
 ax.plot([0,1],[0,1],'k--');ax.set(xlabel='Mean predicted maximum probability',ylabel='Observed decision accuracy',xlim=(0,1),ylim=(0,1),title='Descriptive reliability; dependent windows');ax.legend();fig.tight_layout();fig.savefig(out/'reliability.png',dpi=150);print(out)
if __name__=='__main__':main()
