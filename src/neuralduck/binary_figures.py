"""Render participant-level saved results without fitting models."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('verification');a=p.parse_args();v=Path(a.verification);rows=json.loads((v/'paired.json').read_text());rows=[r for r in rows if r['phase']=='evaluation'];(v/'figure-inputs.json').write_text(json.dumps(rows,indent=2));methods=['reference','binary_cnn','binary_lda'];names=['Original','Binary CNN','Binary statistical'];colors=['#2563eb','#d97706','#9333ea']
 def values(m,k):return np.array([r['value'] for r in rows if r['method']==m and r['metric']==k])*100
 fig,ax=plt.subplots(figsize=(8,5))
 for m,n,c in zip(methods,names,colors):
  x=values(m,'rest_command_occupancy');y=values(m,'timely_movement_fraction');ax.scatter(x,y,color=c,alpha=.5,label=n+' participants');ax.scatter(x.mean(),y.mean(),marker='X',s=170,color=c,edgecolors='black',label=n+' mean')
 ax.set(xlabel='Rest time with movement commands (%) — lower is better',ylabel='Timely movement (%) — higher is better',title='Movement/rest tradeoff • five development participants');ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(v/'movement-rest.png',dpi=160);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,k,title in zip(axes,['timely_movement_fraction','rest_command_occupancy'],['Timely movement: positive is better','Rest command occupancy: negative is better']):
  for i,m in enumerate(methods[1:]):
   vals=[r['difference']*100 for r in rows if r['method']==m and r['metric']==k];ax.bar(np.arange(5)+(i-.5)*.34,vals,width=.34,label=names[i+1],color=colors[i+1])
  ax.axhline(0,color='black',lw=.8);ax.set(xticks=range(5),xticklabels=range(2,7),xlabel='Participant',ylabel='Change from original (percentage points)',title=title);ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(v/'participant-changes.png',dpi=160);plt.close(fig)
if __name__=='__main__':main()
