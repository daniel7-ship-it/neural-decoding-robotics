"""Render saved development results without training."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/rest-weight-development-current.txt').read_text().strip();summary=json.loads((out/'summary.json').read_text());rows=json.loads((out/'results.json').read_text());arms=['reference','rest_weighted','lda'];fields=['gated_ba','rest_occupancy','timely_movement','sustained_stopping']
 fig,axes=plt.subplots(1,4,figsize=(14,4))
 for ax,key in zip(axes,fields):
  ax.bar(arms,[summary['means'][a][key]*100 for a in arms],color=['#477fbd','#bf6e3e','#65a36a']);ax.set_title(key.replace('_',' '));ax.set_ylim(0,100);ax.tick_params(axis='x',rotation=35);ax.set_ylabel('%')
 fig.suptitle('Real EEG development: rest weighting suppresses intended movement too');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
 fig,axes=plt.subplots(1,5,figsize=(15,3))
 for ax,subject in zip(axes,sorted({r['subject'] for r in rows})):
  for row in rows:
   if row['subject']==subject and row['training_loss'] is not None:ax.plot(row['training_loss'],label=f"{row['arm']} {row['seed']}")
  ax.set_title(f'Participant {subject}');ax.set_xlabel('update');ax.set_ylabel('weighted training loss')
 axes[-1].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'training-curves.png',dpi=150);plt.close(fig)
 print(out/'comparison.png')
if __name__=='__main__':main()
