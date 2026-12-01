"""Generate figures from saved transition-training outputs only."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from . import human_rest_experiment as h

def main():
 out=h.ROOT/(h.ROOT/'artifacts/transition-training-current.txt').read_text().strip();s=json.loads((out/'summary.json').read_text());fig,axes=plt.subplots(1,4,figsize=(14,4))
 for ax,key in zip(axes,['ba','timely','rest','stop']):
  ax.bar(['Pure','Mixed'],[s['means'][a][key]*100 for a in ['pure','mixed']],color=['#407cb8','#ce8644']);ax.set_title(dict(ba='Gated balanced accuracy',timely='Timely movement',rest='Rest movement occupancy',stop='Sustained stopping')[key]);ax.set_ylim(0,100);ax.set_ylabel('%')
 fig.suptitle('Matched real EEG development experiment: candidate not accepted');fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
 rows=json.loads((out/'results.json').read_text());fig,axes=plt.subplots(1,5,figsize=(15,3))
 for ax,subject in zip(axes,[2,3,4,5,6]):
  for row in rows:
   if row['subject']==subject:ax.plot(row['training_loss'],label=f"{row['arm']} {row['seed']}")
  ax.set_title(f'Participant{subject}');ax.set_xlabel('update');ax.set_ylabel('training loss')
 axes[-1].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'training-curves.png',dpi=150);plt.close(fig)
 print(out/'comparison.png')
if __name__=='__main__':main()
