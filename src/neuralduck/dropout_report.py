import json,html
import numpy as np
from .human_eeg_benchmark import ROOT

def main():
 out=ROOT/(ROOT/'artifacts/dropout-current.txt').read_text().strip();rows=json.loads((out/'results.json').read_text());base=json.loads((out/'baseline.json').read_text());groups={'candidate':rows,'cnn':[r for r in base if r['kind']=='cnn'],'lda':[r for r in base if r['kind']=='lda']};summary={}
 for key,rs in groups.items():
  summary[key]={m:float(np.mean([r['gates']['0.5']['command'][m] for r in rs])) for m in ['timely_movement_fraction','rest_command_occupancy','established_new_rest_events_per_minute']}
  summary[key]['balanced_accuracy']=float(np.mean([r['gates']['0.5']['classification']['balanced_accuracy'] for r in rs]));summary[key]['raw_accuracy']=float(np.mean([r['raw']['balanced_accuracy'] for r in rs]))
 delta=np.array([np.mean([r['gates']['0.5']['classification']['balanced_accuracy'] for r in rows if r['subject']==s])-np.mean([r['gates']['0.5']['classification']['balanced_accuracy'] for r in groups['cnn'] if r['subject']==s]) for s in range(2,7)])
 summary['paired']=dict(differences=delta.tolist(),mean=float(delta.mean()),ci95=np.quantile(np.random.default_rng(712).choice(delta,(10000,5)).mean(1),[.025,.975]).tolist());summary['go']=bool(delta.mean()>=.05 and summary['candidate']['rest_command_occupancy']<=.05 and summary['candidate']['timely_movement_fraction']>=.7 and summary['candidate']['established_new_rest_events_per_minute']<=1)
 (out/'summary.json').write_text(json.dumps(summary,indent=2))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,ax=plt.subplots();ax.bar(list(groups),[summary[g]['balanced_accuracy'] for g in groups]);ax.set(ylabel='Gated balanced accuracy',ylim=(0,1));fig.tight_layout();fig.savefig(out/'comparison.png')
 (out/'report.html').write_text('<html><body><h1>Dropout development comparison</h1><p>Previously inspected people2–6. All layers trained, fixed40updates. Exploratory; no live control.</p><img src="comparison.png"><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre></body></html>');print(json.dumps(summary))
if __name__=='__main__':main()
