"""Saved-prediction development diagnostics; no training or threshold promotion."""
import json
import numpy as np
from sklearn.metrics import balanced_accuracy_score,average_precision_score
from .human_eeg_benchmark import ROOT
from .rest_control import gate_trace,summarize_commands

def decompose(p,y,commands):
 movement=p[:,1:].sum(1);truth=y!=0;raw=p.argmax(1);correct=(raw==y)&truth;wrong=(raw!=y)&(raw!=0)
 entropy=-np.sum(p*np.log(p.clip(1e-12)),axis=1)
 confidence=p.max(1);ece=0.
 bins=np.minimum((confidence*10).astype(int),9)
 for index in range(10):
  mask=bins==index
  if mask.any():ece+=mask.mean()*abs((raw[mask]==y[mask]).mean()-confidence[mask].mean())
 return dict(movement_balanced_accuracy=float(balanced_accuracy_score(truth,movement>=.5)),movement_average_precision=float(average_precision_score(truth,movement)),left_right_conditioned_accuracy=float(balanced_accuracy_score(y[truth],p[truth,1:].argmax(1)+1)),entropy=float(entropy.mean()),mean_max_probability=float(confidence.mean()),ece=float(ece),correct_raw_movement_count=int(correct.sum()),correct_raw_suppressed_count=int((correct&(commands==0)).sum()),wrong_raw_movement_count=int(wrong.sum()),wrong_raw_survives_count=int((wrong&(commands==raw)).sum()))
def main():
 out=ROOT/(ROOT/'artifacts/dropout-current.txt').read_text().strip();base=ROOT/(ROOT/'artifacts/human-rest-current.txt').read_text().strip();report=out/'decomposition';report.mkdir(exist_ok=True);rows=[];curves=[]
 candidates=json.loads((out/'results.json').read_text());baselines=json.loads((out/'baseline.json').read_text());manifest=json.loads((out/'manifest.json').read_text())
 (report/'protocol.json').write_text(json.dumps(dict(scope='retrospective development only',thresholds=[.35,.5,.65,.8],transition_bins_seconds=[0,.5,1,2,3,5],no_selection=True)))
 for group,rs in [('dropout',candidates),('baseline',baselines)]:
  for r in rs:
   source=out/f"{r['subject']}-{r['seed']}.npz" if group=='dropout' else base/r['trace'];m=next(m for m in manifest if m['subject']==r['subject'] and m['run']==12)
   with np.load(source) as d:
    p,y,ends,stable=d['probabilities'],d['labels'],d['ends'],d['stable'];commands=gate_trace(p,ends,.5);np.testing.assert_array_equal(commands,d['commands_0.5'])
    assert summarize_commands(m['annotations'],ends,commands,m['evaluation_end_sample'])==r['gates']['0.5']['command']
    for scope,mask in [('all',np.ones(len(y),dtype=bool)),('stable',stable),('transition',~stable)]:rows.append(dict(group=group,kind=r.get('kind','cnn'),subject=r['subject'],seed=r['seed'],scope=scope,**decompose(p[mask],y[mask],commands[mask])))
    for threshold in [.35,.5,.65,.8]:curves.append(dict(group=group,kind=r.get('kind','cnn'),subject=r['subject'],seed=r['seed'],threshold=threshold,**summarize_commands(m['annotations'],ends,gate_trace(p,ends,threshold),m['evaluation_end_sample'])))
 (report/'metrics.json').write_text(json.dumps(rows,indent=2));(report/'thresholds.json').write_text(json.dumps(curves,indent=2));summary={}
 for group,kind in [('dropout','cnn'),('baseline','cnn'),('baseline','lda')]:
  for scope in ['all','stable','transition']:
   rs=[r for r in rows if r['group']==group and r['kind']==kind and r['scope']==scope];summary[f'{group}-{kind}-{scope}']={k:float(np.mean([r[k] for r in rs])) for k in ['movement_balanced_accuracy','movement_average_precision','left_right_conditioned_accuracy','entropy','mean_max_probability','ece']}
 (report/'summary.json').write_text(json.dumps(summary,indent=2));render(report,summary,curves);print(json.dumps(summary))
def render(report,summary,curves):
 import html
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4))
 for group,kind in [('dropout','cnn'),('baseline','cnn'),('baseline','lda')]:
  selected=[r for r in curves if r['group']==group and r['kind']==kind];xs=[];ys=[];zs=[]
  for threshold in [.35,.5,.65,.8]:
   rs=[r for r in selected if r['threshold']==threshold];xs.append(float(np.mean([r['rest_command_occupancy'] for r in rs])));ys.append(float(np.mean([r['timely_movement_fraction'] for r in rs])));zs.append(float(np.mean([r['established_new_rest_events_per_minute'] for r in rs])))
  axes[0].plot(xs,ys,'o-',label=group+' '+kind);axes[1].plot(zs,ys,'o-',label=group+' '+kind)
 axes[0].set(xlabel='Rest-command occupancy',ylabel='Timely movement fraction');axes[1].set(xlabel='New established-rest events/min',ylabel='Timely movement fraction');axes[0].legend();fig.tight_layout();fig.savefig(report/'tradeoffs.png',dpi=140);plt.close(fig)
 text='<h1>Recognition, confidence and commands</h1><p>Retrospective development diagnosis; no model training or threshold promotion. Movement probability is P(left)+P(right). Left/right scores condition on annotated movement and are not deployable control. Instructions are dataset labels, not private thoughts.</p><img style="max-width:100%" src="tradeoffs.png"><p>Each line contains thresholds .35/.50/.65/.80; seed means and then participant means. All participants have equal seed counts. Short rest blocks do not demonstrate long idle reliability.</p><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre><p>Dropout reduces confidence markedly while discrimination remains weak. Calibration alone cannot create missing class information. Next proposed training experiment: compact spatial-temporal EEG representation with matched baseline and separate development selection; not executed.</p><p>Outstanding: complete transition-by-direction plots, training-versus-evaluation binary analysis, artifact provenance audit and report interaction QA.</p>'
 (report/'report.html').write_text('<!doctype html><html><meta charset="utf-8"><body>'+text+'</body></html>',encoding='utf-8')
if __name__=='__main__':main()
