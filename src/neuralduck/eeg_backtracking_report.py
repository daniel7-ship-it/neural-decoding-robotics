"""Saved-artifact-only report for the isolated backtracking correction."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .human_rest_report import table,pct,number
from .eeg_bandit_diagnostics import probability_diagnostics
from .rest_control import class_metrics
ROOT=Path(__file__).resolve().parents[2]

def main():
 out=ROOT/(ROOT/'artifacts/eeg-bandit-correction-current.txt').read_text().strip();protocol=json.loads((out/'protocol.json').read_text());old=ROOT/protocol['old_experiment'];s=json.loads((out/'summary.json').read_text());previous=json.loads((old/'summary.json').read_text());rows=json.loads((out/'results.json').read_text());priorrows=json.loads((old/'results.json').read_text());diagnostic=json.loads((out/'diagnostic-summary.json').read_text());prob=json.loads((out/'probability-diagnostics.json').read_text());verification=json.loads((out/'independent-verification.json').read_text()) if (out/'independent-verification.json').exists() else []
 entries=[('Frozen',previous['groups']['frozen']),('Original supervised',previous['groups']['supervised']),('Backtracked supervised',s['groups']['supervised']),('Original reward',previous['groups']['bandit']),('Backtracked reward',s['groups']['bandit'])];names=[n for n,g in entries];x=np.arange(len(entries));fig,axes=plt.subplots(2,2,figsize=(15,10))
 axes[0,0].bar(x-.16,[g['raw_ba'] for n,g in entries],.3,label='Raw classifier');axes[0,0].bar(x+.16,[g['gated_ba'] for n,g in entries],.3,label='Fixed command gate');axes[0,0].axhline(1/3,color='gray',ls=':');axes[0,0].set(title='Development balanced accuracy',ylim=(0,1));axes[0,0].legend()
 axes[0,1].bar(x-.16,[g['timely_movement_fraction'] for n,g in entries],.3,label='Movement within3s');axes[0,1].bar(x+.16,[g['timely_sustained_stop_fraction'] for n,g in entries],.3,label='Sustained stop within1s');axes[0,1].legend();axes[0,1].set(title='Movement/stopping tradeoff',ylim=(0,1))
 axes[1,0].bar(x,[g['rest_command_occupancy'] for n,g in entries]);axes[1,0].axhline(.05,color='red',ls=':');axes[1,0].set(title='Rest occupied by movement commands',ylim=(0,1))
 axes[1,1].bar(x,[g['pooled_established_rate'] for n,g in entries]);axes[1,1].axhline(1,color='red',ls=':');axes[1,1].set(title='Established-rest new events/minute')
 for ax in axes.flat:ax.set_xticks(x,names,rotation=18,ha='right')
 fig.tight_layout();fig.savefig(out/'comparison.png',dpi=140);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(16,5));reasons=['KL','rest_recall','left_recall','right_recall']
 for i,m in enumerate(['supervised','bandit']):axes[0].bar(np.arange(4)+(i-.5)*.35,[diagnostic[m]['reject_reasons'][k] for k in reasons],.35,label=m)
 axes[0].set_xticks(np.arange(4),['KL','Rest recall','Left recall','Right recall'],rotation=15);axes[0].set(title='Original proposal rejection reasons (can overlap)',ylabel='Attempts');axes[0].legend()
 for method,color in [('supervised','#1f77b4'),('bandit','#a8511f')]:
  oldr=[r for r in priorrows if r['kind']==method];newr=[r for r in rows if r['kind']==method];axes[1].plot([sum(c['accepted'] for c in r['training_curves']) for r in oldr],ls=':',color=color,label='Original '+method);axes[1].plot([r['accepted_updates'] for r in newr],color=color,label='Backtracked '+method)
 axes[1].set(title='Accepted steps per head (100 attempts each)',xlabel='Ordered participant/seed',ylim=(-2,102));axes[1].legend(fontsize=8)
 for method in ['supervised','bandit']:
  scales=[c['selected_scale'] for r in rows if r['kind']==method for c in r['training_curves']];axes[2].plot([str(v) for v in [0]+protocol['scales']],[scales.count(v) for v in [0]+protocol['scales']],marker='o',label=method)
 axes[2].set(title='Selected step fractions, zero means rejected',ylabel='Attempts');axes[2].tick_params(axis='x',rotation=45);axes[2].legend();fig.tight_layout();fig.savefig(out/'diagnostics.png',dpi=140);plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(12,4));ages=['0–0.5','0.5–1','1–1.5','1.5–2','2–3','3–5'];axes[0].plot(ages,[np.mean([r['by_instruction_age'][i]['accuracy'] for r in prob]) for i in range(6)],marker='o');axes[0].set(title='Frozen classifier accuracy by time since instruction',xlabel='Seconds since annotation',ylim=(0,1));axes[0].axhline(1/3,color='gray',ls=':')
 for key,label in [('all','All windows'),('pure','Pure windows'),('transition','Transition windows')]:
  bins=[]
  for lower in np.arange(0,1,.1):
   selected=[b for r in prob for b in r[key]['bins'] if abs(b['lower']-lower)<1e-6]
   if selected:
    count=sum(b['n'] for b in selected);bins.append((sum(b['mean_score']*b['n'] for b in selected)/count,sum(b['accuracy']*b['n'] for b in selected)/count))
  axes[1].plot([b[0] for b in bins],[b[1] for b in bins],marker='o',label=label)
 axes[1].plot([0,1],[0,1],ls=':',color='gray');axes[1].set(title='Descriptive frozen reliability bins',xlabel='Uncalibrated maximum probability',ylabel='Observed correctness',xlim=(0,1),ylim=(0,1));axes[1].legend();fig.tight_layout();fig.savefig(out/'transitions.png',dpi=140);plt.close(fig)
 corrected_probability=[]
 for row in rows:
  trace=np.load(out/row['trace']);parts={}
  for name,mask in [('pure',trace['stable']),('transition',~trace['stable'])]:
   y=trace['labels'][mask];p=trace['probabilities'][mask];parts[name]=dict(classification=class_metrics(y,p.argmax(1)),probability=probability_diagnostics(y,p))
  corrected_probability.append(dict(subject=row['subject'],seed=row['seed'],method=row['kind'],parts=parts))
 (out/'corrected-probability-diagnostics.json').write_text(json.dumps(corrected_probability,indent=2,allow_nan=False),encoding='utf-8')
 probability_rows=[]
 for method in ['frozen','supervised','bandit']:
  for part in ['pure','transition']:
   rr=[r['parts'][part] for r in corrected_probability if r['method']==method];probability_rows.append([method,part,pct(float(np.mean([r['classification']['balanced_accuracy'] for r in rr]))),'/'.join(pct(v) for v in np.mean([r['classification']['recall'] for r in rr],axis=0)),number(float(np.mean([r['probability']['brier'] for r in rr]))),number(float(np.mean([r['probability']['ece10'] for r in rr])))])
 primary=s['paired_vs_frozen']['bandit']['gated_ba'];accepted={m:sum(r['accepted_updates'] for r in rows if r['kind']==m) for m in ['supervised','bandit']}
 content=['<h1>Why reward updates were rejected, and one correction</h1><p class="lead"><strong>'+s['decision']+'</strong>. Development-only comparison on five already-inspected people; no new EEG, confirmation or robot training.</p>',
 '<h2>Diagnosis before correction</h2><p>Every one of the30 original learned heads was reproduced exactly by instrumenting its100 attempted updates. Supervised proposals violated training rest-recall1496 times, with1481 consecutive identical proposals after both weights and Adam state rolled back. Reward proposals violated left recall1377 times and right recall687 times (overlap allowed). Neither method violated the KL bound. Median gradient norms were about2.2 and proposed parameter-step norms about0.021: finite optimization steps crossed discrete recall boundaries.</p><p>For supervised full-batch training, restoring the same weights and Adam moments causes the same next gradient and proposal; repeating it cannot cross the safety check. Reward samples vary, but the large rest penalty pushes movement recall below its bound. This explains rejection without asserting that the safety constraints themselves should be weakened.</p>',
 '<h2>One locked correction</h2><p>Along each original Adam proposal, inspect fixed fractions1,1/2,1/4,1/8,1/16,1/32,1/64,1/128, then use the largest fraction satisfying the unchanged training-only constraints. Every fraction is checked for both methods, even if an earlier one passes. Each learned method gets100 gradient attempts and800 candidate checks per head. Proposed Adam moments are retained for accepted scaled steps; all moments/weights restore if none is feasible. No run12 information chooses a scale.</p><p>Reward matrix, initial heads, recordings,51 trainable parameters, frozen convolutional features/normalization, optimizer, gate and all safety thresholds are unchanged. The protocol was locked after diagnosis and before corrected training. This is contextual-bandit learning from action-independent recorded EEG, not locomotion PPO or a brain responding to robot feedback.</p>',
 '<h2>Matched outcomes</h2><img src="comparison.png" alt="Original and corrected supervised/reward results alongside frozen baseline">',
 table(['Recipe','Raw BA','Gated BA','Rest/left/right recall','Timely movement','Sustained stop','Rest occupancy','New established events/min','Misses /75, seed mean','Responder median/p95 seconds'],[[name,pct(g['raw_ba']),pct(g['gated_ba']),'/'.join(pct(v) for v in g['recall']),pct(g['timely_movement_fraction']),pct(g['timely_sustained_stop_fraction']),pct(g['rest_command_occupancy']),number(g['pooled_established_rate']),number(g['total_missed_movement_episodes']),number(g['descriptive_pooled_responder_delay_median'])+'/'+number(g['descriptive_pooled_responder_delay_p95'])] for name,g in entries]),
 '<p>Corrected reward minus frozen gated balanced accuracy: '+f'{100*primary["mean"]:+.2f}points, participant95% bootstrap interval [{100*primary["ci95"][0]:+.2f},{100*primary["ci95"][1]:+.2f}]. Seeds are averaged within participant; five people yield exploratory uncertainty, not fresh confirmation.</p>',
 table(['Unchanged joint requirement','Passed'],[[k,str(v)] for k,v in s['go']['checks'].items()]),
 '<h2>Did optimization actually proceed?</h2><p>Corrected supervised accepted '+str(accepted['supervised'])+'/1500 steps; corrected reward '+str(accepted['bandit'])+'/1500, compared with4 and25 originally. Attempted gradient and candidate-check budgets match between the corrected learned methods; accepted counts differ and are exposed. Supervised targets provide more information than sampled scalar rewards. Neither evaluation supplies labels/rewards to the policy. Total network size stays27,987; only the51-parameter head may change.</p><img src="diagnostics.png" alt="Rejection reasons, accepted update budgets and selected step fractions">',
 '<h2>Transition and probability diagnosis</h2><img src="transitions.png" alt="Classifier errors after instruction changes and uncalibrated probability reliability">',
 table(['Frozen windows','Brier score (lower better)','10-bin ECE (descriptive)'],[[k,number(float(np.mean([r[k]['brier'] for r in prob]))),number(float(np.mean([r[k]['ece10'] for r in prob])))] for k in ['all','pure','transition']]),
 table(['Corrected phase method','Windows','Raw balanced accuracy','Rest/left/right raw recall','Brier','ECE10'],probability_rows),
 '<p>These diagnostics do not calibrate the probabilities or prove a neural cause. Labels mark instruction times and actual private intention is unknown. A two-second lookback mixes previous/current tasks around transitions. Cue, eye/muscle and recording artifacts remain possible. Accuracy-by-age is descriptive ordinary accuracy, not balanced accuracy; rest and movement composition can vary by age.</p>',
 '<h2>Scientific limits and next decision</h2><p>Same development people2–6, runs4+8 training and run12 frozen evaluation, seeds101/202/303. All people and quality flags retained. Subjects1–35 remain inspected and no fresh cohort is authorized by this phase. Long rest is not available:75 short T0 blocks provide299seconds observed/159seconds established rest, counted once per person. Three-second movement and one-second sustained-stop definitions remain fixed; misses are separate from responder delays. Carryover, early new activations and established-rest activations remain separate in the full metrics.</p><p>Even if backtracking accepts many tiny steps, that alone is not improved decoding. If joint behavior remains poor, further gate/head work is not justified without a representation/data diagnosis. No human policy is installed in the duck, no locomotion weights are changed, and no fresh confirmation occurs automatically.</p>',
 '<h2>Evidence</h2><p>'+str(len(verification))+' corrected-phase models independently verified exactly, including commands/scoring, frozen backbone/normalization and final training constraints. <a href="protocol.json">Protocol</a> · <a href="source-lock.json">Source lock</a> · <a href="diagnostic-summary.json">Reject diagnosis</a> · <a href="proposal-diagnostics.json">Every original proposal</a> · <a href="probability-diagnostics.json">Transition/calibration diagnostics</a> · <a href="summary.json">Paired results</a> · <a href="results.json">Every corrected update/result</a> · <a href="artifact-manifest.json">Manifest</a> · <a href="independent-verification.json">Reload evidence</a></p><p>Open-EEG-Backtracking-Report.cmd regenerates only from saved outputs and prints the path. No desktop browser auto-opens. Browser interaction checks remain pending because the permitted in-app browser was unavailable; static links/launcher and saved figures can be checked directly.</p>']
 style='body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:0 20px;color:#183348;background:#f6f8fc}.lead{padding:16px;background:#e4edf4}.table-wrap{overflow:auto;max-width:100%;margin:20px 0}table{border-collapse:collapse;background:white}td,th{border:1px solid #cbd5df;padding:9px;text-align:left;font-size:14px}img{max-width:100%}a{color:#075b91}'
 (out/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EEG backtracking correction</title><style>'+style+'</style><body>'+''.join(content)+'</body></html>',encoding='utf-8');print(out/'report.html')

if __name__=='__main__':main()
