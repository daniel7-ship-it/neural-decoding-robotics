"""Regenerate the bounded covariance experiment report from saved evidence."""

import argparse,html,json

from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

from sklearn.metrics import balanced_accuracy_score



def paired(rows,a,b):

 subjects=sorted({r['subject'] for r in rows});differences=[]

 for s in subjects:

  am=np.mean([r['balanced_accuracy'] for r in rows if r['subject']==s and r['kind']==a]);bm=np.mean([r['balanced_accuracy'] for r in rows if r['subject']==s and r['kind']==b]);differences.append(float(am-bm))

 d=np.array(differences);rng=np.random.default_rng(712);ci=np.quantile(rng.choice(d,(10000,len(d)),replace=True).mean(1),[.025,.975])

 return dict(comparison=[a,b],subjects=subjects,differences=d.tolist(),mean=float(d.mean()),ci95=ci.tolist())

def table(headers,rows):return '<div class="table-wrap"><table><tr>'+''.join('<th>'+html.escape(str(v))+'</th>' for v in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in r)+'</tr>' for r in rows)+'</table></div>'

def main():

 parser=argparse.ArgumentParser();parser.add_argument('experiment');args=parser.parse_args();out=Path(args.experiment);final=json.loads((out/'final-results.json').read_text());dev=json.loads((out/'development-results.json').read_text());lock=json.loads((out/'selection-lock.json').read_text());selected=lock['selected'];subjects=sorted({r['subject'] for r in final});kinds=[selected,'bandpower_lda','time_cnn'];summary={};deltas=[paired(final,selected,b) for b in kinds[1:]]

 for k in kinds:

  rr=[r for r in final if r['kind']==k];summary[k]=dict(mean_balanced_accuracy=float(np.mean([r['balanced_accuracy'] for r in rr])),recall=[float(np.mean([r['classification'][str(c)]['recall'] for r in rr])) for c in [0,1]],participants={str(s):float(np.mean([r['balanced_accuracy'] for r in rr if r['subject']==s])) for s in subjects},seed_results=[dict(subject=r['subject'],seed=r['seed'],balanced_accuracy=r['balanced_accuracy']) for r in rr])

 chosen=summary[selected];acceptance=bool(chosen['mean_balanced_accuracy']>=.65 and min(chosen['recall'])>=.60 and all(p['mean']>=.05 and p['ci95'][0]>0 for p in deltas))

 summary.update(paired=deltas,joint_acceptance=acceptance,scope='within-person cross-run classification; not zero-shot subject transfer',bootstrap='10000 participant resamples seed712; seeds averaged within participant')

 diagnostics=json.loads((out/'final-diagnostics.json').read_text());sanity=json.loads((out/'development-sanity.json').read_text());summary['shuffle_mean']=float(np.mean([r['balanced_accuracy'] for r in sanity]));summary['time_permutation_max_error']=float(max(r['sample_permutation_max_probability_error'] for r in sanity))

 (out/'summary.json').write_text(json.dumps(summary,indent=2))

 fig,axes=plt.subplots(2,2,figsize=(14,10))

 for i,k in enumerate(kinds):

  values=[summary[k]['participants'][str(s)] for s in subjects];axes[0,0].scatter([i]*len(values),values);axes[0,0].plot(i,np.mean(values),'kx')

  axes[0,1].bar(i-.15,summary[k]['recall'][0],width=.28,color='#1f77b4',label='Left' if i==0 else None);axes[0,1].bar(i+.15,summary[k]['recall'][1],width=.28,color='#ff7f0e',label='Right' if i==0 else None)

 for a in axes[0]:a.set(xticks=range(len(kinds)),xticklabels=kinds,ylim=(0,1));a.axhline(.5,color='gray',ls=':')

 axes[0,0].set_title('Fresh participant means; neural seeds averaged');axes[0,1].set_title('Class recall');axes[0,1].legend()

 for i,p in enumerate(deltas):

  axes[1,0].scatter(np.array(p['differences'])*100,[i]*len(subjects));axes[1,0].errorbar(p['mean']*100,i,xerr=[[100*(p['mean']-p['ci95'][0])],[100*(p['ci95'][1]-p['mean'])]],fmt='kx')

 axes[1,0].set(yticks=[0,1],yticklabels=['MDM minus band-power LDA','MDM minus time CNN'],xlabel='Paired difference (percentage points)');axes[1,0].axvline(0,color='gray')

 axes[1,1].bar(list(map(str,subjects)),[next(r['quality_pass'] for r in diagnostics if r['subject']==s and r['run']==12) for s in subjects]);axes[1,1].set(title='Final quality-pass coverage (all trials scored)',xlabel='Participant',ylim=(0,1))

 fig.tight_layout();fig.savefig(out/'final-comparison.png',dpi=140);plt.close(fig)

 fig,axes=plt.subplots(1,2,figsize=(13,4))

 for group,data in [('development',dev),('final',final)]:

  curves=np.array([r['curves'] for r in data if r['kind']=='time_cnn']);axes[0].plot(curves[:,:,0].mean(0),label=group+' training');axes[0].plot(curves[:,:,1].mean(0),ls='--',label=group+' validation')

 axes[0].set(title='Fixed CNN loss: descriptive averages',xlabel='Update',ylabel='Cross entropy');axes[0].legend()

 axes[1].hist([r['balanced_accuracy'] for r in sanity],bins=np.linspace(0,1,11),label='25 development label shuffles');axes[1].axvline(.5,color='gray',ls=':');axes[1].set(title='Selected covariance negative control',xlabel='Balanced accuracy',ylabel='Fits');axes[1].legend();fig.tight_layout();fig.savefig(out/'diagnostics.png',dpi=140);plt.close(fig)

 stratified=[]

 for r in final:

  labels=np.array(r['labels']);p=np.argmax(r['probabilities'],axis=1);good=np.array(r['quality'])

  for name,mask in [('quality_pass',good),('quality_fail',~good)]:

   stratified.append(dict(subject=r['subject'],kind=r['kind'],seed=r['seed'],stratum=name,trials=int(mask.sum()),class_counts=np.bincount(labels[mask],minlength=2).tolist(),balanced_accuracy=float(balanced_accuracy_score(labels[mask],p[mask])) if len(np.unique(labels[mask]))==2 else None))

 (out/'quality-stratified.json').write_text(json.dumps(stratified,indent=2))

 posthoc=json.loads((out/'posthoc-audit.json').read_text()) if (out/'posthoc-audit.json').exists() else []

 verified=json.loads((out/'independent-verification.json').read_text()) if (out/'independent-verification.json').exists() else []

 sections=['<h1>Open-source covariance decoder experiment</h1><p class="lead">Locked fresh-participant evaluation: '+('joint improvement criteria passed.' if acceptance else 'joint improvement criteria did not pass.')+'</p><p>This tests a learned statistical EEG classifier, not an improved neural-network checkpoint. It classifies two imagined-fist task labels. It does not establish rest detection, live control, brain mapping, or a new brain upload capability.</p><nav><a href="#results">Results</a> · <a href="#diagnostics">Diagnostics</a> · <a href="#sources">Open-source methods</a> · <a href="#evidence">Evidence</a></nav>',

 '<h2 id="results">Matched final results</h2><p>Development participants2–6: run4 training/run8 validation/run12 exploratory evaluation. Validation selected '+html.escape(selected)+' before fresh subjects23–27 were downloaded. Every final person supplies their own training run4 and validation run8; run12 is held out. This is within-person cross-run generalization across new people, not subject-independent transfer or across-day validation. Same64 channels, causal8–30Hz preprocessing,2-second windows starting1second after cue, same15-trial training budget for all methods.</p>',table(['Decoder','Mean balanced accuracy','Left recall','Right recall'],[[k,f'{summary[k]["mean_balanced_accuracy"]:.2%}',*[f'{r:.2%}' for r in summary[k]['recall']]] for k in kinds]),table(['Participant',*kinds],[[s,*[f'{summary[k]["participants"][str(s)]:.2%}' for k in kinds]] for s in subjects]),'<img src="final-comparison.png" alt="Matched final accuracy, recall, paired differences and quality">',table(['Comparison','Mean gain (pp)','95% participant bootstrap (pp)','Individual gains (pp)'],[[' minus '.join(p['comparison']),f'{100*p["mean"]:+.2f}',f'[{100*p["ci95"][0]:+.2f}, {100*p["ci95"][1]:+.2f}]',', '.join(f'{s}: {d*100:+.2f}' for s,d in zip(p['subjects'],p['differences']))] for p in deltas]),

 '<p>Acceptance required mean accuracy≥65%, both recalls≥60%, gain≥5percentage points and a positive paired95% lower bound versus both baselines. Seeds101/202/303 are averaged within each person before uncertainty. Five people give unstable intervals; these results need larger independent replication. No people/trials were removed after evaluation. Final data were not used to change settings.</p>',

 '<h2 id="diagnostics">Sanity checks and confounds</h2><img src="diagnostics.png" alt="CNN losses and shuffled-label covariance control"><p>Development covariance label-shuffle mean: '+f'{summary["shuffle_mean"]:.2%}'+'. Five fixed label permutations per development person are descriptive negative controls, not a formal permutation test. Shared time-sample permutation preserves covariance: maximum probability error '+f'{summary["time_permutation_max_error"]:.3g}'+'. This verifies the representation; it does not rule out physiological or cue artifacts.</p><p>Average referencing creates a deficient covariance rank. Ledoit–Wolf shrinkage gives positive eigenvalues for the tested windows. All quality flags remain visible and all flagged trials are scored. The original amplitude/flatness policy can flag an entire trial when any channel fails, so low coverage is not proof that every flagged trial is unusable. Class-correlated power can reflect genuine task activity or nuisance signals; eye/muscle activity and cue-locked effects are not excluded by these tests.</p>',table(['Participant','Run','Quality pass','First-window sample rank','Smallest shrinkage eigenvalue (microvolt squared)','Common-mode residual ratio','Label/logpower correlation'],[[r['subject'],r['run'],f'{r["quality_pass"]:.0%}',r['sample_covariance_rank'],f'{r["shrinkage_min_eigenvalue"]:.3g}',f'{r["reference_common_mode_ratio"]:.3g}',f'{r["label_logpower_correlation"]:+.2f}'] for r in diagnostics]),

 '<h3>Posthoc failure diagnosis</h3><p>The selected MDM produced a single class for four of five final participants. The run-shift ratio below compares the unlabeled run12-versus-run4 mean covariance difference to the separation between the two learned class centroids. Large ratios are consistent with recording changes dominating class separation; this is a descriptive posthoc audit, not a causal finding or decoder update.</p>'+table(['Participant','Predicted left/right','Dominant class fraction','Run-shift / class separation'],[[r['subject'],r['predicted_counts'],f'{r["dominant_class_fraction"]:.0%}',f'{r["mean_covariance_run_shift_to_class_centroid_separation"]:.2f}'] for r in posthoc]),

 '<h2 id="sources">Borrowed open-source tools and relevance</h2><p>Existing MNE/scipy preprocessing remains unchanged. New pyRiemann0.12 supplies Ledoit–Wolf covariance estimation, Riemannian class means/distances and tangent-space mapping; classifiers use installed library APIs, not copied source. scikit-learn supplies shrinkage LDA and logistic regression. MNE, pyRiemann and scikit-learn are BSD-3-Clause; installed license texts are preserved in licenses/. New dependencies are only pyRiemann and two small array-api helper packages; NumPy/Torch/MNE were not upgraded.</p><ul><li><a href="https://pyriemann.readthedocs.io/en/latest/auto_examples/biosignal-mi/plot_single.html">Official pyRiemann motor-imagery example</a></li><li><a href="https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.classification.MDM.html">Official minimum-distance classifier documentation</a></li><li><a href="https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html">Official MNE motor-imagery decoding example</a></li><li><a href="https://github.com/Interintel/ConnectomeEngine">ConnectomeEngine reviewed separately</a>: forward C.elegans threshold-accumulator simulation, not an EEG inverse decoder or qualified teacher. UDP communication alone provides no scaling evidence. No code imported; no root license was visible in the inspected listing.</li></ul>',

 '<h2 id="evidence">Saved evidence and reproduction</h2><p>Independent checkpoint reload verification: '+str(len(verified))+' configurations, maximum probability error '+str(max([r['max_error'] for r in verified],default=None))+'. All historical experiments remain untouched. Probability outputs are uncalibrated scores; they are not validated confidence estimates. Final covariance model is not promoted to the live duck automatically.</p><p>CPU inference times include feature extraction and, for the CNN convenience loader, model construction/weight loading; they are offline batch durations, not live acquisition latency.</p><details><summary>Every final model: seed, class counts, timing and reload</summary>'+table(['Person','Model','Seed','Predicted left/right','Inference batch ms','Reload max error'],[[r['subject'],r['kind'],r['seed'],r['predicted_counts'],f'{r["inference_batch_median_seconds"]*1000:.3f}',r['reload_max_probability_error']] for r in final])+'</details><p><a href="protocol.json">Protocol</a> · <a href="selection-lock.json">Pre-final selection lock</a> · <a href="summary.json">Summary and paired results</a> · <a href="final-results.json">All predictions/class metrics/curves</a> · <a href="final-manifest.json">Dataset/trial manifest</a> · <a href="independent-verification.json">Independent reload verification</a> · <a href="quality-stratified.json">Exploratory quality strata</a> · <a href="connectome-review.json">Connectome source audit</a>  ·  <a href="posthoc-audit.json">Posthoc drift audit</a>  ·  <a href="signal-diversity-audit.json">Existing annotation inventory</a> · <a href="ui-check.json">UI verification scope</a></p><p>Regenerate without training: python -m neuralduck.covariance_report EXPERIMENT_FOLDER. Verify without fitting: python -m neuralduck.covariance_experiment EXPERIMENT_FOLDER verify. Browser QA covered the report overview and tables. Navigation, expandable sections, and downloads remain unverified. Training phases refuse an already-started final run; preserve artifacts and use a newly reviewed protocol for future research.</p>']

 style='body{font:16px system-ui;max-width:1200px;margin:32px auto;padding:0 20px;background:#f7f9fc;color:#172f43}h1,h2{color:#164f70}.lead,nav{background:#e0edf6;padding:16px}.table-wrap{max-width:100%;overflow:auto;margin:15px 0}table{border-collapse:collapse;background:white}td,th{border:1px solid #ccd4dc;padding:10px;text-align:left;font-size:14px}img{max-width:100%;margin:20px 0}a{color:#075b91}details{margin:20px 0}'

 (out/'report.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Covariance EEG experiment</title><style>'+style+'</style><body>'+''.join(sections)+'</body></html>',encoding='utf-8');print(json.dumps(summary,indent=2))

if __name__=='__main__':main()

