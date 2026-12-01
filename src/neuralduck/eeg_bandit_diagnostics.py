"""Read-only reconstruction of the sealed reward experiment's rejected proposals."""
import copy,datetime,hashlib,json,uuid
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .eeg_bandit import ROOT,SUBJECTS,SEEDS,REWARDS,base_directory,training_data,head_from,policy_summary,admissible,sources_for_person
from .human_rest_experiment import load_artifact,sha,write_json

def vector(head):return torch.cat([p.detach().flatten() for p in head.parameters()])

def replay(artifact,features,labels,method,seed):
 torch.manual_seed(seed+1000);head=head_from(artifact);reference,initial=policy_summary(head,features,labels);reference=reference.detach();opt=torch.optim.Adam(head.parameters(),lr=.003);weights=(len(labels)/(3*torch.bincount(labels,minlength=3))).float();baseline=0.;rows=[];prior_proposal=None
 for step in range(100):
  before=copy.deepcopy(head.state_dict());opt_before=copy.deepcopy(opt.state_dict());before_vector=vector(head);opt.zero_grad();logits=head(features);logp=logits.log_softmax(1);p=logp.exp();kl=(p*(logp-reference.clamp_min(1e-9).log())).sum(1).mean();entropy=-(p*logp).sum(1).mean()
  if method=='bandit':
   actions=torch.multinomial(p.detach(),1).squeeze(1);reward=REWARDS[labels,actions];weighted=reward*weights[labels];advantage=weighted-baseline;objective=-(logp.gather(1,actions[:,None]).squeeze(1)*advantage.detach()).mean();baseline=.9*baseline+.1*float(weighted.mean())
  else:objective=nn.functional.cross_entropy(logits,labels,weight=weights)
  loss=objective+.05*kl-.01*entropy;loss.backward();gradient_norm=float(nn.utils.clip_grad_norm_(head.parameters(),1.));opt.step();candidate,m=policy_summary(head,features,labels);candidate_kl=float((candidate*(candidate.clamp_min(1e-9).log()-reference.clamp_min(1e-9).log())).sum(1).mean());v=vector(head);proposal=hashlib.sha256(v.numpy().tobytes()).hexdigest();reasons=[]
  if candidate_kl>.10:reasons.append('KL')
  if m['recall'][0]<initial['recall'][0]-.02:reasons.append('rest_recall')
  for c in [1,2]:
   if m['recall'][c]<initial['recall'][c]-.10:reasons.append('left_recall' if c==1 else 'right_recall')
  accepted=admissible(initial,m,candidate_kl)
  rows.append(dict(step=step,accepted=accepted,reasons=reasons,gradient_norm_before_clip=gradient_norm,proposal_step_norm=float(torch.linalg.vector_norm(v-before_vector)),proposal_hash=proposal,identical_to_previous_proposal=proposal==prior_proposal,kl=candidate_kl,candidate_recall=m['recall'],initial_recall=initial['recall'],loss=float(loss.detach())))
  prior_proposal=proposal
  if not accepted:head.load_state_dict(before);opt.load_state_dict(opt_before)
 return head,rows

def probability_diagnostics(labels,p):
 predicted=p.argmax(1);scores=p.max(1);correct=predicted==labels;bins=[];ece=0.
 for lower in np.arange(0,1,.1):
  m=(scores>=lower)&(scores<lower+.1 if lower<.9 else scores<=1)
  if m.any():
   accuracy=float(correct[m].mean());score=float(scores[m].mean());ece+=m.mean()*abs(accuracy-score);bins.append(dict(lower=float(lower),n=int(m.sum()),accuracy=accuracy,mean_score=score))
 brier=float(np.square(p-np.eye(3)[labels]).sum(1).mean())
 return dict(n=len(labels),accuracy=float(correct.mean()),brier=brier,ece10=float(ece),bins=bins,class_mean_probability=[p[labels==c].mean(0).tolist() if np.any(labels==c) else None for c in range(3)])

def main():
 torch.set_num_threads(2)
 with threadpool_limits(limits=2):
  old=ROOT/(ROOT/'artifacts/eeg-bandit-current.txt').read_text().strip();out=ROOT/'artifacts/eeg-bandit-correction'/uuid.uuid4().hex;out.mkdir(parents=True);(ROOT/'artifacts/eeg-bandit-correction-current.txt').write_text(str(out.relative_to(ROOT)))
  write_json(out/'diagnostic-protocol.json',dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),old_experiment=str(old.relative_to(ROOT)),scope='Exact sealed recipe replay, no new scientific models or evaluation cohort',source_hash=sha(__file__),base_manifest_hash=sha(old/'artifact-manifest.json'),subjects=SUBJECTS,seeds=SEEDS,outputs='Per-step reasons, gradients, Adam step norm and repeated proposals; exact old final head equality; development calibration/transition analysis. Cached training-only features for correction, no evaluation features.'))
  all_rows=[];probability=[]
  for person in SUBJECTS:
   stream=sources_for_person(base_directory(),person,[12])[0]
   for seed in SEEDS:
    original=load_artifact(old/f'development-{person}-frozen-{seed}.pt');features,labels,boundaries=training_data(base_directory(),person,original);cache=out/f'training-features-{person}-{seed}.pt';torch.save(dict(features=features,labels=labels,boundaries=boundaries,base_checkpoint=str((old/f'development-{person}-frozen-{seed}.pt').relative_to(ROOT)),base_sha256=sha(old/f'development-{person}-frozen-{seed}.pt')),cache)
    for method in ['supervised','bandit']:
     head,steps=replay(original,features,labels,method,seed);saved=head_from(load_artifact(old/f'development-{person}-{method}-{seed}.pt'))
     if any(not torch.equal(a,b) for a,b in zip(head.parameters(),saved.parameters())):raise AssertionError('Diagnostic replay does not reproduce original head')
     all_rows.append(dict(subject=person,seed=seed,method=method,exact_original_head=True,steps=steps,feature_cache=cache.name,feature_cache_hash=sha(cache)));write_json(out/'proposal-diagnostics.json',all_rows)
    trace=np.load(old/f'development-{person}-frozen-{seed}-trace.npz');ends=trace['ends'];y=trace['labels'];p=trace['probabilities'];stable=trace['stable'];bins=[]
    for lower,upper in [(0.,.5),(.5,1.),(1.,1.5),(1.5,2.),(2.,3.),(3.,5.)]:
     mask=np.zeros(len(ends),dtype=bool)
     for a in stream['metadata']['annotations']:
      age=(ends-a['start_sample'])/160;mask|=(ends>=a['start_sample'])&(ends<a['end_sample'])&(age>=lower)&(age<upper)
     bins.append(dict(age_from_instruction_seconds=[lower,upper],**probability_diagnostics(y[mask],p[mask])))
    probability.append(dict(subject=person,seed=seed,all=probability_diagnostics(y,p),pure=probability_diagnostics(y[stable],p[stable]),transition=probability_diagnostics(y[~stable],p[~stable]),by_instruction_age=bins));write_json(out/'probability-diagnostics.json',probability)
    print('Diagnosed',person,seed,flush=True)
  summary={}
  for method in ['supervised','bandit']:
   steps=[s for r in all_rows if r['method']==method for s in r['steps']];summary[method]=dict(attempts=len(steps),accepted=sum(s['accepted'] for s in steps),reject_reasons={k:sum(k in s['reasons'] for s in steps) for k in ['KL','rest_recall','left_recall','right_recall']},consecutive_identical_proposals=sum(s['identical_to_previous_proposal'] for s in steps),gradient_norm_median=float(np.median([s['gradient_norm_before_clip'] for s in steps])),step_norm_median=float(np.median([s['proposal_step_norm'] for s in steps])),proposed_kl_median=float(np.median([s['kl'] for s in steps])))
  write_json(out/'diagnostic-summary.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
