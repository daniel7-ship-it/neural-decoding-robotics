"""One bounded training-only backtracking correction; sealed prior evidence is untouched."""
import argparse,copy,datetime,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .eeg_bandit import ROOT,SUBJECTS,SEEDS,REWARDS,METHODS,base_directory,head_from,policy_summary,admissible,sources_for_person,summarize
from .human_rest_experiment import architecture,load_artifact,evaluate,sha,write_json

SCALES=[1.,.5,.25,.125,.0625,.03125,.015625,.0078125]

def directory():return ROOT/(ROOT/'artifacts/eeg-bandit-correction-current.txt').read_text().strip()

def source_identity():
 return {str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/neuralduck/eeg_bandit_diagnostics.py',ROOT/'src/neuralduck/eeg_bandit.py',ROOT/'src/neuralduck/human_rest_experiment.py',ROOT/'src/neuralduck/eeg_stream.py',ROOT/'src/neuralduck/rest_control.py']}

def candidates(head,before,proposed,features,labels,reference,initial,scales=SCALES):
 """Always inspect every fixed scale; selection is training-only, largest feasible first."""
 checks=[];chosen=None
 for scale in scales:
  head.load_state_dict({k:before[k]+scale*(proposed[k]-before[k]) for k in before});p,metric=policy_summary(head,features,labels);kl=float((p*(p.clamp_min(1e-9).log()-reference.clamp_min(1e-9).log())).sum(1).mean());ok=admissible(initial,metric,kl)
  checks.append(dict(scale=scale,accepted_by_constraints=ok,kl=kl,recall=metric['recall']))
  if chosen is None and ok:chosen=copy.deepcopy(head.state_dict())
 return chosen,checks

def train(artifact,features,labels,method,seed,updates=100):
 if method not in ['bandit','supervised'] or not 1<=updates<=100:raise ValueError('Invalid method or budget')
 if features.shape!=(len(labels),16) or set(labels.tolist())!={0,1,2}:raise ValueError('Invalid training data')
 torch.manual_seed(seed+1000);head=head_from(artifact);reference,initial=policy_summary(head,features,labels);reference=reference.detach();opt=torch.optim.Adam(head.parameters(),lr=.003);weights=(len(labels)/(3*torch.bincount(labels,minlength=3))).float();baseline=0.;curves=[];trajectories=[];started=time.perf_counter()
 for step in range(updates):
  before=copy.deepcopy(head.state_dict());opt_before=copy.deepcopy(opt.state_dict());opt.zero_grad();logits=head(features);logp=logits.log_softmax(1);p=logp.exp();kl=(p*(logp-reference.clamp_min(1e-9).log())).sum(1).mean();entropy=-(p*logp).sum(1).mean()
  if method=='bandit':
   actions=torch.multinomial(p.detach(),1).squeeze(1);reward=REWARDS[labels,actions];weighted=reward*weights[labels];advantage=weighted-baseline;objective=-(logp.gather(1,actions[:,None]).squeeze(1)*advantage.detach()).mean();baseline=.9*baseline+.1*float(weighted.mean());trajectories.append(dict(actions=actions.numpy(),rewards=reward.numpy()))
  else:objective=nn.functional.cross_entropy(logits,labels,weight=weights);reward=None
  loss=objective+.05*kl-.01*entropy;loss.backward();gradient_norm=float(nn.utils.clip_grad_norm_(head.parameters(),1.));opt.step();proposed=copy.deepcopy(head.state_dict());chosen,checks=candidates(head,before,proposed,features,labels,reference,initial)
  if chosen is not None:head.load_state_dict(chosen)
  else:head.load_state_dict(before);opt.load_state_dict(opt_before)
  accepted=[c for c in checks if c['accepted_by_constraints']]
  curves.append(dict(step=step,loss=float(loss.detach()),objective=float(objective.detach()),entropy=float(entropy.detach()),gradient_norm_before_clip=gradient_norm,accepted=chosen is not None,selected_scale=accepted[0]['scale'] if accepted else 0.,candidates=checks,mean_sampled_reward=float(reward.mean()) if reward is not None else None))
 trained=copy.deepcopy(artifact);net=architecture();net.load_state_dict(artifact['weights']);net[-1].load_state_dict(head.state_dict());trained['weights']=net.state_dict();trained.update(correction_method=method,correction_curves=curves,correction_training_seconds=time.perf_counter()-started,trainable_parameters=51,head_changed=any(not torch.equal(a,b) for a,b in zip(head_from(artifact).parameters(),head.parameters())))
 return trained,trajectories

def initialize(out):
 if (out/'protocol.json').exists():raise ValueError('Correction protocol already locked')
 diagnostic=json.loads((out/'diagnostic-summary.json').read_text());old=ROOT/(ROOT/'artifacts/eeg-bandit-current.txt').read_text().strip()
 protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),question='Can training-only backtracking avoid repeated rejected proposals without relaxing safety constraints?',scope='Development-only personalized recorded-EEG contextual bandit; no fresh confirmation or robot integration',old_experiment=str(old.relative_to(ROOT)),diagnostic_summary_hash=sha(out/'diagnostic-summary.json'),diagnostic_evidence_hash=sha(out/'proposal-diagnostics.json'),subjects=SUBJECTS,seeds=SEEDS,training_runs=[4,8],evaluation_run=12,methods=list(METHODS),backbone='Original frozen CNN,16 features, frozen train-only normalization; only51head parameters,27987total',correction='One change only: evaluate8 fixed backtracking fractions of the original Adam proposal and accept largest satisfying unchanged training-only constraints; retain proposed Adam moments if scaled step accepted; restore weights/moments if none',scales=SCALES,gradient_attempts=100,candidate_checks_per_attempt=8,learning_rate=.003,optimizer='Adam, gradient clip1, same full training features and initialheads for both objectives',reward_matrix=REWARDS.tolist(),loss='same original sampled-action REINFORCE versus weighted supervised CE; KL.05,entropy.01,EMA reward baseline.9,train class weights n/(3counts)',constraints='unchanged: mean KL<=.10; train raw rest recall>=initial-.02; each movement recall>=initial-.10',gate='unchanged0.50,2decisions,250ms expiry; no gate search',data='Cached training-only causal continuous2s windows/100ms decisions fromruns4+8, labels supervise rewards/CE only. Run12 labels onlyscore frozenevaluation.',selection='Candidate steps use training metrics only; run12 not used in loss, line search, stopping or checkpoint choice. Final100-attempt weights retained.',budget='15supervised+15bandit heads,100gradient attempts x8checks each; frozen15headcontrols; accepted budgets logged separately; no new data, architecture/reward/filter sweep',acceptance='Same eight joint criteria as original: gain>=5pp positiveparticipantCIlowerbound,each movementrecall>=70%,timely movement>=70%,rest occupancy<=5%,established newrest<=1/min,sustainedstops>=80%,wrongdirection notincreased; alwaysrestfails',uncertainty='Participant bootstrap10000 seed712;3seeds meanwithinperson. Development exploratory, no confirmation.',diagnosis=diagnostic,final_policy='Never automatically download or evaluate freshcohort; root review required after thisphase, even if GO',prior_protocol_hash=sha(old/'protocol.json'))
 write_json(out/'protocol.json',protocol);write_json(out/'source-lock.json',source_identity());write_json(ROOT/'docs/eeg-bandit-backtracking-protocol.json',dict(experiment=str(out.relative_to(ROOT)),**protocol));print('Protocol locked',out)

def run(out):
 if (out/'started.json').exists():raise ValueError('Correction already started; preserve outcomes')
 if source_identity()!=json.loads((out/'source-lock.json').read_text()):raise ValueError('Locked source mismatch')
 protocol=json.loads((out/'protocol.json').read_text());old=ROOT/protocol['old_experiment'];write_json(out/'started.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_hash=sha(out/'protocol.json')));rows=[];manifest=[]
 for person in SUBJECTS:
  evaluation=sources_for_person(base_directory(),person,[12])[0]
  for seed in SEEDS:
   featurefile=out/f'training-features-{person}-{seed}.pt';pack=torch.load(featurefile,weights_only=True);base=ROOT/pack['base_checkpoint']
   if sha(base)!=pack['base_sha256'] or any(b['run'] not in [4,8] for b in pack['boundaries']):raise ValueError('Training cache/base split mismatch')
   artifact=load_artifact(base)
   for method in METHODS:
    trained,trajectories=(copy.deepcopy(artifact),[]) if method=='frozen' else train(artifact,pack['features'],pack['labels'],method,seed)
    trained.update(correction_protocol_hash=sha(out/'protocol.json'),correction_source_hashes=source_identity(),training_feature_cache=featurefile.name,training_feature_cache_hash=sha(featurefile),correction_training_boundaries=pack['boundaries'])
    stem=f'development-{person}-{method}-{seed}';path=out/(stem+'.pt');torch.save(trained,path);result,trace=evaluate(load_artifact(path),evaluation,[.5]);np.savez_compressed(out/(stem+'-trace.npz'),**trace)
    if trajectories:np.savez_compressed(out/(stem+'-training-trajectories.npz'),actions=np.stack([t['actions'] for t in trajectories]),rewards=np.stack([t['rewards'] for t in trajectories]))
    curves=trained.get('correction_curves',[]);row=dict(subject=person,arm='two_runs',kind=method,seed=seed,checkpoint=path.name,checkpoint_hash=sha(path),trace=stem+'-trace.npz',head_changed=trained.get('head_changed',False),training_curves=curves,training_seconds=trained.get('correction_training_seconds',0),attempted_gradient_updates=len(curves),candidate_checks=sum(len(c['candidates']) for c in curves),accepted_updates=sum(c['accepted'] for c in curves),**result);rows.append(row);manifest.append(dict(file=path.name,sha256=sha(path),feature_file=featurefile.name,feature_sha256=sha(featurefile),base_file=str(base.relative_to(ROOT)),base_sha256=sha(base)));write_json(out/'results.json',rows);print(person,seed,method,'rawBA',result['raw']['balanced_accuracy'],'accepted',row['accepted_updates'],flush=True)
 write_json(out/'artifact-manifest.json',dict(protocol_hash=sha(out/'protocol.json'),previous_manifest_hash=sha(old/'artifact-manifest.json'),recordings=json.loads((old/'artifact-manifest.json').read_text())['recordings'],models=manifest));summarize(out)

def verify(out):
 if source_identity()!=json.loads((out/'source-lock.json').read_text()):raise ValueError('Source changed')
 rows=json.loads((out/'results.json').read_text());evidence=[]
 for row in rows:
  path=out/row['checkpoint'];a=load_artifact(path);featurefile=out/a['training_feature_cache'];pack=torch.load(featurefile,weights_only=True);original=load_artifact(ROOT/pack['base_checkpoint'])
  if sha(path)!=row['checkpoint_hash'] or sha(featurefile)!=a['training_feature_cache_hash'] or sha(ROOT/pack['base_checkpoint'])!=pack['base_sha256']:raise ValueError('Artifact hash mismatch')
  if a['correction_protocol_hash']!=sha(out/'protocol.json') or any(b['run'] not in [4,8] for b in a['correction_training_boundaries']):raise ValueError('Protocol/training split mismatch')
  for k in original['weights']:
   if not k.startswith('7.') and not torch.equal(a['weights'][k],original['weights'][k]):raise ValueError('Frozen backbone changed')
  if not torch.equal(a['mean'],original['mean']) or not torch.equal(a['scale'],original['scale']):raise ValueError('Normalizer changed')
  initial,im=policy_summary(head_from(original),pack['features'],pack['labels']);p,m=policy_summary(head_from(a),pack['features'],pack['labels']);kl=float((p*(p.clamp_min(1e-9).log()-initial.clamp_min(1e-9).log())).sum(1).mean())
  if not admissible(im,m,kl):raise ValueError('Final training safety constraint violation')
  result,trace=evaluate(a,sources_for_person(base_directory(),row['subject'],[12])[0],[.5]);saved=np.load(out/row['trace'])
  for k,v in trace.items():np.testing.assert_array_equal(v,saved[k])
  if row['gates']!=result['gates'] or row['raw']!=result['raw']:raise ValueError('Score mismatch')
  evidence.append(dict(checkpoint=path.name,max_probability_error=float(np.abs(trace['probabilities']-saved['probabilities']).max()),exact_commands_and_scoring=True,training_constraints_pass=True,frozen_backbone_and_normalization=True))
 write_json(out/'independent-verification.json',evidence);print('Verified',len(evidence),'correction models')

def main():
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['initialize','run','verify','summarize']);args=p.parse_args();torch.set_num_threads(2)
 with threadpool_limits(limits=2):{'initialize':initialize,'run':run,'verify':verify,'summarize':summarize}[args.phase](directory())

if __name__=='__main__':main()
