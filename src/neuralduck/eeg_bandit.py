"""Bounded development-only reward-learning experiment; no robot/environment training."""
import argparse, copy, datetime, json, time, uuid
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
from .human_rest_experiment import ROOT, architecture, load_artifact, evaluate, sha, write_json
from .eeg_stream import read_stream, continuous_windows
from .rest_control import class_metrics
from .human_rest_report import group_summary, paired, joint_criteria

METHODS = ('frozen', 'supervised', 'bandit')
SUBJECTS = [2, 3, 4, 5, 6]
SEEDS = [101, 202, 303]
REWARDS = torch.tensor([[1., -4., -4.], [-1., 1., -2.], [-1., -2., 1.]])

def base_directory():
    return ROOT / (ROOT/'artifacts/human-rest-current.txt').read_text().strip()

def source_identity():
    return {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), ROOT/'src/neuralduck/human_rest_experiment.py', ROOT/'src/neuralduck/eeg_stream.py', ROOT/'src/neuralduck/rest_control.py']}

def sources_for_person(directory, person, runs):
    """No download route. Explicit run allowlist separates training from evaluation."""
    if list(runs) not in ([4, 8], [12]):
        raise ValueError('Unsupported recording split')
    records=json.loads((directory/'development-manifest.json').read_text())['manifest']['recordings']
    selected=[r for r in records if r['subject']==person and r['run'] in runs]
    if sorted(r['run'] for r in selected)!=sorted(runs):
        raise ValueError('Incomplete development recordings')
    streams=[]
    for r in sorted(selected,key=lambda r:r['run']):
        if sha(r['source'])!=r['sha256']: raise ValueError('Source recording changed')
        streams.append(read_stream(r['source'], person, r['run'], ROOT/'data/human-rest-stream-cache'))
    return streams

def extract_features(artifact, electrodes):
    """Electrodes only. No labels, clock, reward or annotation in this interface."""
    x=np.asarray(electrodes)
    if x.ndim!=3 or x.shape[1:]!=(64,320) or not len(x) or not np.isfinite(x).all():
        raise ValueError('Expected finite electrode windows N x64 x320')
    net=architecture();net.load_state_dict(artifact['weights']);net.eval()
    features=[]
    with torch.inference_mode():
        for b in np.array_split(x,max(1,int(np.ceil(len(x)/64)))):
            features.append(net[:-1](torch.tensor((b-artifact['mean'].numpy())/artifact['scale'].numpy())))
    return torch.cat(features).clone()

def training_data(directory, person, artifact):
    streams=sources_for_person(directory, person, [4,8]); features=[];labels=[]; boundaries=[]
    for stream in streams:
        x,ends,y,stable,quality=continuous_windows(stream)
        features.append(extract_features(artifact,x));labels.append(y)
        boundaries.extend(dict(subject=person,run=stream['metadata']['run'],start_sample=int(e-320),end_sample=int(e)) for e in ends)
    return torch.cat(features), torch.tensor(np.concatenate(labels)), boundaries

def head_from(artifact):
    net=architecture();net.load_state_dict(artifact['weights']);return copy.deepcopy(net[-1])

def policy_summary(head,features,labels):
    with torch.no_grad():
        p=head(features).softmax(1);pred=p.argmax(1)
        return p, class_metrics(labels.numpy(),pred.numpy())

def admissible(initial, candidate, kl, max_kl=.10):
    """Training-only raw-classifier constraints, not a guarantee of held-out rest safety."""
    return bool(kl<=max_kl and candidate['recall'][0]>=initial['recall'][0]-.02 and min(np.array(candidate['recall'][1:])-np.array(initial['recall'][1:]))>=-.10)

def train_head(artifact,features,labels,method,seed,updates=100):
    if method not in ('supervised','bandit') or not 1<=updates<=100:
        raise ValueError('Unsupported method or exceeded locked update budget')
    if features.ndim!=2 or features.shape[1]!=16 or labels.shape!=(len(features),) or set(labels.tolist())!={0,1,2}:
        raise ValueError('Invalid training-only features/labels')
    torch.manual_seed(seed+1000); head=head_from(artifact)
    initial_p,initial=policy_summary(head,features,labels);reference=initial_p.detach()
    opt=torch.optim.Adam(head.parameters(),lr=.003)
    weights=(len(labels)/(3*torch.bincount(labels,minlength=3))).float();curves=[];trajectories=[]; baseline=0.;started=time.perf_counter()
    for step in range(updates):
        before=copy.deepcopy(head.state_dict());opt_before=copy.deepcopy(opt.state_dict())
        opt.zero_grad();logits=head(features);logp=logits.log_softmax(1);p=logp.exp()
        kl=(p*(logp-reference.clamp_min(1e-9).log())).sum(1).mean()
        entropy=-(p*logp).sum(1).mean()
        if method=='bandit':
            actions=torch.multinomial(p.detach(),1).squeeze(1)
            # Only the sampled scalar reward is supplied to policy-gradient loss.
            reward=REWARDS[labels,actions];weighted_reward=reward*weights[labels]
            advantage=weighted_reward-baseline
            objective=-(logp.gather(1,actions[:,None]).squeeze(1)*advantage.detach()).mean()
            baseline=.9*baseline+.1*float(weighted_reward.mean())
            trajectories.append(dict(step=step,actions=actions.numpy(),rewards=reward.numpy()))
        else:
            objective=nn.functional.cross_entropy(logits,labels,weight=weights)
            reward=None
        loss=objective+.05*kl-.01*entropy;loss.backward();nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
        candidate_p,candidate=policy_summary(head,features,labels)
        candidate_kl=float((candidate_p*(candidate_p.clamp_min(1e-9).log()-reference.clamp_min(1e-9).log())).sum(1).mean())
        accepted=admissible(initial,candidate,candidate_kl)
        if not accepted:head.load_state_dict(before);opt.load_state_dict(opt_before)
        curves.append(dict(step=step,loss=float(loss),objective=float(objective),entropy=float(entropy),kl=candidate_kl,accepted=accepted,mean_sampled_reward=float(reward.mean()) if reward is not None else None))
    trained=copy.deepcopy(artifact);net=architecture();net.load_state_dict(artifact['weights']);net[-1].load_state_dict(head.state_dict());trained['weights']=net.state_dict()
    for key in artifact['weights']:
        if not key.startswith('7.') and not torch.equal(artifact['weights'][key],trained['weights'][key]):raise AssertionError('Backbone changed')
    trained.update(head_training_method=method,head_training_curves=curves,head_training_seconds=time.perf_counter()-started,trainable_parameters=sum(p.numel() for p in head.parameters()),head_changed=any(not torch.equal(a,b) for a,b in zip(head_from(artifact).parameters(),head.parameters())))
    return trained,trajectories

def initialize():
    base=base_directory();out=ROOT/'artifacts/eeg-bandit'/uuid.uuid4().hex;out.mkdir(parents=True)
    rows=json.loads((base/'development-results.json').read_text());audit=[]
    for r in rows:
        if r['kind']!='cnn' or r['arm']!='two_runs':continue
        t=np.load(base/r['trace']);p=t['probabilities'];y=t['labels'];stable=t['stable'];q=t['quality']
        audit.append(dict(subject=r['subject'],seed=r['seed'],all=class_metrics(y,p.argmax(1)),pure=class_metrics(y[stable],p[stable].argmax(1)),transition=class_metrics(y[~stable],p[~stable].argmax(1)),quality_pass_fraction=float(q.mean()),quality_pass=class_metrics(y[q],p[q].argmax(1)) if q.any() else None,quality_flagged=class_metrics(y[~q],p[~q].argmax(1)) if (~q).any() else None,command=r['gates']['0.5']['command']))
    write_json(out/'development-audit.json',audit)
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Development-only personalized contextual bandit on action-independent recorded EEG, not full closed-loop RL or robot PPO',base_experiment=str(base.relative_to(ROOT)),subjects=SUBJECTS,seeds=SEEDS,training_runs=[4,8],evaluation_run=12,features='Frozen existing two-run CNN16-dimensional features; original train-only normalization; no labels/time/annotations as inference inputs',trainable_parameters=51,total_parameters=27987,methods=list(METHODS),updates=100,learning_rate=.003,optimizer='Adam; full same continuous recording windows; gradient norm1',training_windows='2sec lookback every100ms in runs4+8, including transitions; evaluation12 never used in fitting',reward_matrix=REWARDS.tolist(),reward_information='Training annotation yields scalar reward for sampled action only; class-frequency importance weights and exponential mean-reward baseline use training data only. Supervised comparator receives full training labels.',algorithm='REINFORCE contextual bandit sampled categorical actions; no future return because actions cannot change recordings; evaluation deterministic argmax plus gate, frozen weights and no reward',regularization='Both learned heads KL coefficient.05 to frozen policy and entropy coefficient.01',constraints='Both methods reject steps whose train mean KL>.10, raw rest recall falls more than.02, or either movement recall falls more than.10 from frozen. Adam state restored too. No held-out metrics in updates.',gate='Fixed existing0.50 threshold,2decisions,250ms expiry for every model; no threshold sweep',primary='Bandit minus frozen participant-mean gated balanced accuracy,3seeds within participant;10k participant bootstrap seed712; also compare matched supervised head',go='Before fresh data: mean gain>=.05 with positive95%lowerbound; movement recalls>=.70 each,timely<=3s>=.70,rest occupancy<=.05,established newrest<=1/min,sustained stops<=1s>=.80,wrong direction fraction not increased. Always-rest fails. If failed stop without fresh downloads.',configuration_budget='Exactly one reward matrix, one learning rate,100updates,3seeds per5development people; no reward/gate/filter/architecture sweeps',fresh_policy='No downloads in this development runner. GO would require root-reviewed separate inventory-confirmed fresh cohort beyond35; no automatic confirmation.',limitations='2sec lookback;4.1–4.2secT0 blocks, not long rest; participant/cue/artifact and correlated-window confounds. Development outcomes exploratory, not held-out confirmation.',sources=['https://github.com/pollen-robotics/microduck_rl','https://github.com/pollen-robotics/microduck_rl/blob/develop/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py','https://github.com/pollen-robotics/microduck_rl/blob/develop/src/mjlab_microduck/tasks/mdp.py','https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html'],code_reuse='Own small PyTorch implementation of published policy-gradient equation; no upstream RL source copied, no new dependencies; existing preprocessing/model licenses retained in base experiment')
    write_json(out/'protocol.json',protocol);write_json(out/'source-lock.json',source_identity());write_json(ROOT/'docs/eeg-bandit-protocol.json',dict(experiment=str(out.relative_to(ROOT)),**protocol));(ROOT/'artifacts/eeg-bandit-current.txt').write_text(str(out.relative_to(ROOT)));print(out)

def run(out):
    if (out/'started.json').exists():raise ValueError('Experiment already started; preserve immutable outcomes')
    if source_identity()!=json.loads((out/'source-lock.json').read_text()):raise ValueError('Source changed after protocol lock')
    protocol=json.loads((out/'protocol.json').read_text());base=ROOT/protocol['base_experiment'];write_json(out/'started.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),protocol_hash=sha(out/'protocol.json')));rows=[];manifest=[]
    for person in SUBJECTS:
        evaluation=sources_for_person(base,person,[12])[0]
        for seed in SEEDS:
            original=base/f'development-{person}-two_runs-cnn-{seed}.pt';artifact=load_artifact(original)
            if artifact['subject']!=person or artifact['training_runs']!=[4,8] or any(w['run']==12 for w in artifact['training_windows']):raise ValueError('Base model split mismatch')
            features,labels,boundaries=training_data(base,person,artifact)
            for method in METHODS:
                trained,trajectories=(copy.deepcopy(artifact),[]) if method=='frozen' else train_head(artifact,features,labels,method,seed)
                trained.update(head_training_method=method,base_checkpoint=str(original.relative_to(ROOT)),base_checkpoint_hash=sha(original),bandit_protocol_hash=sha(out/'protocol.json'),head_training_boundaries=boundaries,head_training_class_counts=torch.bincount(labels,minlength=3).tolist(),bandit_source_hashes=source_identity())
                stem=f'development-{person}-{method}-{seed}';path=out/(stem+'.pt');torch.save(trained,path);restored=load_artifact(path);result,trace=evaluate(restored,evaluation,[.5]);np.savez_compressed(out/(stem+'-trace.npz'),**trace)
                if trajectories:np.savez_compressed(out/(stem+'-training-trajectories.npz'),actions=np.stack([t['actions'] for t in trajectories]),rewards=np.stack([t['rewards'] for t in trajectories]))
                row=dict(subject=person,arm='two_runs',kind=method,seed=seed,checkpoint=path.name,checkpoint_hash=sha(path),trace=stem+'-trace.npz',head_changed=trained.get('head_changed',False),trainable_parameters=trained.get('trainable_parameters',0),training_curves=trained.get('head_training_curves',[]),training_seconds=trained.get('head_training_seconds',0),**result);rows.append(row);manifest.append(dict(file=path.name,sha256=sha(path),base_file=str(original.relative_to(ROOT)),base_sha256=sha(original)));write_json(out/'results.json',rows);print(person,seed,method,result['raw']['balanced_accuracy'],flush=True)
    write_json(out/'artifact-manifest.json',dict(protocol_hash=sha(out/'protocol.json'),base_dataset_manifest_hash=sha(base/'development-manifest.json'),recordings=json.loads((base/'development-manifest.json').read_text()),models=manifest));summarize(out)

def summarize(out):
    rows=json.loads((out/'results.json').read_text());groups={m:group_summary(rows,m,'two_runs',.5) for m in METHODS};comparisons={m:{key:paired(groups[m],groups['frozen'],key) for key in ['gated_ba','raw_ba','rest_command_occupancy','timely_movement_fraction','timely_sustained_stop_fraction','wrong_direction_episode_fraction']} for m in ['supervised','bandit']}
    joint=joint_criteria({'cnn_two_runs':groups['bandit'],'cnn_one_run':groups['frozen']},comparisons['bandit']['gated_ba']);write_json(out/'summary.json',dict(groups=groups,paired_vs_frozen=comparisons,bandit_vs_supervised=paired(groups['bandit'],groups['supervised'],'gated_ba'),go=joint,decision='GO requires separately locked confirmation' if joint['passed'] else 'NO-GO: stop at development, no fresh downloads'))
    print('GO',joint,flush=True)

def verify(out):
    if source_identity()!=json.loads((out/'source-lock.json').read_text()):raise ValueError('Source mismatch')
    rows=json.loads((out/'results.json').read_text());protocol=json.loads((out/'protocol.json').read_text());base=ROOT/protocol['base_experiment'];evidence=[]
    for row in rows:
        path=out/row['checkpoint'];a=load_artifact(path)
        if sha(path)!=row['checkpoint_hash'] or a['bandit_protocol_hash']!=sha(out/'protocol.json'):raise ValueError('Checkpoint binding mismatch')
        original=load_artifact(ROOT/a['base_checkpoint'])
        for k in a['weights']:
            if not k.startswith('7.') and not torch.equal(a['weights'][k],original['weights'][k]):raise ValueError('Frozen features changed')
        if not torch.equal(a['mean'],original['mean']) or not torch.equal(a['scale'],original['scale']):raise ValueError('Normalization changed')
        if any(b['run'] not in [4,8] for b in a['head_training_boundaries']):raise ValueError('Evaluation entered training')
        result,trace=evaluate(a,sources_for_person(base,row['subject'],[12])[0],[.5]);saved=np.load(out/row['trace']);error=float(np.abs(trace['probabilities']-saved['probabilities']).max())
        for k,v in trace.items():np.testing.assert_array_equal(v,saved[k])
        if result['gates']!=row['gates'] or result['raw']!=row['raw']:raise ValueError('Scoring differs')
        evidence.append(dict(checkpoint=path.name,max_probability_error=error,exact_commands_and_scoring=True,normalization_and_backbone_frozen=True))
    write_json(out/'independent-verification.json',evidence);print('Verified',len(evidence),'models',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['initialize','run','verify','summarize']);args=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if args.phase=='initialize':initialize();return
        out=ROOT/(ROOT/'artifacts/eeg-bandit-current.txt').read_text().strip()
        {'run':run,'verify':verify,'summarize':summarize}[args.phase](out)

if __name__=='__main__':main()
