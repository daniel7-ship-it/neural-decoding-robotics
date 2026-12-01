# Reward learning for the human EEG decoder — 2026-11-06

## Outcome

The authorized bounded experiment is complete and is **NO-GO for fresh confirmation**. Reward learning reduced unwanted rest movement by becoming less willing to issue movement commands; it lowered accuracy and missed more intended movements. No fresh EEG downloads or robot-policy changes occurred.

| Development metric | Frozen CNN | Supervised head | Reward-trained head |
|---|---:|---:|---:|
| Raw rest/left/right balanced accuracy |43.60%|43.91%|42.21%|
| Gated balanced accuracy |40.70%|40.79%|39.45%|
| Gated rest recall |79.01%|78.36%|85.89%|
| Gated left recall |18.78%|18.92%|13.42%|
| Gated right recall |24.31%|25.08%|19.04%|
| Correct movement within3seconds |53.33%|54.67%|46.22%|
| Timely sustained stopping |39.52%|38.57%|56.19%|
| Rest-command occupancy |20.99%|21.64%|14.11%|
| New established-rest events/minute |10.69|11.07|5.91|
| Missed movements /75 episodes (seed-mean count) |29.00|27.67|34.33|
| Responder median/p95 delay, seconds |1.75/3.30|1.80/3.30|2.10/3.40|

Primary reward-head minus frozen gated balanced accuracy: **−1.25 percentage points**, participant-bootstrap95% interval **[−2.31,−0.31]**. Versus supervised head:−1.34points [−2.59,−0.31]. These are exploratory development intervals over five previously inspected participants, not independent confirmation. Three initialization seeds are averaged within each participant. Seven of eight joint criteria fail; only no increase in wrong-direction episode fraction passes. An always-rest policy cannot pass the movement/accuracy criteria.

## What reinforcement learning means here

Official [Microduck RL](https://github.com/pollen-robotics/microduck_rl) trains physical locomotion using PPO in MuJoCo. Its [velocity environment code](https://github.com/pollen-robotics/microduck_rl/blob/develop/src/mjlab_microduck/tasks/microduck_velocity_env_cfg.py) rewards velocity tracking, upright posture and other physical behavior. Robot actions change the next state. We inspected the actual code and saved the upstream README, environment source, Apache license and hashes under the experiment's references directory. No upstream RL code was copied into our implementation and no new package was installed.

For prerecorded EEG, decoder actions do not change the next brain recording. We therefore implemented a **contextual bandit with sampled-action REINFORCE**, following the published [policy-gradient derivation](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html). It is one-step reward learning, not full closed-loop robot PPO or brain adaptation.

Actual neural weights change: the existing CNN backbone and original training-only normalization are frozen; only its51-parameter linear three-class head is trainable. The whole model remains27,987parameters. Fourteen of15 reward-trained heads changed, versus four of15 supervised heads. Fifteen frozen models are saved alongside them. Human EEG models remain separate from the duck; synthetic replay/native interactive demo are preserved.

## Protocol, audit and fairness

The pre-training audit used existing development people2–6 only. Frozen two-run CNN raw accuracy was43.60% at all decision times,52.95% for pure windows and33.54% for transition windows. This supports investigating transition-sensitive head training but does not establish the cause is neural rather than cue/artifact related. Quality flags and all participants remain retained.

The protocol and source lock were saved before reward updates. Subjects2–6 each use runs4+8 for head training and run12 for frozen development evaluation, with seeds101/202/303. Frozen CNN features come from existing corresponding personalized two-run checkpoints that were trained on runs4+8 only. The run split precedes causal windows. The head trains on all continuous2second windows at100ms steps, including transitions. No annotation, time, label, reward or target enters feature inference. Labels generate training feedback and score frozen evaluation only.

Both learned methods receive exactly100 attempted full-batch Adam updates at0.003 on identical features/data, same initial head, gradient norm cap1, KL coefficient0.05 and entropy coefficient0.01. Supervised cross-entropy receives the correct training class, a richer signal than sampled scalar reward. Reward training samples rest/left/right and obtains the following fixed reward:

| Training instruction | Rest action | Left action | Right action |
|---|---:|---:|---:|
| Rest |+1|−4|−4|
| Left |−1|+1|−2|
| Right |−1|−2|+1|

Training-only inverse class-frequency weights multiply rewards; an exponential running mean supplies the action-independent baseline. No reward matrix, learning rate, threshold or architecture sweep was performed. Evaluation uses deterministic probabilities/argmax and the same fixed0.50 two-decision command gate/250ms expiry for all methods. No evaluation-time reward or updates occur.

Both methods reject proposed updates if training mean KL exceeds0.10, raw rest recall drops by more than2points, or either movement recall drops more than10points from frozen. Rejection restores weights and Adam state. This protects against training collapse, not held-out safety. Only25 of1500 reward attempts and4 of1500 supervised attempts were accepted (0–3 and0–1 per head). Most proposals were rejected early, limiting learning and the strength of the supervised comparison. We did not loosen constraints after observing results. This is a negative test of this conservative recipe, not evidence that all RL or unconstrained supervised methods fail.

## Metrics and limits

Preserved scorer definitions distinguish transition carryover, early new rest activation and new activation after2seconds of established rest. Five people supply299.0seconds observed T0 and159.0seconds established T0 in75 short blocks; initialization seeds do not triple exposure. No long uninterrupted-rest reliability is claimed. Stopping requires first zero within1second and no subsequent activation throughout that rest. Partial initial rest does not enter stop eligibility. The two-second lookback is retained;3second movement deadline is explicit, with no500ms claim. Responder-only delay summaries exclude misses and are reported alongside them.

Every predefined GO requirement had to pass before fresh confirmation. Because they did not, no participants beyond35 were downloaded or examined and no confirmation was run. Subjects1–35 remain inspected. Existing28–35 results were not used in fitting or selecting this development recipe. Cue, eye/muscle activity, small personalized calibration sets and highly correlated windows remain limitations. Instruction labels are not a measurement of private thoughts. No brain-uploading or reliable human-control claim follows.

## Artifacts and evidence

Experiment: `artifacts/eeg-bandit/0610b9aad0aa48a6b4fe235a10032eb1/`; pointer `artifacts/eeg-bandit-current.txt`.

- protocol.json/source-lock.json/started.json: pre-update contract, fixed reward, budget, split and GO decision rule.
- development-audit.json: pre-training transition/quality diagnosis; source-research.json and references/: primary upstream sources/license/hashes.
-45 checkpoints:15 frozen,15 supervised and15 reward-trained; all bind base checkpoint/protocol/source hashes and every head-training boundary. Existing historical weights were not overwritten.
-15 training trajectory files: all100 attempted sampled actions/rewards, including rejected proposals. results.json retains every loss, accepted-step flag, KL, entropy, reward summary, per-seed metrics and scoring.
-45 continuous evaluation traces: electrode-derived probabilities, commands, sample order and analysis-only labels/quality flags. artifact-manifest.json binds the complete underlying15 recordings and every model.
- independent-verification.json: **45 checkpoints reproduce exactly**, probability maxerror0.0, exact commands/order/scoring, frozen backbone and normalization.
- summary.json: participant-paired uncertainty, raw/gated results and all joint criteria. report.html, comparison.png, training.png: readable report with every participant/seed and failures exposed.
- artifacts/eeg-bandit-all-targeted-tests.log: **10 tests pass11.517seconds**. Actual deterministic reward replay, reward mapping, base hashes, train-only boundaries, immutable rerun guard, electrode-only features, training constraints, saved reload and real launcher/resources tested.
- artifacts/eeg-bandit-regression-tests.log: **76 tests pass54.092seconds**, including previous EEG, shared replay, native demo and simulation regressions.
- ui-check.json: both figures inspected and static report/launcher tested. In-app browser was unavailable; no Edge/desktop fallback. Interactive browser rendering/navigation remains pending.

New files: src/neuralduck/eeg_bandit.py, eeg_bandit_report.py, tests/test_eeg_bandit.py, test_eeg_bandit_artifacts.py, Open-EEG-Reward-Report.cmd, protocol/report/current docs. Prior source-locked algorithms remain unchanged.

## Reproduction and next decision

`Open-EEG-Reward-Report.cmd` regenerates the saved report and prints its path without training or opening a desktop browser.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m neuralduck.eeg_bandit verify
.\.venv\Scripts\python.exe -m neuralduck.eeg_bandit_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_eeg_bandit*.py' -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The original `initialize` then `run` phases are implemented and executed; the completed run refuses re-execution to preserve evidence. Report generation is independent of training. Do not remove guards to rerun inspected evaluation as new evidence.

Recommended next action is a development-only diagnostic of why movement-preserving training constraints reject the head proposals, plus cue/artifact and transition analyses. A separately reviewed change could compare a smaller trust-region step or better movement/rest objective, but this experiment does not justify fresh confirmation, larger networks, locomotion retraining or live robot integration. No further experiment has been automatically started.
