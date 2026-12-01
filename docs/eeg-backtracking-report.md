# Rejected-update diagnosis and bounded backtracking correction — 2026-11-06

## Research answer

Backtracking fixed part of the optimization problem: both learned methods made more valid neural-weight updates without loosening safety constraints. It did **not** solve decoding. The corrected reward head further favored rest, with worse movement recall and accuracy. Joint criteria failed again; this phase stops without fresh data, robot changes or another automatic training experiment.

| Development metric | Frozen | Original supervised | Backtracked supervised | Original reward | Backtracked reward |
|---|---:|---:|---:|---:|---:|
| Raw balanced accuracy |43.60%|43.91%|44.17%|42.21%|41.78%|
| Gated balanced accuracy |40.70%|40.79%|40.94%|39.45%|39.16%|
| Timely movement≤3seconds |53.33%|54.67%|55.11%|46.22%|44.00%|
| Rest-command occupancy |20.99%|21.64%|23.18%|14.11%|12.33%|
| Established new rest events/minute |10.69|11.07|10.82|5.91|5.28|
| Timely sustained stop≤1second |39.52%|38.57%|38.10%|56.19%|60.48%|
| Accepted updates/1500 attempts |—|4|57|25|65|

Corrected reward minus frozen gated accuracy: **−1.54 percentage points**, exploratory participant-bootstrap95% interval **[−2.80,−0.44]**. Corrected supervised minus frozen:+0.24points [−0.03,+0.51]. Reward minus matched supervised:−1.78points [−3.31,−0.49]. Three seeds are averaged within each of five already-inspected development participants. These are development comparisons, not independent confirmation.

All15 corrected supervised heads and all15 corrected reward heads changed actual neural weights. The51-parameter head remains the only trainable component; convolutional features, original training normalization and full27,987parameter architecture are unchanged. More accepted steps did not create useful control.

## Diagnosis before corrected training

The instrumented replay reproduced the final weights of **all30 original trained heads exactly** before any correction was trained. Its100 proposals per head retained gradients, parameter-step norms, candidate recalls, KL, rejection reasons and proposal hashes.

- Original supervised:1496/1500 proposals violated the rest-recall bound; none violated movement recall or KL. There were1481 consecutive identical proposals.
- Original reward:1377 proposals violated left-recall and687 right-recall bounds; counts overlap. None violated rest recall or KL. Stochastic action sampling changed proposals, so none were consecutively identical.
- Median pre-clipping gradient norms were2.219 supervised/2.207 reward; median step norms0.02141/0.02097. Median proposed KL0.00590/0.04659 stayed below0.10. This was not nonfinite/zero-gradient failure.

When a deterministic full-batch supervised proposal is rejected, restoring both parameters and Adam state recreates exactly the same proposal next time. Repeating it cannot pass the same discrete recall check. Reward learning instead samples new actions but its rest penalty tends to cross movement-recall limits. These diagnoses justified changing step acceptance along the same proposal, not relaxing the safety limits.

## One correction, locked before training

After the diagnostic completed, `protocol.json` and source lock were saved before corrected fits. For each original Adam proposal, test the fractions1,1/2,1/4,1/8,1/16,1/32,1/64,1/128 and accept the largest satisfying the original training-only constraints. All eight candidates are evaluated for every attempted update, for both methods. If accepted, retain proposed Adam moments with the scaled parameter step; if none passes, restore all weights/moments. This is explicitly defined rather than presented as an exact trust-region algorithm.

Constraints remain mean KL≤0.10 versus frozen, training raw rest recall≥initial−0.02, each movement recall≥initial−0.10. Reward matrix, class weighting, entropy0.01, KL regularization0.05, learning rate0.003, gradient clip1, initialization, gate0.50/two confirmations/250ms expiry, recordings and feature extraction are unchanged. No threshold/reward/architecture/filter sweep occurred.

Both learned methods use100 gradient attempts and800 candidate checks per head:1500 gradient attempts and12,000 candidate checks per method. This matches attempted work units, not necessarily exact wall time. Accepted updates differ and remain low (57 and65); most attempts still reach a discrete training-recall boundary. We did not enlarge the search or relax limits after seeing outcomes.

Supervised loss receives full class targets; sampled-action REINFORCE receives scalar rewards generated from training annotations, with training-class importance weights and exponential mean-reward baseline. Supervised learning has richer feedback. This remains a contextual bandit because decoder actions cannot change prerecorded EEG, not Microduck locomotion PPO or closed-loop neural adaptation.

## Data and information boundaries

Same personalized development participants2–6, runs4+8 training and run12 frozen evaluation, seeds101/202/303. Training features are cached from the original frozen electrode-only CNN with its existing train-only normalization. Cache/checkpoint hashes and every causal training-window boundary are retained; no run12 window enters the cache or step selection. Labels/clock/reward are not feature inputs. Evaluation weights stay frozen and evaluation labels/rewards never select scales or checkpoints.

All45 corrected-phase checkpoints were independently reloaded in a fresh process. Probabilities, sample order, commands and scoring reproduce **exactly (maxerror0.0)**. Verification also checks every final training constraint, frozen backbone and normalization. Frozen comparison traces exactly match the original saved traces, and previous artifact hashes remain unchanged. No new EEG subjects or downloads were used; subjects1–35 are still inspected.

## Transition and probability evidence

Frozen pure-window balanced accuracy52.95% contrasts with33.54% near transitions. Corrected supervised reaches53.91% pure/33.69% transition; corrected reward49.52% pure/33.47% transition. Head optimization did not resolve the transition problem.

Frozen descriptive Brier score is0.508 in pure windows versus0.785 in transition windows (lower better);10-bin ECE0.101 versus0.257. The reliability plot shows high probability scores can be wrong near instruction transitions. These are diagnostics, not calibrated confidence or proof of neural causation. Time-since-instruction plots use ordinary accuracy with changing class composition; the report labels this explicitly. Cue, eye/muscle artifacts, recording shifts and instruction compliance remain unresolved.

Two-second lookbacks mix tasks around transitions; movement deadline remains3seconds, not500ms. Rest evidence contains75 short4.1–4.2second T0 blocks,299seconds observed/159seconds established rest across people, not uninterrupted long rest. Carryover, early new and established-rest activations remain separate. Sustained stopping means first zero within1second with no later movement during that rest; misses are separate from responder-only delay statistics. No quality-based exclusions were made.

## Artifacts and reproduction

Directory: `artifacts/eeg-bandit-correction/f63d27996cee4eacbac6c9add6f090e0/`.

| Requirement | Evidence |
|---|---|
| Exact original-update diagnosis before correction | diagnostic-protocol.json, proposal-diagnostics.json (30 heads×100 steps), diagnostic-summary.json, diagnostic log |
| Fixed correction before corrected training | protocol.json, source-lock.json, started.json; source/diagnostic hashes |
| Train-only features, boundaries and normalization |15 feature-cache files and hashes; base checkpoint hashes; each saved checkpoint's boundaries; artifact-manifest.json |
| Matched attempted budgets, actual weights and reward feedback |45 checkpoints/traces,15 reward-action trajectory files, every candidate/scale/recall/KL and accepted budget in results.json |
| Paired participant analysis and complete metrics | summary.json, results.json; previous recipe preserved and compared on identical recordings |
| Corrected probability/transition checks | probability-diagnostics.json, corrected-probability-diagnostics.json, transitions.png |
| Exact saved replay and retained safety | independent-verification.json:45 models, maxerror0.0, commands/scoring exact and final training constraints pass |
| Meaningful tests |7 new targeted tests passed19.397seconds; full regression83tests passed70.231seconds, recorded in artifacts/eeg-backtracking-regression-tests.log |
| Usable deliverable |report.html, comparison.png, diagnostics.png, transitions.png; actual launcher/resource test, all three figures inspected |

New code: `eeg_bandit_diagnostics.py`, `eeg_bandit_backtracking.py`, `eeg_backtracking_report.py` under src/neuralduck; two backtracking test modules; `Open-EEG-Backtracking-Report.cmd`; protocol/report/current docs. Earlier sealed source files, models, human baseline and Luna's native interactive duck remain intact.

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m neuralduck.eeg_bandit_backtracking verify
.\.venv\Scripts\python.exe -m neuralduck.eeg_backtracking_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_eeg*backtracking*.py' -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`Open-EEG-Backtracking-Report.cmd` regenerates saved reports only and prints the path, without training or desktop-browser launch. `run` refuses re-execution to preserve results. In-app browser interactions remain unverified because that permitted browser was unavailable; no Edge fallback. Static links/launcher and all saved figures were verified.

## Recommendation

Stop incremental gate/head reward tuning. Better step acceptance still leaves near-chance transition discrimination and substantial false/missed commands. A next separately reviewed experiment should examine whether the electrode representation separates movement from rest across recording runs, with cue/artifact controls and training-only selection, before retraining more reward heads or consuming fresh participants. Do not infer that every RL method fails, or that a larger model necessarily helps. No fresh confirmation, full-network change or live robot integration is automatically started.
