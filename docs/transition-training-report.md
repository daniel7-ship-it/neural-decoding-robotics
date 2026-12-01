# Matched transition-window EEG experiment

Decision: candidate not accepted for any of five participants. Existing default preserved. This tests an exploratory development hypothesis on previously inspected PhysioNet subjects2-6, not new-person confirmation or live control.

Start:2026-11-09 12:23:01 America/Chicago (recorded before inspection). Protocol locked before training. Evidence:artifacts\transition-training\ba35b65d22164af0aa943053eff7006e.

## Controlled comparison

Train runs4+8; evaluate run12. Both arms use the same27987-parameter CNN, seeds101/202,40 full-batch updates, original class-balanced loss,64channel causal8-30Hz preprocessing,2second electrode windows, and fixed0.5 command threshold. Normalization is fitted from each arm's training windows only using the same rule. No new recordings or packages.

Mixed training replaces floor(half) of each class's original windows with transition-containing windows ending0.2/0.5/1/1.5seconds after instruction onset, using sampling seed712. Windows contain [end-320,end) only; supervised target is the instructed annotation at decision time. No annotation times/labels/transition flags enter inference. Annotation timing does not prove actual mental-state onset.

Both arms have identical sample count and label order/distribution. Participant2 has180windows per update, counts90/45/45,7200sample presentations per model. Mixed has89transition windows due odd movement-class counts; all180windows remain unique. Complete budget audit and exact per-checkpoint boundaries are saved. Sampling is matched by class, not by individual trial or run; any run/trial-distribution differences remain a limitation.

## Results

|Metric|Pure|Mixed|
|---|---:|---:|
|Gated balanced accuracy|40.86%|39.95%|
|Timely movement|54.67%|55.33%|
|Rest movement occupancy|21.94%|26.83%|
|Established new rest events/min|10.60|14.12|
|Timely sustained stopping|38.57%|34.29%|
|Responder p95 delay, mean across models|3.02s|3.08s|
|Mean missed episodes/model|5.4|5.7|
|Wrong-direction episode fraction|42.0%|40.7%|

Seeds averaged within participants before participant comparisons. No window-level significance claims. Participant4 improved raw classification but increased rest costs. Participants2/4 improved timely movement;3/5 worsened;6 improved slightly. All fail locked joint criteria. Full confusion matrices, class recall, pure/transition metrics, interruptions, misses, individual response delays and early/carryover/established rest events remain in results.json and traces. Responder delay excludes misses and must not be mistaken for overall responsiveness.

Matched LDA: pure/mixed gatedBA41.21%/41.14%, rest occupancy37.48%/37.34%, timely movement86.67%/68.00%. It does not demonstrate useful overall control either.

## Verification

Twenty CNN checkpoints independently reproduced exact predictions, commands and scoring. Independent normalization audit reconstructed saved training windows and matched means/scales exactly. Nine focused tests cover future-sample isolation, boundaries, matched counts, run separation, unique folders, and actual runner rejection before existing metadata can be overwritten. Existing trainer/reference-equivalence tests pass. Final broad regression:113tests passed after guard cleanup; nine focused tests passed after the final channel/sampling contract addition. All source snapshots used for training preserved with implementation-lock.json. Current guard/launcher changes do not change model fitting; execution source snapshots distinguish them.

No simulator changes or movement commands were made.

## Reproduce

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m neuralduck.transition_training_run
.venv\Scripts\python.exe -m neuralduck.transition_training_summary
.venv\Scripts\python.exe -m neuralduck.transition_training_verify
.venv\Scripts\python.exe -m neuralduck.transition_training_errors
.venv\Scripts\python.exe -m neuralduck.transition_training_figures
.venv\Scripts\python.exe -m unittest discover -s tests -p test_transition_training.py
```

The training command now automatically creates a unique experiment. An explicit --experiment argument refuses any already-started run before writing. Older rest-weight training now also refuses existing results. To verify this saved experiment, point artifacts/transition-training-current.txt to its folder and run verification; do not retrain it.

## Interpretation and next decision

This one fixed mixture did not solve transition handling. It does not prove every transition-training method fails. The labels near boundaries can conflict with physiological response timing, and the simple temporal model still has weak rest/movement discrimination. Keep the reference. A next protocol should examine development calibration and instruction-to-signal timing before selecting another window policy; adding more data or parameters is not yet justified. Short inter-trial T0 blocks do not establish long continuous idle reliability. No fresh final cohort or real headband data was used.

Further diagnosis: raw transition-window BA improved33.76% to39.18%, but pure-window BA declined53.40% to49.70%. Decision-level profiles (not duration-weighted occupancy) show correct movement decisions during0.5-1s increased9.5% to16.9%, while nonzero decisions during established rest increased16.4% to24.4%. These profiles are descriptive, not independent-trial evidence. Ten pure reference fits exactly match historical CNN weights. All ten statistical baselines independently reproduced exact saved outputs and scores.

Supplemental stopping audit: current primary scorer uses the first zero command, rather than searching for any timely all-zero suffix. An early interrupted zero can therefore reject a later sustained stop within the1sdeadline. A separately labeled audit found changed stop fractions in8/20models; three hand-calculated tests pass. Locked results and acceptance remain unchanged, and no model is promoted. See supplemental-stop-audit.json. This scoring definition should be resolved before a later confirmation experiment.

Finish:2026-11-09T12:36:28.789354-06:00. Actual elapsed:13.46minutes. Additional three stopping-audit tests pass; nine focused window/configuration/protection tests pass. Supplemental stopping means are45.71%pure/36.43%mixed; it does not reverse the decision. No fresh final-test claim.
