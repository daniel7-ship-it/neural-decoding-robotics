# Pipeline and recording-transfer comparison

All 30 recordings independently audited: channel order, MNE volts, average reference, run-specific class meanings, causal filter output exact. No discrepancy found in these checks. This does not exclude all possible acquisition or annotation problems.

Five development participants, two tasks, three seeds, four arms; 120 checkpoints. Same own frequency-feature MLP. Whole trials separated before selecting pure windows; shared causal filter context within a recording is explicitly retained. Cross-recording evaluation uses full third recording. No new confirmatory data.

| Task | Arm | Within-run raw BA | Cross-run command BA | Rest movement | Timely movement | Passing models |
|---|---|---:|---:|---:|---:|---:|
|turn|current|62.3%|38.3%|18.5%|52.4%|0|
|turn|regularized|64.0%|36.6%|13.6%|36.9%|0|
|turn|multiple_recordings|59.7%|39.6%|22.2%|60.4%|0|
|turn|calibrated|63.7%|35.7%|20.5%|48.4%|0|
|forward_backward|current|48.3%|39.8%|26.2%|52.0%|0|
|forward_backward|regularized|46.0%|38.9%|19.3%|40.9%|0|
|forward_backward|multiple_recordings|45.8%|40.2%|21.3%|56.0%|0|
|forward_backward|calibrated|46.1%|38.3%|11.2%|33.8%|0|

Within raw BA and cross command BA use different scoring; compare cross_raw_ba in summary.json for like-for-like diagnosis. Within-run estimates can still benefit from recording-specific structure even with disjoint trials.

Calibration uses first60seconds of second recording; multiple-recording arm uses only windows entirely after60seconds. They differ in data budget and therefore are workflow comparisons, not equal-data superiority claims. Training normalization independently verified for all arms, including frozen calibration scaling. Validation uses separated base-recording trials. The early-stopped models are chosen by validation loss; current arm uses final150. No evaluation-based promotion.

Verification: all120 reloaded probability arrays and derived scores reproduced exactly; whole-trial separation test passed. No RL added because movement/rest acceptance is unmet at cohort level. No runtime model changed. Simulator promotion requires fresh locked confirmation and both tasks meeting acceptance.

Reproduce: .venv/Scripts/python.exe tools/run_jobs.py tools/transfer-jobs.json; PYTHONPATH=src python -m neuralduck.transfer_verify. Artifacts: artifacts\transfer-control\7e15a802b2b74891b0d04f87b56d587d

## Conclusion

No candidate passed joint requirements. Multiple-recording training gave modest improvements in cross-recording raw classification (turn39.0% to43.5%, bilateral40.3% to42.3%) but rest movement remained22.2% and21.3%. Regularization reduced rest movement at the cost of timely movement. The tested60-second calibration did not improve joint performance. Training-only fitting does not explain all transfer failures: separated within-recording trials also score well below the previously reported training fit. This supports both overfitting and recording dependence; no single cause established.

Recommended next step: a tightly bounded spatial representation ablation in our own network, evaluating left-versus-right and hands-versus-feet discrimination separately from rest, with exact same budgets and whole-run splits. Preserve weak results and use established statistical spatial methods only as diagnostic references. Do not add more RL or promote a candidate until recognition improves.

Audit limitation: independent label checks confirm run-specific code meanings and source metadata, not participant compliance with instructions. Causal filtering shares earlier observations within a recording, as would a live decoder. No new data downloaded.
