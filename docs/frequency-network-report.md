# Frequency-aware own-decoder comparison

Completed 62 saved models: five participants, two tasks, three seeds, two equal-extra-update arms plus two shuffled-label controls. All weights trained locally from scratch; no external pretrained weights. Own 192→32→3 network, 6,275 parameters. Input is per-channel causal-window log band power (8–13,13–20,20–30Hz).

After 200 supervised updates, compare 100 additional supervised updates versus 100 REINFORCE contextual-bandit updates. Same data and interaction budget; labels enter training loss/reward only. Fixed gate .5. No final-data selection or runtime promotion. These are previously inspected development recordings, not fresh confirmation.

| Task | Arm | Command BA | Rest movement | Timely movement | Qualified models |
|---|---|---:|---:|---:|---:|
|turn|supervised_extra|38.6%|36.9%|65.3%|0|
|turn|bandit_extra|38.4%|25.7%|53.8%|0|
|turn|shuffle|31.1%|51.8%|73.3%|0|
|forward_backward|supervised_extra|38.3%|38.1%|58.2%|0|
|forward_backward|bandit_extra|38.4%|28.5%|54.2%|0|
|forward_backward|shuffle|25.1%|47.1%|46.7%|0|

![Participant results](../artifacts/frequency-network/5a97ef11865446309331ebe27d3a1900/comparison.png)

## Verification

Independent reloading reproduced all 62 evaluation artifacts exactly, including full probabilities and derived metrics. Normalization independently recomputed from training features only. Full recordings split before windows. Five targeted tests passed: parameters, frequency/channel locality, log-power scaling, reward mapping, always-rest rejection. Three seeds are not three independent people. Shuffled-label results are descriptive diagnostics, not a universal chance bound.

Paired bandit-minus-supervised command BA, participant bootstrap (5,000 resamples; descriptive, five people): {"turn": {"subject_differences": [0.013004714080754265, 0.0007903187931176392, -0.02858224590649272, -0.011989023251577025, 0.017852018856323093], "mean": -0.0017848434855749495, "descriptive_ci95": [-0.016833220026648575, 0.012500756933454472], "unit": "participant, not seed; five development people"}, "forward_backward": {"subject_differences": [-0.003513925895561487, 0.0014614789005032436, -0.020291612579991347, 0.015828038532486044, 0.012337455307326217], "mean": 0.0011642868529525342, "descriptive_ci95": [-0.01022500056933343, 0.011558493316025552], "unit": "participant, not seed; five development people"}}

## Limitations and deployment

No candidate is automatically deployed. No physical robot, live personal EEG, five-electrode generalization or uninterrupted long-rest reliability established. Contextual bandit rewards use recorded instructions; actions do not alter recordings. Overlapping windows are correlated. Comparison to historical CNN is not a matched architecture experiment because training budgets differ. No threshold sweep.

## Reproduce

Run .venv/Scripts/python.exe tools/run_jobs.py tools/frequency-jobs.json; then PYTHONPATH=src python -m neuralduck.frequency_verify; then python -m neuralduck.frequency_report. Artifacts: artifacts\frequency-network\5a97ef11865446309331ebe27d3a1900

Recommended next step: inspect participant-specific failure patterns and compare the feature network with the time-domain CNN under equal budgets before spending more effort on RL.

## Transfer diagnosis

Seed101 supervised model, five-participant means. These diagnostics were run after evaluation and are explanatory only, not used for model selection.

| Task | Recording | Raw balanced accuracy | Pure-window balanced accuracy | Feature values beyond 6 training SD |
|---|---|---:|---:|---:|
|turn|training|99.6%|99.7%|0.00%|
|turn|validation|41.8%|41.7%|0.90%|
|turn|evaluation|39.3%|39.2%|1.05%|
|forward_backward|training|99.4%|99.7%|0.00%|
|forward_backward|validation|38.9%|43.1%|0.31%|
|forward_backward|evaluation|37.6%|40.2%|0.05%|

Training fit near99% with poor validation/evaluation supports overfitting or recording dependence. It does not isolate physiological drift from artifact or session confounds. More optimization alone is not justified. The next useful experiment is stronger regularization and explicit recording-shift augmentation with development-only selection, followed by fresh confirmation.

## Runtime improvements

Malformed EEG commands/tasks/probabilities clear movement and fail explicitly. Latched emergency stop discards incoming commands; resume clears stale external commands. Playback completion requests zero. UI reset/emergency-stop/source-switch invalidate pending load generations and stop replay. These improve execution safety, not neural decoding accuracy. Targeted bridge tests (three) and actual-recording replay parity test (one) pass. The initial full regression run passed150 tests; final full run after callback edits recorded separately in artifacts/frequency-regression-final.log. No experimental model deployed.


Final verification: all150 regression tests passed after the final callback edits (artifacts/frequency-regression-final.log,82.185s). Approximate working time: 8.0 minutes; see work-session.json.
