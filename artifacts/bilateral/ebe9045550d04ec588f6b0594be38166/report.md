# Bilateral EEG development comparison

Prerecorded imagined both hands maps to backward; both feet to forward. These assignments do not decode literal walking-direction thoughts.

| Montage | Model | Raw BA | Gated BA | Timely movement | Rest movement occupancy | Sustained stop |
|---|---|---:|---:|---:|---:|---:|
|eight|cnn|40.4%|34.8%|7.1%|1.0%|94.8%|
|eight|lda|41.7%|41.1%|69.3%|36.2%|15.7%|
|full|cnn|39.8%|37.8%|44.9%|23.1%|41.9%|
|full|lda|40.6%|39.8%|60.0%|36.6%|25.7%|

Seeds averaged within each participant, then five participants weighted equally. Individual results, confusion matrices, recalls, response delays, carryover, new rest events, occupancy and interruptions are retained in results.json. This is exploratory development evidence, not new-person confirmation. Short rest blocks do not establish idle reliability.

Physics: positive 0.3 m/s commands produced approximately 0.08 m/s measured forward velocity across three orientations, without falls, followed by successful stopping. Negative commands at -0.15 and -0.3 m/s did not produce useful backward walking. No policy weights changed.

Demonstration: predictions only; robot actuation is disabled because backward locomotion failed. Launch Open-Human-EEG-Predictions.cmd. It continuously shows the complete evaluation trace, recorded instruction, predictions, gated action and errors, with stop/reset.

Eight-channel data select FC3/FCz/FC4/C3/Cz/C4/CP3/CP4 before average reference. Additional physical reference/ground contacts would still be needed. Laboratory electrodes do not establish dry-band performance.

Reproduce: PYTHONPATH=src; .venv/Scripts/python.exe -m neuralduck.bilateral_experiment (new immutable experiment); verify saved current artifacts with -m neuralduck.bilateral_verify.

Limitations: no real band, no live EEG, no decoded robot movement, no uncertainty intervals in this report, no validation-loss curves or GUI interaction verification yet.
Verification update: all 40 checkpoints independently reloaded in a fresh process with the original two Torch threads. Probabilities match within1e-7; commands and complete scoring match exactly. Source hashes, protocol hash and complete dataset manifest references verified. Three new targeted pipeline tests pass (causal samples, input contract, real loader channel isolation/cache/metadata), in addition to the earlier 89-test regression. Native Tk rendering/timer smoke check passed; manual visual/control interaction QA remains pending.
