# Unified Microduck simulator — 2026-11-08

Use Open-Interactive-Microduck.cmd. The existing Microduck simulated neural controls window now has Left, Right, Forward, Backward, Rest, Emergency stop, Resume and Reset buttons. One MuJoCo viewer displays the duck. Switching turn/longitudinal mode clears pending commands, circuit history and gate. Two different three-class decoders serve the two modes; there is no five-class decoder.

Forward induced through toy circuit and trained supervised seed101 decoder yielded +0.30m/s command and +0.079m/s measured robot velocity in actual UI QA. Backward prediction was visible, applied0. Emergency stop applied0 and latched. Backward physics remains unsupported with tested negative commands. This is synthetic, not human EEG.

## Post-hoc reward comparison

| Seed | Model | Correct movement occupancy | Rest movement occupancy | New rest events |
|---:|---|---:|---:|---:|
|101|supervised|98.8%|0.4%|0|
|101|bandit|98.8%|0.3%|0|
|202|supervised|98.1%|0.3%|0|
|202|bandit|98.1%|0.3%|0|
|303|supervised|98.8%|0.4%|0|
|303|bandit|98.8%|0.4%|0|

These command metrics were added after raw classification results were viewed. They use the same saved electrode recording and the same gate implementation, but are exploratory. No reward model is enabled in the UI.

Two new runtime tests verified mode-switch clearing and emergency-stop latch. Actual UI checks observed all controls, forward motion, blocked backward, and emergency stop. Full regression result is in artifacts/unified-regression.log.

Still open: deeper backward-policy diagnosis; complete episode/latency/stop scoring for bandit; artifact-bound EEG validation and live recomputation; complete reset/expiry UI tests.