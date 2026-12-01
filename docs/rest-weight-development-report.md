# Rest-weighted real EEG development experiment

Decision: do not promote the candidate. All five participants failed the joint movement/rest acceptance criteria. No default model changed.

Previously inspected PhysioNet participants2-6; personalized train runs4+8, development evaluation run12,64channels,160Hz,causal8-30Hz filtering,2s windows and100ms decisions. Seeds101/202,40 full-batch updates,27987 parameters. The one intervention doubled the existing class-balanced rest loss weight. Gate fixed at0.5, two consecutive decisions and250ms expiry. No data downloaded, no locomotion training. This is development-only cross-run evaluation, not untouched confirmation.

| Model | Gated BA | Raw BA | Rest movement occupancy | Timely movement | Established rest events/min | Sustained stopping |
|---|---:|---:|---:|---:|---:|---:|
|reference|40.86%|43.93%|21.94%|54.67%|10.60|38.57%|
|rest_weighted|37.69%|38.74%|2.16%|21.33%|1.32|90.71%|
|lda|41.21%|41.73%|37.48%|86.67%|19.58|14.29%|

Seed means are averaged within participant, then participants weighted equally. Per-participant paired changes are in summary.json. No overlapping-window confidence interval is presented.

Movement recall fell from21.3%/23.2% to8.4%/6.8% for left/right. Five of ten candidate models had no correctly detected movement episodes, so responder-only delays must not be read as an overall speed improvement. Candidate responder median delay averaged2.07s versus1.66s reference; these averages exclude models without responders. Complete misses and per-episode delays remain in results.json.

Error diagnostics: reference raw BA53.4% on pure windows versus33.8% at transitions; candidate42.5% versus34.7%. Quality-pass coverage differs sharply across participants, including one with no passing windows. Quality strata have different class mixes and must not establish an artifact cause or justify excluding people. Rest blocks are brief inter-trial T0 intervals, not long uninterrupted idle recordings. Carryover, early and established new rest activations remain separate.

Audit: bilateral both-hands/feet models exist, but their small-channel CNN missed most movements. This experiment selected the more mature unilateral continuous pipeline and its reproducible two-run reference. Binary historical results are not comparable to this three-class rest-inclusive task. Synthetic circuit decoding remains separate.

Verification:25 saved models independently reproduced exact probabilities, commands and scoring. New references checked so far match historical two-run CNN weights and normalization exactly. Seven existing continuous EEG tests, one pipeline test, loss intervention/reference equivalence test and manifest/artifact test passed. New final source uses an explicit trainer instead of dynamic source adaptation; original executed implementation is preserved as implementation.py, and execution.json records its source hash. Training curves saved in checkpoints/results.json and training-curves.png. comparison.png visually inspected.

Artifacts: artifacts\rest-weight-development\20261109-120506

Contains protocol.json, audit.json, dataset-manifest.json, split-index.json, saved .pt/.joblib models, trace NPZs, training curves/losses, results.json, summary.json, command-detail.json, error-strata.json and independent-verification.json. Checkpoints reference the complete dataset and protocol hashes.

Reproduce in PowerShell:

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m neuralduck.rest_weight_development
.venv\Scripts\python.exe -m neuralduck.rest_weight_summary
.venv\Scripts\python.exe -m neuralduck.rest_weight_verify
.venv\Scripts\python.exe -m neuralduck.rest_weight_errors
.venv\Scripts\python.exe -m neuralduck.rest_weight_figures
.venv\Scripts\python.exe -m unittest discover -s tests -p test_rest_weight_development.py
.venv\Scripts\python.exe -m unittest discover -s tests -p test_rest_weight_artifacts.py
```

Rerunning training overwrites the current experiment files; first copy the artifact folder and redirect artifacts/rest-weight-development-current.txt to preserve another run. Existing historical experiments remain unchanged.

Recommended next experiment: train on causal transition-containing windows from training recordings, comparing against pure-window training with unchanged validation/test recordings and gate. Do not increase network size or add more participants before testing that specific train/evaluation mismatch. Later confirmation needs genuinely reserved participants/sessions; real headband use will also require personal calibration and continuous rest recordings with the actual montage.

Simulator: one existing viewer/control pair remains open but minimized. UI observation could not inspect the minimized window; no movement commands were sent or runtime changes made in this milestone.
Additional sanity: fixed training-label shuffle raw BA32.94%, near33.33% chance; descriptive single control only. Saved shuffle weights/trace/protocol. report.html and both figures generated from saved results; local references verified and figures visually inspected. Browser rendering not verified. Artifact hashes cover all saved comparison and sanity models/traces.

Timing: 9.9 minutes from protocol lock to final evidence update, plus preceding repository inspection. Exact total start was not separately captured; see working-time.json. This is not an exact15-minute timer claim.
Final summary explicitly rejects an always-rest candidate; focused regression confirms this. No validation selection was performed: the fixed loss intervention and fixed gate were assessed on already-inspected development recordings.
