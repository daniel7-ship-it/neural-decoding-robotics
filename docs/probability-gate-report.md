# Frozen real EEG probability-gate experiment

Decision: no acceptable candidate on run8; original gate retained. No neural network, simulator default, locomotion policy or historical weights were changed. This is exploratory development-only evidence from previously inspected participants2-6.

Start recorded before inspection:2026-11-11 11:49:51 America/Chicago. Protocol and gate lock precede evaluation.

## Splits and selection

Ten existing personalized CNNs (seeds101/202, five participants) have checkpoint training_runs=[4] and training-window metadata exclusively from run4. Run8 selects the gate; run12 evaluates the locked choice. All64channels and original train-fitted preprocessing are retained. These are not eight-electrode results. Source hashes and model hashes are verified independently.

Only two candidates were considered: enter movement at0.65 or0.80, retain the same direction at0.50, immediately stop when rest probability>=0.50, otherwise keep two-decision confirmation and250msexpiry. The reference is the existing0.50 RestGate. Gates receive probabilities/timestamps/state only, never annotations or task schedule.

Prelocked qualification: timely movement>=50%,rest occupancy<=5%,established new rest events<=1/min,corrected sustained stopping>=80%. Choose highest validation balanced accuracy among qualifying candidates; otherwise retain the original. Evaluation criteria and response-delay limits are in protocol.json. An always-rest controller cannot qualify.

|Run8 validation metric|Original|Entry0.65|Entry0.80|
|---|---:|---:|---:|
|Gated balanced accuracy|36.69%|36.09%|36.45%|
|Timely movement|30.00%|21.33%|15.33%|
|Rest movement occupancy|16.04%|11.00%|5.95%|
|Established new rest events/min|9.30|5.13|2.10|
|Corrected sustained stopping|60.71%|74.29%|85.71%|

Neither candidate qualified. Consequently only the retained original gate was evaluated on run12; this is not a held-out candidate improvement. Run12 results:41.04%gated BA,47.33%timely movement,15.54%rest occupancy,4.37established new rest events/min,68.57%corrected sustained stopping. Selected/reference results are identical by design. These numbers are not directly comparable to the previous two-training-run experiments.

Per-participant seed-averaged paired tables (JSON/CSV) retain recalls, misses,wrong directions,occupancy,interruptions,rest carryover/early events,median/p95responder delays and no-responder counts. Full per-seed scores and raw classifier results are preserved. Gates do not change raw classifier accuracy.

## Probability diagnostics

On run12,26.37%of incorrect predictions still have maximum probability>=0.8. Correctness discrimination by maximum probability AUROC averages0.602; movement/rest AUROC from maximum movement probability0.631. Run8 values are0.581/0.576. These descriptive summaries indicate substantial overlap, not reliable confidence.

Mean multiclass Brier is0.719validation/0.673evaluation; five-bin descriptive ECE0.225/0.198. Reliability bins, probability quantiles by instructed class, pure/transition error strata and per-model summaries are saved. Overlapping decisions are dependent; these are not independent-trial confidence intervals. No calibration transform was fitted.

## Versioned stopping correction

rest_scoring.py explicitly supportsv1 (exact legacy output) andv2 (earliest all-zero suffix through rest end). V2 preserves first-zero delay separately, excludes partial initial rest, and retains carryover/new-activation definitions. Original rest_control.py remains unchanged, so historical verification is available.

Latest pure/mixed experiment rescored from saved commands into this experiment's corrected-transition folder, without modifying original files. Pure stopping38.57%->45.71%;mixed34.29%->36.43%. No other metric changed and this does not reverse its rejection. Legacy scores are checked against saved original scores before corrected results are written.

## Verification and software

One ProbabilityGate implementation is used by batch evaluation and the step/reset ProbabilityReplay engine. It does not accept labels. Tests cover causal prefixes, reset/completion/order, entry/retention/reversal/immediate rest, expired-command re-entry, invalid inputs, annotation boundaries, partial observation andv1compatibility. An expiry edge case was fixed: an expired direction cannot borrow the lower retention threshold to count a new entry confirmation.

Independent process verified all40saved traces against frozen-model probabilities, exact commands and scoring. New current gate code is rechecked against saved commands after the expiry fix. Models/recordings are hashed; no experimental model training or downloads occurred. Simulator and its defaults were not modified.

## Evidence and reproduction

Artifact directory:artifacts\probability-gate\5a14dcef3ff8407c8e5804b42650dc29

Important files:protocol.json,model-manifest.json,dataset-manifest.json,gate-lock.json,validation-results.json,evaluation-results.json,summary.json,probability-audit.json,calibration-descriptive.json,probability-separation.json,paired-participant-table.csv,independent-verification.json and corrected-transition/comparison.json. Saved NPZs contain probabilities,commands,times and scoring labels separately.

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m neuralduck.gate_development
.venv\Scripts\python.exe -m neuralduck.gate_verify
.venv\Scripts\python.exe -m neuralduck.gate_probability_audit
.venv\Scripts\python.exe -m neuralduck.gate_figures
.venv\Scripts\python.exe -m unittest discover -s tests -p test_probability_gate.py
```

Training-free gate_development creates a new unique experiment and selects only on run8. Reports/verification use artifacts/probability-gate-current.txt. gate_rescore creates a separate corrected-transition folder once and refuses overwriting it. Source snapshots and exact environment identity are saved alongside results.

## Next experiment and limits

These two fixed gate candidates did not solve the movement/rest tradeoff. They do not exhaust all possible gates. Current results favor improving signal discrimination before more threshold searches. One next experiment worth locking: train a separate binary rest-versus-movement detector on the existing training recordings, retain the existing directional decoder, and compare joint commands against the three-class baseline with proper recording separation and matched budgets. This is a hypothesis, not promised improvement.

No live EEG, personal headband, new brains or long uninterrupted idle periods were tested. Short inter-trial rest blocks remain short blocks. No candidate is promoted.

Implementation correction disclosure: the final independent check after the expiry fix found4changed commands in one initial candidate trace. Initial experiment471252110cbf4be29349f255caa244ae is preserved with its draft report and correction note. The corrected implementation was rerun in a new unique folder with identical predefined settings; gate selection was locked again on run8 before run12 evaluation. This is repeated development evidence, not fresh confirmation. The decision and rounded main metrics remain unchanged. All40corrected traces reproduce exactly, including recomputed run4-only normalization. Final regression126tests passed; nine targeted gate/scoring/replay tests pass.

Inherited dataset-manifest usage labels describe the historical experiment; split-index.json explicitly records current training/validation/evaluation roles.

Finish:2026-11-11T12:03:14.913817-06:00; actual focused elapsed:13.39minutes. Executed source snapshots preserved; future run metadata now records its actual run start rather than this task start.
