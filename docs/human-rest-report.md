# Rest-inclusive EEG experiment — completed 2026-11-06

## Result

More matched training recordings modestly improved raw neural classification, but did not establish better continuous movement/rest control. No model met the locked joint acceptance criteria. The human EEG model remains separate from the duck; synthetic replay and Luna's interactive demo are preserved.

Eight confirmation participants28–35 were evaluated on held-out run12 after development subjects2–6 selected one fixed gate. Each participant trained personalized models using run4 versus runs4+8. This is within-person cross-run evaluation, not zero-shot generalization to a new brain. Three CNN initialization seeds were averaged within participant before paired inference. The same 27,987-parameter PyTorch CNN architecture and40 full-batch updates were used in both arms. The second arm uses twice the samples and more computation; parameter count did not grow.

| Final metric | CNN one run | CNN two runs | LDA one run | LDA two runs |
|---|---:|---:|---:|---:|
| Raw three-class balanced accuracy |38.59%|41.20%|40.19%|42.23%|
| Gated three-class balanced accuracy |37.25%|38.69%|39.56%|41.17%|
| Movement within3 seconds |64.17%|63.33%|65.00%|78.33%|
| Rest occupied by movement commands |40.84%|38.25%|37.66%|44.72%|
| New established-rest events/minute |13.63|11.91|12.22|15.98|
| Timely sustained stopping |25.30%|23.21%|24.11%|16.96%|

CNN primary gated accuracy change: **+1.44 percentage points**, paired participant-bootstrap95% interval **−0.21 to+3.52**. Raw accuracy improved+2.61points [+.55,+4.99]; pure-window raw accuracy improved+4.06points [+.68,+7.32]. These secondary intervals are unadjusted. The primary interval includes zero and gain is below the predefined5-point target. Chance is33.33% for this three-class task; earlier binary results are not comparable.

Two-run CNN responder median/p95 delay was1.90/3.76seconds versus1.70/3.40seconds. Misses were30 versus36 of120 episodes, averaged across seeds; delay summaries exclude misses. Wrong-direction episode fractions were45.83% versus45.28%. Better raw classification did not solve transitions, false rest commands or sustained stopping. Matched LDA remained stronger on balanced accuracy, while two-run LDA increased rest occupancy.

## Method and boundaries

Inputs are causal64-channel electrode windows (2seconds,100ms decisions), never hidden neural states, target errors or intention labels. Annotation labels supervise training and score frozen evaluation only. Training normalization is fitted using runs4 or4+8, never run12. Fixed gate threshold0.50 was selected from development only; no candidate qualified for the development movement/rest criteria, so the locked fallback maximized development balanced accuracy. No confirmation tuning, participant exclusions, architecture sweep or RL was performed.

Rest includes120 T0 blocks, each4.1–4.2seconds:479.3seconds total observed rest and255.3seconds established rest after a2-second transition allowance. These are short blocks, not uninterrupted long rest. Carryover, early new activations and established-rest activations are separate. A stop must begin within1second and stay stopped through the entire remaining rest interval; partial initial rest is excluded from stopping eligibility. The report separately gives eligible stop counts and the subset entering rest while moving.

A pre-training attempt aborted on unlabelled EDF EOF padding. Its evidence is retained without weights/results. The revised protocol, locked before fitting, records up to1second unlabelled trailing padding without inventing a rest label; larger/internal gaps fail. Final sources contain9.3seconds such padding outside annotated evaluation. All annotated data and all eight participants remain included. Real preprocessing parity matched the historical loader exactly on six development EDFs. One fixed development label-shuffle control gave31.53% held-out accuracy, near three-class chance; it is not a formal permutation test. Cue, eye/muscle artifacts and instructed-rest compliance remain unresolved confounds.

## Deliverables and reproduction

Current artifact directory: `artifacts/human-rest/6d35dacdca3644a19105a743298c63a1/` (also recorded by `artifacts/human-rest-current.txt`). It contains protocol/source locks, complete source and model manifests,78 saved CNN weights,26 LDA artifacts,104 continuous prediction/command traces, training curves, metrics, paired summary, independent verification, licenses, HTML and four figures. A transient development shuffle-control model has saved losses/predictions, not a checkpoint. New source downloads were24 EDFs,61,726,944bytes. No new packages or paid services were needed.

Open `Open-Rest-Inclusive-EEG-Report.cmd` to regenerate the saved HTML and print its path. It never opens the desktop browser or trains. To reproduce checks from the project directory:

```powershell
$env:PYTHONPATH = 'src'
.\.venv\Scripts\python.exe -m neuralduck.human_rest_experiment verify
.\.venv\Scripts\python.exe -m neuralduck.human_rest_evidence
.\.venv\Scripts\python.exe -m neuralduck.human_rest_report
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Training implementation is `src/neuralduck/human_rest_experiment.py`; original protocol preparation/execution commands were its `initialize`, `develop`, then `final` phases. Development/final start guards intentionally reject rerunning this completed experiment. Report generation is independent of training. Do not remove guards or relabel inspected participants as fresh.

## Requirement-to-evidence

| Requirement | Evidence |
|---|---|
| Protocol before fits; development gate before confirmation download | protocol.json, source-lock.json, development-started.json, gate-lock.json, final-started.json; aborted initial experiment preserved separately |
| All recordings/splits/boundaries/weights preserved | development/final-manifest.json, development/final-artifact-manifest.json, checkpoint metadata and every trace |
| Electrode-only causal input, training-only fitting, run separation, rest transitions | tests/test_human_rest.py; preprocessing-parity.json; artifact boundary tests |
| Actual saved weights reproduce outputs | independent-verification.json:104 models, max probability error0.0, exact commands/window order/labels/quality/scoring |
| Regression and artifact coverage | artifacts/human-rest-regression-tests.log:66 tests passed; latest artifacts/human-rest-artifact-tests.log:5 passed10.847seconds; targeted7 passed |
| Joint metrics, seed-aware paired analysis, failures exposed | summary.json, final-results.json, report.html, four PNGs; all predefined joint criteria false |
| Usable launcher and honest UI scope | actual launcher regeneration/resource-hash test; ui-check.json; four saved figures visually inspected |

The in-app browser returned `Browser is not available: iab`. No Edge or other desktop-browser fallback was used. Browser interaction/render acceptance remains explicitly pending; static resource links, report regeneration and local figures were checked. This limitation does not change saved scientific results.

New implementation files: eeg_stream.py, rest_control.py, human_rest_experiment.py, human_rest_report.py, human_rest_evidence.py under src/neuralduck; two human-rest test modules; report launcher; protocol/report/current docs. Historical pipeline/model files remain intact.

## Recommended next decision

Do not promote these models to live control or RL. First use already-inspected development recordings to diagnose transition errors, cue/artifact dependence and participant recording differences, then propose one bounded change. A larger network or simply adding channels is not justified. Subjects1–35 are now inspected; any later confirmation needs newly reserved data and a separately locked protocol. More matched data showed a modest raw classifier benefit, with insufficient evidence of useful gated control and persistently high rest costs.
