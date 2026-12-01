# Covariance EEG experiment — completion 2026-11-06

The bounded experiment executed on2026-11-04 did not improve the decoder. Completion resumed from saved models/results; no scientific training, final evaluation rerun or data downloads occurred during the2026-11-06 completion. Small deterministic training fixtures in unit tests are tests, not new EEG experiments.

## Matched final results

Five participants23–27 were absent from the recorded pre-download inventory and were downloaded only after the development selection lock. They each supplied run4 training, run8 validation and run12 final evaluation. This tests personalized cross-run decoding on new people, not zero-shot transfer across people or across days. These participants are now inspected and must not be called fresh again.

| Decoder | Mean balanced accuracy | Left recall | Right recall |
|---|---:|---:|---:|
| mdm | 49.29% | 50.00% | 48.57% |
| bandpower_lda | 58.39% | 67.14% | 49.64% |
| time_cnn | 52.62% | 44.29% | 60.95% |

- mdm minus bandpower_lda: -9.11 percentage points; participant-bootstrap95% interval [-17.86, +0.71].
- mdm minus time_cnn: -3.33 percentage points; participant-bootstrap95% interval [-12.44, +4.05].

The selected covariance method failed all joint improvement criteria. It predicted one class for4/5 final people. No method is promoted into the duck or labeled a reliable teacher. Neural baseline weights were trained for matched comparison onNov4; this did not establish improved neural weights. The58.39% LDA result is on a different cohort from the older57.32% result, so that numerical difference is not an algorithmic improvement claim.

## Why this family, what was reused

Existing CNN curves showed training loss near zero while validation loss rose, consistent with small-data overfitting (about15 training trials/person). Channel-wise power omits relationships across electrodes. A bounded covariance-family test was therefore justified without changing reference, filter, montage or timing.

New free tool: pyRiemann0.12, supplying Ledoit–Wolf covariance estimation, Riemannian means/distances and tangent-space projection. Two fixed candidates (MDM and tangent-space logistic regression) were compared on development people2–6. MDM won run8 validation62.68% versus57.14%, so it was locked before the fresh cohort download. No final tuning occurred. Band-power LDA and the unchanged27,970-parameter time CNN (seeds101/202/303,60 updates, validation-loss checkpoint) received identical trials and preprocessing.

Sources: [official pyRiemann motor-imagery example](https://pyriemann.readthedocs.io/en/latest/auto_examples/biosignal-mi/plot_single.html), [MDM API](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.classification.MDM.html), [tangent-space API](https://pyriemann.readthedocs.io/en/latest/generated/pyriemann.tangentspace.TangentSpace.html), [MNE example](https://mne.tools/stable/auto_examples/decoding/decoding_csp_eeg.html). Installed MNE, pyRiemann and scikit-learn license texts are saved in the experiment licenses directory. Only pyRiemann and two small array-api helper packages were added; base NumPy/Torch/MNE versions were preserved. requirements-covariance.txt pins these additions. No upstream algorithm source was copied; installed library APIs are used.

[ConnectomeEngine](https://github.com/Interintel/ConnectomeEngine) was revisited using its primary source. It implements forward weighted-threshold C.elegans dynamics, not an EEG inverse decoder or a qualified teacher. Signed weights/event accumulation are simulation ideas, not evidence of decoding ability. UDP transport is not evidence of scalable AI. No root license was visible in the inspected listing, so no code was imported/executed under an assumed license. The exact inspected source hash and lines are in connectome-review.json. LinkedIn/account actions were unnecessary and none were taken.

## Diagnostics and limits

- Development label-shuffle mean49.79% across25 fixed fits; descriptive negative control, not a formal permutation test.
- Shared within-window time permutation changed covariance probabilities by at most3.67e-13, as expected for this representation.
- First-window sample covariances had rank63 after average referencing; shrinkage produced positive eigenvalues. Common-mode residual ratios were around1.8e-8 to3.6e-8.
- All final people/trials were scored. Quality-pass coverage was0%,0%,100%,100%,0% for subjects23–27; the conservative any-channel flag does not prove every flagged trial unusable.
- Posthoc mean-covariance run-shift/class-centroid-separation ratios were7.96,7.52,1.16,3.30,1.68. This is consistent with recording changes dominating weak class separation, but is not a causal diagnosis and did not adapt the decoder.
- Cue location, eye/muscle artifacts and class-correlated power remain possible confounds. No rest class, continuous human control, neural mapping or brain-upload capability was evaluated.
- Five people give unstable uncertainty. Seeds were averaged within each person before10,000 participant-bootstrap draws (seed712); windows/seeds were not treated as independent people.
- Reported CPU inference durations include feature extraction and, for the convenience CNN loader, model construction/weight loading. These are offline batch times, not live acquisition-to-command latency.

## Evidence and verification

Experiment folder: artifacts/covariance-benchmark/066c9811fac14097ae9971d3d7ed1e93/.

| Requirement | Evidence |
|---|---|
| Protocol before training | protocol.json, docs/covariance-protocol.json |
| Bounded development selection before final download | selection-lock.json with protocol/source hashes; final-started.json; pre-download inventory |
| Complete dataset/artifact provenance | development/final-manifest.json, artifact-manifest.json, per-checkpoint metadata and hashes |
| Saved trained comparators |30 CNN and25 statistical checkpoints across development/final, preserved independently |
| Exact saved inference |55 checkpoints independently verified; maximum probability error0.0; independent-verification.json |
| No final retuning | final rerun guard tested; source hashes match lock; final-results.json preserved |
| Meaningful tests |7 targeted tests passed, including train-only normalization/reference, input rejection, SPD, temporal invariance, reload, no fitting at inference, actual report launcher, final rerun refusal |
| Full regression |54 tests passed in34.296s; artifacts/covariance-regression-tests.log |
| Fresh-process verification | artifacts/covariance-verification.log; no fit path |
| Saved report regeneration | Open-Covariance-EEG-Report.cmd --no-open; model/results/protocol hashes unchanged; all local links/anchors/resources checked |
| Source/filter/artifact diagnostics | development/final-diagnostics.json, posthoc-audit.json, quality-stratified.json |
| Source and licenses | environment.json, library-source-audit.json, licenses/, connectome-review.json |
| Plot inspection | final-comparison.png and diagnostics.png directly viewed; labels/legends readable |
| Browser QA | Verified the report overview, results, and tables. Navigation, expandable sections, and downloads were outside the completed checks. |

No claimed winner, new RL/controller integration or automatic selector promotion. Existing Microduck tools, Luna's native interactive demo and all historical weights/results were preserved.

## Launch and reproduce without training

Open **Open-Covariance-EEG-Report.cmd**. Use --no-open to regenerate without opening any desktop browser; open the generated HTML in a browser.

PowerShell from the project directory:

```powershell
$env:PYTHONPATH='src'
.\.venv\Scripts\python.exe -m neuralduck.covariance_experiment artifacts/covariance-benchmark/066c9811fac14097ae9971d3d7ed1e93 verify
.\.venv\Scripts\python.exe -m neuralduck.covariance_report artifacts/covariance-benchmark/066c9811fac14097ae9971d3d7ed1e93
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Do not rerun final training. The final guard intentionally refuses it. A future experiment needs a separately reviewed protocol and new artifacts.

## Signal-diversity recommendation — proposal only

Read-only audit:73 local recordings from27 people contain4509seconds of T0 task rest, but no T0 block longer than4.2seconds. Existing labels exclude this rest class. More unrelated tasks/channels would not automatically help. Prefer more matched rest-inclusive recordings: keep a rest/left/right neural task fixed and compare run4 training with run4+8, holding run12 out.

The proposed split,40-update CPU budget, matched statistical baseline, continuous causal scoring, joint movement/rest criteria and participant uncertainty are in signal-diversity-next-experiment.md. Development2–6 is previously inspected; prospective final28–35 remains review-only and not downloaded. Rest intervals are short and cued; do not claim long-uninterrupted-rest reliability. No new training/downloads occurred for this proposal. Root review must precede the next phase.
