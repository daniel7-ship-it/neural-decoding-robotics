# Decoder decomposition — 2026-11-07

Saved development predictions only; no training or default threshold changes. Baseline/dropout/LDA continuous command sequences and complete scoring reproduce exactly from saved probabilities for all35 development configurations. Calibration bins corrected to be disjoint at boundaries.

Baseline movement/rest balanced accuracy60.98%, dropout59.24%. Annotation-conditioned left/right57.94% versus58.39%. Mean maximum probability65.79% versus50.24%; dropout reduces confidence much more than discrimination. ECE is descriptive and distribution-dependent, not proof of dependable confidence. No calibrated controller is established.

Report: artifacts/dropout-development/a6b57e69beda45cea870ee0817286008/decomposition/report.html. Launcher Open-Decoder-Diagnostics.cmd regenerates without training/browser. Saved metrics include stable/transition breakdowns, correct raw movements suppressed, wrong raw commands retained, and fixed threshold tradeoffs. No threshold was selected.

Remaining: source/model binding audit, fresh-process electrode-through-command validation, transition direction/time plots, training-run binary metrics, independent report-resource tests. These remain incomplete rather than externally blocked. Recommended next training proposal is a compact EEG spatial-temporal representation, with matched compute/data and locked development criteria; no training authorized by this report itself.
`nVerification follow-up: calibration-bin boundary and wrong-command tests pass (3 focused tests). Full regression log artifacts/decomposition-regression.log; added boundary tests were run separately after suite start. Tradeoff figure inspected locally. No browser opened.
