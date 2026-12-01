# Validation-only rest-cost experiment

Completed 30 validation combinations: two tasks, three saved own-CNN seeds and five predeclared rest costs. No retraining, no RL and no model replacement. Separate evaluation runs scored only after validation selection. These are repeatedly inspected single-participant development recordings, not confirmatory data.

No candidate met rest occupancy <=5%, timely movement >=70%, both movement decision recalls >=50%, sustained stopping >=80%. The predefined fallback selected zero cost for both tasks; therefore evaluation outputs were unchanged from those selected unadjusted models. They remain unqualified and were not deployed.

| Task | Cost | Mean validation BA | Mean rest movement | Mean timely movement |
|---|---:|---:|---:|---:|
|turn|0|0.508|0.362|0.800|
|turn|0.5|0.483|0.238|0.711|
|turn|1|0.450|0.153|0.578|
|turn|1.5|0.419|0.108|0.578|
|turn|2|0.382|0.082|0.356|
|forward_backward|0|0.579|0.364|1.000|
|forward_backward|0.5|0.545|0.215|0.956|
|forward_backward|1|0.462|0.122|0.733|
|forward_backward|1.5|0.377|0.079|0.422|
|forward_backward|2|0.334|0.050|0.178|

Tests: three pass (zero-cost identity and direction-odds preservation; malformed inputs rejected; always-rest fails acceptance).

Limitations: costs transform uncalibrated scores, not calibrated confidence. Gate remains fixed .5. No long uninterrupted rest or hardware safety claim. No evidence of improved overall control.

Reproduction: PYTHONPATH=src .venv/Scripts/python.exe -m neuralduck.rest_cost. Artifacts: artifacts\rest-cost\4ae9d1a38b554936b809589aca20bf66

Next: change the signal representation inside our own model to preserve per-channel mu/beta power and spatial structure; compare with the same CNN under locked validation. More cost/threshold adjustment is not justified by these results.