# Five-seed transition verification

Seeds 301-305 passed every defined check. Evidence: artifacts\transition-sequence\20261109-114422 (protocol.json, manifest.json, trace-1.json through trace-5.json, events files, results.json, assessment.json, per-seed.csv).

Actual DemoRuntime controls exercised rest/forward/backward, direct reversals, left/forward/right/backward switches, emergency stop during backward, walking and turning requests while latched, explicit resume, and reset during movement. Each seed began with fresh default robot pose. Anatomy, electrode mixing, decoder weights and locomotion weights stayed fixed. Inputs passed through virtual electrodes and saved decoders; no direct velocity injection.

No falls or nonzero applied commands while latched. Every task change cleared pending commands, window and gate. Reset snapshot verified policy action zero, circuit rates zero, empty gate/window, cleared command/request, turn task and rest intention. Reset releases emergency stop per existing behavior.

Forward settled near +0.082 m/s; backward near -0.151 m/s. Left yaw about +1.37 to +1.42 rad/s, right about -1.35 to -1.37 rad/s. Movement command delays were 0.22-0.42 s. Sustained command stopping took 0.32-0.42 s; physical stopping took 0.70 s after forward and 0.90-0.92 s after backward. Individual results below:

seed,passed,failed_checks,forward_command_stop_s,forward_physical_stop_s,backward_command_stop_s,backward_physical_stop_s
301,True,,0.42,0.7000000000000001,0.42,0.92
302,True,,0.42,0.7000000000000001,0.42,0.92
303,True,,0.42,0.7000000000000001,0.32,0.9
304,True,,0.42,0.7000000000000001,0.42,0.92
305,True,,0.42,0.7000000000000001,0.32,0.9


Fixes: optional stochastic seed preserves original default; richer reset snapshots; cleared stale prediction/issued labels on switch/stop/resume. Corrected stopping summaries to require sustained stopping. New experiment timestamps measure from intention change rather than first completed sample (20 ms correction).

Verification: full regression 99 tests passed (artifacts/transition-regression-final.log). Focused tests also verify noise reproducibility with fixed anatomy/mixing, reset reproducibility, serialized controls during a blocked physics step, and scorer rejection of wrong direction, missed command, late stop, movement after stopping, and latched movement. Initial regression fixture incompatibility was corrected by retaining an optional default seed.

Files: src/neuralduck/interactive_demo.py; transition_check.py; transition_assess.py; transition_summary.py; tests/test_backward_runtime.py; test_runtime_synchronization.py; test_runtime_noise_seeds.py; test_transition_trace_rejection.py; this report and checkpoints.

Reproduce in PowerShell from repository:

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m neuralduck.transition_check
.venv\Scripts\python.exe -m neuralduck.transition_assess
.venv\Scripts\python.exe -m neuralduck.transition_summary
.venv\Scripts\python.exe -m unittest discover -s tests -p test_runtime_synchronization.py
.venv\Scripts\python.exe -m unittest discover -s tests -p test_transition_trace_rejection.py
.venv\Scripts\python.exe -m unittest discover -s tests -p test_runtime_noise_seeds.py
.\Open-Interactive-Microduck.cmd
```

Reproduction overwrites current experiment traces; copy the folder and redirect artifacts/transition-sequence-current.txt first to retain another run. Historical original sequence remains preserved.

Limitations: same anatomy, placement and initial pose; synthetic signals only. Physical direction onset zero during a switch can reflect existing motion, not instantaneous neural detection. Reversal inertia is visible; settled direction is tested. Synchronization is tested for deterministic serialized requests, not every possible schedule. Model weights unchanged. Simulator verified open with one panel/viewer and rest command zero.

Final verification: all five trace clocks are strictly increasing across physics reset; each trace contains exactly one distinct recorded noise seed. Compilation and focused scoring tests passed after final edits. Viewer shutdown exposed a Tk scheduling race; RuntimeError during the already-closing Tk shutdown is now caught alongside TclError. The final full regression run predates this small shutdown/display handling change; targeted runtime tests passed afterward. Approximate focused working time: 10 minutes, including inspection, implementation, rollouts, regression debugging and UI verification.
