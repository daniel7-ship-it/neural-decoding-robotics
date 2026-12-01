# End-to-end neural-control sequence — 2026-11-09

Three deterministic repetitions used a fresh MuJoCo robot and saved synthetic decoders in each repetition. All steps used DemoRuntime.step, the existing virtual electrodes, causal feature window, command gate, and fixed locomotion policy. UI-equivalent select/emergency_stop/resume/request_reset methods drove intentions. The protocol was saved before the first rollout.

Result: all three repetitions passed every declared threshold.

| Movement | Mean late measured velocity (rep 1) | Command onset |
|---|---:|---:|
| forward | +0.082 m/s | 0.30 s |
| backward | -0.150 m/s | 0.20 s |
| left | +1.406 rad/s | 0.30 s |
| right | -1.370 rad/s | 0.40 s |

Sustained zero command after Rest: 0.30 s (forward), 0.30 s (backward), 0.40 s (left). Sustained physical stop: 0.86 s, 0.78 s, 0.76 s respectively. Emergency stop applied zero velocity during the latch, including an attempted movement; explicit Resume restored control. Reset snapshot showed zero policy history, empty neural windows, no pending command, Rest intention and cleared emergency latch. No falls.

The three repetitions are deterministic repeats of the same initial conditions and seeds. They verify reproducibility of this sequence, not generalization to new neural sessions, disturbances or people. Transition and stop results cover these durations and one scene.

A first analysis sampled reset state after one second and incorrectly reported nonzero policy action history; the initial results/events were preserved. The corrected snapshot is captured at the reset boundary before the next policy step. `request_reset` now uses the same runtime lock as the physics loop.

Reproduce from project root: `set PYTHONPATH=src` then `.venv\Scripts\python.exe -m neuralduck.sequence_check` and `.venv\Scripts\python.exe -m neuralduck.sequence_assess`. The current protocol, three full timestamped JSON traces, events, assessment and original analysis are in artifacts\end-to-end-sequence\c8cc9fbc99884102812530b0ddb1e9b0.

Five targeted tests passed across the runtime and stop-assessment files. Full regression was not repeated because the only production change was reset-request locking and reset-snapshot instrumentation; relevant runtime tests exercised it. Approximate focused work: 5 minutes.