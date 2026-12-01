# EEG workspace implementation status

Implemented an embedded real-human EEG observation workspace in the existing interactive controls. It opens a weights-only PyTorch CNN and a compatible unilateral imagery EDF, uses the existing causal preprocessing and prediction functions, and replays the shared ProbabilityReplay gate. Displays four EEG channels in microvolts, instruction separately from prediction, probabilities, proposed command, position, and observation status. Start/pause/reset and JSON session logs are available. No robot commands are applied by this workspace.

Verification: actual participant 2 run12 recording and development-2-one_run-cnn-101.pt loaded; reset reproduced the first prediction; complete replay ended correctly; every applied command was zero. One integration test passed. Tk widget construction/render update passed. Example log: artifacts/eeg-workspace-smoke.json.

Launch: existing Open-Interactive-Microduck.cmd. New workspace is embedded beneath existing controls. Model/EDF file dialogs select local inputs. CPU inference is precomputed on load; displayed per-step timing is replay processing, NOT acquisition-to-inference latency.

UNFINISHED acceptance requirements: portable strict model package; raw streaming source contract and simulated transport faults; streaming block-size parity; complete UI interaction and screenshot evidence; laptop installation validation. Existing preprocessing validates channel order and sampling rate, but EDF physical-unit validation beyond the historical loader has not been added. No USB/wireless device support or live-ready claim. Do not describe this milestone as complete.

## Follow-up implementation
Robot state is now explicitly unmonitored by the EEG workspace; its output is disconnected from the robot. No hardcoded applied-stop assertion remains. Loading, preprocessing and inference execute on a background thread; generation IDs discard stale load results. Timing reports total inference and replay overhead separately.

Added model_package.export(checkpoint,destination) and load(folder): weights-only loading, SHA256 verification, architecture/state compatibility and manifest/weights configuration checks. Select weights.pt in an exported package to load its manifest automatically.

Added StreamingDecoder: continuous filter state, train-fitted normalization, causal 320-sample windows, 16-sample stride, electrode-only inference and shared original RestGate. Workspace loading uses this pipeline in 73-sample blocks. Disconnected, stale, malformed and nonfinite input latches disconnected with zero output until explicit reset. No physical adapter implemented.

Tests passed: actual-recording reset/completion integration; package export/load; block sizes16/73/640 match offline predictions within2e-6; reversed channels rejected; disconnect and stale-index behavior. Full visual acceptance, simulated transport UI, package export UI/CLI, bounded-memory streaming, switching fault coverage and deployment instructions remain outstanding. Streaming currently retains recording history and is suitable for bounded replay; do not claim long-running acquisition readiness. UI remains replay with background computation, not real-time hardware acquisition.
