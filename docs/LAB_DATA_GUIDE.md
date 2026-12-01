# Bringing your EEG recordings

The intake and offline personal-calibration path are prepared. Live amplifier/USB/wireless adapters remain device-specific and are not implemented. No raw recording automatically enables robot control.

Bring the original acquisition file plus: channel names in exact order and scalp positions, sampling rate, voltage units (or ADC conversion factors), reference and ground, device/export format, timestamps or sample counters, and timestamped task instructions. Do not discard raw data or rename electrodes to fit an existing model. Use a participant code rather than identifying personal details.

Copy lab-session-template into a new folder. Replace its example metadata and events with actual values. NPZ uses a numeric samples matrix and optional timestamps in seconds. CSV uses only numeric samples with explicit orientation. EDF uses MNE volts and exact source channel names. ADC counts require volts_per_count and offset_counts arrays. Bare binary is not self-describing: the device dtype, byte order, channel interleaving, gain and packet format are needed before adding an adapter.

From the project directory in PowerShell:

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m neuralduck.lab_intake 'C:\path\session' --output 'C:\path\validated-session'
```

Supported instruction names: rest, left_hand, right_hand, both_hands, both_feet. Events use integer start_sample/end_sample, end exclusive. They must not overlap. Missing timestamps are explicitly reported: intake cannot certify absence of dropped samples without them. Units and sampling-rate checks cannot prove the amplifier metadata is truthful. Flat channels and peaks are reported for review, not automatically repaired.

## Initial personal calibration

Start with rest/left-hand/right-hand imagery. Use separate training, validation and evaluation recordings from the same participant and montage. Record instruction timing with the acquisition software. Rest between imagery periods; vary instruction order. A trained supervisor should determine the acquisition protocol. The sample events file illustrates structure, not an approved lab protocol.

```powershell
.venv\Scripts\python.exe -m neuralduck.personal_calibration --train 'C:\path\train' --validation 'C:\path\validation' --evaluation 'C:\path\evaluation' --output 'C:\path\new-model'
```

This initial trainer supports160Hz only; intake accepts other rates but training rejects them until a validated adapter is available. It supports arbitrary ordered EEG channel counts using an own small3-band MLP, average rereference, causal8-30Hz filtering and2-second windows. Never interpolate or relabel channels silently. Reference/ground contacts are additional to EEG measurement channels. Training normalization uses training data only; validation selects weights; evaluation stays frozen. This creates a new model alongside existing ones. Bilateral training, continuous rest/transition scoring, live streaming parity and simulator acceptance are required next before robot activation. Do not call probabilities calibrated confidence.

## Verified now

Four intake tests passed: units/order, ADC conversion, gaps/nonfinite rejection, duplicate channels/bad events. Real public EEG intake dry-run: artifacts/lab-intake-verified/intake-report.json. A full three-recording public-data calibration dry-run is stored in artifacts/lab-calibration-dryrun/result; it checks software execution, not personal control readiness. No live hardware has been tested. The existing64-channel streaming decoder does not automatically accept your future cap or band.

The robot remains disabled for these new personal packages. Final path: validate intake, train/calibrate, score continuous held-out replay, verify simulator motion and stop behavior, then implement the chosen amplifier transport and physical robot connection.
