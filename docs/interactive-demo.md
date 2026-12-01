# Interactive Microduck demo

Run `Open-Interactive-Microduck.cmd` from the project folder. It opens a control window and a separate native MuJoCo viewer. Use **Induce left**, **Rest**, and **Induce right**; a movement stimulus stays active until you choose another button. Left and right turn the duck in place. **Reset robot** returns it to its starting pose and rest stimulus. Close either window to stop the demo.

The demo loads the frozen `models/noise-diagnostic/noise-48-101.pt` checkpoint (“Broad-noise 48 · seed 101”); it does not train or tune a model. Each control update records 100 Hz virtual-electrode samples and forms mean/standard-deviation features from the latest 20 samples (200 ms). The 48 features go to the saved 48→32→3 MLP and its saved normalization. It predicts rest/left/right from electrodes alone. The existing two-decision movement gate, immediate rest on a rest prediction, 250 ms command expiry, and `velstand.onnx` locomotion policy remain in the path. UI refresh does not set yaw or robot actions.

These are simulated neural signals from a toy rate circuit and simulated virtual electrodes. Buttons provide a synthetic circuit stimulus; this is not real EEG, mind reading, or demonstrated brain control. Displayed probabilities are uncalibrated.

The control window reports the observed physics update rate. Physics control steps are paced at 50 Hz and decisions are made every 100 ms; rendering runs in the native MuJoCo viewer separately from the controls. The more detailed closed-loop plots remain available via `Open-Closed-Loop-Lab.cmd`.
