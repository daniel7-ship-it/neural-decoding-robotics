# Human EEG reward-driven adaptation

Completed 15 REINFORCE contextual-bandit fine-tunes: five previously inspected participants, three sampling seeds each. Existing own CNN feature extractor fixed; final classification head updated for 30 minibatches from run4. Run8 validation and run12 evaluation frozen; no selection or threshold tuning. Original checkpoints preserved; candidate rejected and not deployed.

| Metric | Original | RL |
|---|---:|---:|
| Gated balanced accuracy |40.96%|38.75%|
| Movement occupancy during rest |10.11%|3.16%|
| Timely movement episodes |44.00%|30.67%|
| Left decision recall |12.64%|6.24%|
| Right decision recall |20.35%|13.17%|

RL reduced unwanted movement but worsened movement detection. It did not improve joint control. Means average three seeds within five equally represented participants; seeds are not independent subjects. These are exploratory results on previously inspected data, not fresh confirmation. Run4 was also used by the original supervised model; this is additional adaptation exposure, not a compute-matched supervised comparison. No physical environment feedback: recorded intention labels supply scalar rewards only; inference accepts electrodes. No claim of improved robot control or continuous long-rest safety.

Two tests passed: reward priorities and nonzero policy-gradient weight update. Checkpoints are reloaded before scoring. Full reloaded-vs-in-memory numerical parity and independent rescoring remain limitations. All seeds, losses, rewards, KL curves, predictions and sample endpoints saved under artifacts\human-rl\9db362a327ba4b6797625aaed5a35d89. Protocol written before training; source hash and recording manifest included. No UI or locomotion weight changes.

Reproduce: set PYTHONPATH=src, then .venv\Scripts\python.exe -m neuralduck.human_rl (creates new experiment). Test with python -m unittest discover -s tests -p test_human_rl.py.

Recommended next experiment: matched additional supervised updates versus bandit updates, including weaker rest penalties chosen on development validation only. First improve supervised movement discrimination; avoid making the decoder always stop.
