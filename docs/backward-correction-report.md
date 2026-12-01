# Backward locomotion correction — 2026-11-08

The fixed v8 policy CAN walk backward in our simulation. Earlier tests at -0.05/-0.15/-0.3 were insufficient to establish incapability. A prewritten six-trial protocol compared forward+0.3 and backward-0.4 at yaw0/±0.1. Backward measured -0.1510 to-0.1522m/s, no falls, upright>=0.9968, stopping speed<0.000213m/s. This is evidence of command-dependent gait activation, not a demonstrated analytic dead-zone threshold. No weights changed; no replacement policy or training needed.

Unified decoder backward output now requests-0.4m/s and application no longer clamps negative velocity. Button still only stimulates circuit. Forward remains+0.3. Runtime physics and UI state now share runtime.lock, with viewer.lock nested consistently; reset clears previous policy action/command. New actual-physics runtime test verifies rest decoder overrides a backward intention, predicted backward reaches adapter, emergency latch and resume.

Official manifest pins v8 to3750776 /0045i2si@2749. Local reference observations use gyro, projected gravity, relative joint position, joint velocity, last action, command; our adapter uses this order. Upstream velocity config permits[-0.4,0.4]. These comparisons did not reveal an ordering/sign defect; complete upstream-reference parity has not been executed. Model and source hashes retained with results. Full forward-stop-backward sequential traces and exhaustive interleaving tests remain incomplete.

Launch Open-Interactive-Microduck.cmd, click Induce Backward, then Rest. Synthetic signals only; human EEG actuation remains separate. See artifacts/backward-diagnosis-current.txt and artifacts/backward-regression.log.
