"""Interactive synthetic-signal Microduck demo using a saved electrode decoder.

Buttons stimulate the toy circuit. The decoder receives only causal electrode
windows; its gated, expiring command drives the existing fixed locomotion policy.
"""
from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk

import mujoco
import mujoco.viewer
import numpy as np
import torch
from torch import nn

from .closed_loop import CommandGate, ContinuousCircuit, DT
from .demo import RESEARCH, ROOT
from .microduck import MicroduckPolicy, create_simulation
from .neural import effective_command, VelocityCommand


CHECKPOINT = ROOT / "models/noise-diagnostic/noise-48-101.pt"
DT_SAMPLE = .01
WINDOW_SAMPLES = 20
DECISION_STEPS = 5  # 100 ms at the 50 Hz physics control rate.
COMMAND_TTL = .25
LABELS = ("rest", "forward", "backward")


class SavedElectrodeDecoder:
    """Small verified loader for the saved 24-electrode feature checkpoint."""

    def __init__(self, path: Path = CHECKPOINT):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != [48, 32, 3]:
            raise ValueError("Expected the saved 48â†’32â†’3 electrode checkpoint")
        if not torch.equal(checkpoint["mean"], checkpoint["mean"].reshape(48)):
            raise ValueError("Invalid checkpoint normalization shape")
        self.mean = checkpoint["mean"].numpy().astype(np.float32)
        self.scale = checkpoint["scale"].numpy().astype(np.float32)
        if self.mean.shape != (48,) or self.scale.shape != (48,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("Invalid checkpoint normalization")
        self.model = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 3))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.name = "Broad-noise 48 Â· seed 101"

    def predict_proba(self, electrode_features: np.ndarray) -> np.ndarray:
        x = np.asarray(electrode_features, dtype=np.float32)
        if x.shape != (48,) or not np.isfinite(x).all():
            raise ValueError("Expected 48 finite electrode features")
        with torch.inference_mode():
            p = self.model(torch.from_numpy(((x - self.mean) / self.scale)[None, :])).softmax(1)
        return p.numpy()[0]


def causal_feature_window(samples) -> np.ndarray | None:
    """Mean and SD over exactly the latest 20 observed samples (24 channels)."""
    if len(samples) < WINDOW_SAMPLES:
        return None
    window = np.asarray(list(samples)[-WINDOW_SAMPLES:], dtype=np.float32)
    if window.shape != (WINDOW_SAMPLES, 24) or not np.isfinite(window).all():
        raise ValueError("Expected a finite causal 20Ã—24 electrode window")
    return np.r_[window.mean(0), window.std(0)].astype(np.float32)


class DemoRuntime:
    def __init__(self, model, data, robot, decoder):
        self.model, self.data, self.robot, self.decoder = model, data, robot, decoder
        self.lock = threading.Lock()
        self.emergency_stopped = False
        self.intent = 0  # rest=0, induce-left=1, induce-right=2
        self.reset_requested = False
        self.running = True
        self.tick = 0
        self.stream = ContinuousCircuit(seed=42, session=203, noise=.5)
        self.samples = deque(maxlen=WINDOW_SAMPLES)
        self.gate = CommandGate(threshold=.18)
        self.command = None
        self.probabilities = np.array([1., 0., 0.])
        self.prediction = "warming up"
        self.issued = "REST"
        self.applied = (0., 0., 0.)
        self.latest_electrodes = np.zeros((24,), dtype=np.float32)
        self.last_decision_time = 0.
        self.started = time.perf_counter()
        self.steps = 0

    def request_reset(self):
        self.reset_requested = True

    def _reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.robot.reset()
        self.intent = 0
        self.stream = ContinuousCircuit(seed=42, session=203, noise=.5)
        self.samples.clear()
        self.gate = CommandGate(threshold=.18)
        self.command = None
        self.probabilities = np.array([1., 0., 0.])
        self.prediction = "warming up"
        self.issued = "REST"
        self.applied = (0., 0., 0.)
        self.tick = 0
        self.last_decision_time = 0.

    def step(self, viewer):
        started = time.perf_counter()
        with viewer.lock():
            if self.reset_requested:
                self._reset()
                self.reset_requested = False
            # UI buttons only set this synthetic stimulus. Labels are not sent
            # to the decoder, which receives the recorded electrode features.
            stimulus = {1: 1., 2: -1.}.get(self.intent, 0.)
            sim_now = self.data.time
            # Apply only the previously issued command to this physics interval.
            # The recording gathered below can issue a command for the next one.
            candidate = effective_command(self.command, sim_now)
            self.applied = (candidate[0] if candidate[0] > 0 else 0., 0., 0.)
            if self.emergency_stopped:self.applied=(0.,0.,0.)
            self.robot.step(self.applied)
            for offset in (0., .01):
                self.latest_electrodes = self.stream.sample(stimulus, sim_now + offset)
                self.samples.append(self.latest_electrodes.copy())
            if (self.tick + 1) % DECISION_STEPS == 0:
                features = causal_feature_window(self.samples)
                if features is not None:
                    self.probabilities = self.decoder.predict_proba(features)
                    prediction = int(np.argmax(self.probabilities))
                    self.prediction = LABELS[prediction]
                    signed_drive = 1. if prediction == 1 else -1. if prediction == 2 else 0.
                    gated = self.gate.update(signed_drive, self.data.time)
                    vx = .3 if gated.yaw_rate > 0 else -.3 if gated.yaw_rate < 0 else 0.
                    self.command = VelocityCommand(self.data.time, vx, 0., 0., float(self.probabilities.max()), self.data.time + COMMAND_TTL, LABELS[prediction])
                    self.last_decision_time = self.data.time
                    self.issued = "FORWARD" if self.command.vx > 0 else "BACKWARD (actuation unavailable)" if self.command.vx < 0 else "REST"
            self.tick += 1
            self.steps += 1
            viewer.sync()
        return max(0., DT - (time.perf_counter() - started))


def run(seconds=3600):
    torch.set_num_threads(1)
    experiment = ROOT / (ROOT / "artifacts/synthetic-bandit-current.txt").read_text().strip()
    decoder = SavedElectrodeDecoder(experiment / "supervised-101.pt")
    decoder.name = "Synthetic forward/backward supervised · seed101"
    scene = RESEARCH / "src/mjlab_microduck/robot/microduck/scene.xml"
    model, data, bam = create_simulation(scene)
    robot = MicroduckPolicy(model, data, bam, ROOT / "models/velstand.onnx")
    runtime = DemoRuntime(model, data, robot, decoder)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = .7, 135, -20

    root = tk.Tk()
    root.title("Microduck Â· simulated neural controls")
    root.geometry("520x650")
    root.minsize(480, 620)
    root.configure(bg="#101a28")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background="#101a28")
    style.configure("TLabel", background="#101a28", foreground="#edf3fa", font=("Segoe UI", 11))
    style.configure("Title.TLabel", font=("Segoe UI", 21, "bold"), foreground="#ffffff")
    style.configure("Muted.TLabel", foreground="#a9bbce", font=("Segoe UI", 10))
    style.configure("State.TLabel", font=("Segoe UI", 14, "bold"), foreground="#8ce0bd")
    style.configure("TButton", font=("Segoe UI", 12, "bold"), padding=11)
    style.configure("Horizontal.TProgressbar", troughcolor="#26374b", background="#53c7ae")
    frame = ttk.Frame(root, padding=22)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Microduck control", style="Title.TLabel").pack(anchor="w")
    ttk.Label(frame, text="Toy neural circuit â†’ virtual electrodes â†’ saved decoder â†’ robot", style="Muted.TLabel").pack(anchor="w", pady=(3, 4))
    ttk.Label(frame, text="Simulated neural signals only Â· not real EEG or mind reading", style="Muted.TLabel").pack(anchor="w", pady=(0, 14))

    controls = ttk.Frame(frame)
    controls.pack(fill="x", pady=(0, 16))
    for col in range(3):
        controls.columnconfigure(col, weight=1)
    def induce(value):
        runtime.emergency_stopped=False
        runtime.intent = value
    ttk.Button(controls, text="â—€  INDUCE FORWARD", command=lambda: induce(1)).grid(row=0, column=0, sticky="ew", padx=(0, 5))
    ttk.Button(controls, text="REST", command=lambda: induce(0)).grid(row=0, column=1, sticky="ew", padx=5)
    ttk.Button(controls, text="INDUCE BACKWARD  â–¶", command=lambda: induce(2)).grid(row=0, column=2, sticky="ew", padx=(5, 0))
    ttk.Label(frame, text="Synthetic forward/backward: two toy populations mapped to longitudinal commands. Backward actuation disabled: fixed policy failed verification.", style="Muted.TLabel", wraplength=450).pack(anchor="w", pady=(0, 15))

    card = ttk.Frame(frame, padding=15)
    card.pack(fill="x", pady=(0, 14))
    ttk.Label(card, text="SAVED ELECTRODE DECODER", style="Muted.TLabel").pack(anchor="w")
    ttk.Label(card, text=decoder.name).pack(anchor="w", pady=(3, 11))
    state_var = tk.StringVar(value="Warming up the 200 ms electrode windowâ€¦")
    ttk.Label(card, textvariable=state_var, style="State.TLabel").pack(anchor="w", pady=(0, 8))
    applied_var = tk.StringVar(value="Applied forward velocity: 0.0 rad/s Â· stopped")
    ttk.Label(card, textvariable=applied_var).pack(anchor="w", pady=(0, 10))
    ttk.Label(card, text="Latest prediction probabilities (uncalibrated)", style="Muted.TLabel").pack(anchor="w", pady=(0, 5))
    probability_vars = []
    for label in LABELS:
        line = ttk.Frame(card)
        line.pack(fill="x", pady=3)
        ttk.Label(line, text=label.title(), width=9).pack(side="left")
        bar = ttk.Progressbar(line, maximum=100, style="Horizontal.TProgressbar")
        bar.pack(side="left", fill="x", expand=True, padx=6)
        value = ttk.Label(line, text="0%", width=5, style="Muted.TLabel")
        value.pack(side="right")
        probability_vars.append((bar, value))

    signal_var = tk.StringVar(value="Electrode signal: waiting for samples")
    ttk.Label(frame, textvariable=signal_var, style="Muted.TLabel").pack(anchor="w", pady=(0, 12))
    footer = ttk.Frame(frame)
    footer.pack(fill="x", side="bottom")
    ttk.Button(footer, text="Reset robot", command=runtime.request_reset).pack(side="left")
    def emergency():
        runtime.emergency_stopped=True
        runtime.intent=0
        runtime.command=None
        runtime.gate=CommandGate(threshold=.18)
        runtime.samples.clear()
    ttk.Button(footer,text="Emergency stop",command=emergency).pack(side="left")
    timing_var = tk.StringVar(value="Physics 50 Hz Â· neural decisions 10 Hz Â· command expiry 250 ms")
    ttk.Label(footer, textvariable=timing_var, style="Muted.TLabel").pack(side="right")

    def close():
        runtime.running = False
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", close)
    root.bind("<Escape>", lambda _event: close())

    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.distance = camera.distance
        viewer.cam.azimuth = camera.azimuth
        viewer.cam.elevation = camera.elevation
        viewer.cam.lookat[:] = (0, 0, .12)
        viewer.sync()

        def physics_loop():
            deadline = time.perf_counter()
            while runtime.running and viewer.is_running() and time.perf_counter() - runtime.started < seconds:
                delay = runtime.step(viewer)
                deadline += DT
                wait = deadline - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -0.2:
                    deadline = time.perf_counter()
            runtime.running = False
            try:
                root.after(0, close)
            except tk.TclError:
                pass

        worker = threading.Thread(target=physics_loop, name="microduck-physics", daemon=True)
        worker.start()

        def refresh():
            if not runtime.running:
                close()
                return
            with runtime.lock:
                probs = runtime.probabilities.copy()
                pred, issued = runtime.prediction, runtime.issued
                intent = runtime.intent
                applied = runtime.applied
                electrodes = runtime.latest_electrodes.copy()
                steps = runtime.steps
            intended = LABELS[intent].upper()
            state_var.set(f"Predicted {pred.upper()}  Â·  issued {issued}")
            applied_yaw = applied[0]
            applied_label = "forward" if applied_yaw > 1e-6 else "backward" if applied_yaw < -1e-6 else "stopped"
            applied_var.set(f"Applied forward velocity: {applied_yaw:+.1f} rad/s Â· {applied_label}")
            for probability, (bar, value) in zip(probs, probability_vars):
                bar["value"] = float(probability) * 100
                value.configure(text=f"{probability:.0%}")
            signal_var.set(f"Circuit stimulus: {intended}   Â·   latest electrode sample RMS: {np.sqrt(np.mean(electrodes**2)):.3f} a.u.")
            elapsed = max(time.perf_counter() - runtime.started, 1e-6)
            timing_var.set(f"Physics {steps / elapsed:.0f} Hz Â· decisions 10 Hz Â· expiry 250 ms")
            root.after(100, refresh)

        root.after(100, refresh)
        root.mainloop()
        runtime.running = False
        worker.join(timeout=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3600, help="maximum demo duration")
    args = parser.parse_args()
    run(args.seconds)


if __name__ == "__main__":
    main()
