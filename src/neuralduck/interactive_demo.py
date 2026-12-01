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

LABELS = ("rest", "left", "right")





class SavedElectrodeDecoder:

    """Small verified loader for the saved 24-electrode feature checkpoint."""



    def __init__(self, path: Path = CHECKPOINT):

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        if checkpoint.get("architecture") != [48, 32, 3]:

            raise ValueError("Expected the saved 48→32→3 electrode checkpoint")

        if not torch.equal(checkpoint["mean"], checkpoint["mean"].reshape(48)):

            raise ValueError("Invalid checkpoint normalization shape")

        self.mean = checkpoint["mean"].numpy().astype(np.float32)

        self.scale = checkpoint["scale"].numpy().astype(np.float32)

        if self.mean.shape != (48,) or self.scale.shape != (48,) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):

            raise ValueError("Invalid checkpoint normalization")

        self.model = nn.Sequential(nn.Linear(48, 32), nn.ReLU(), nn.Linear(32, 3))

        self.model.load_state_dict(checkpoint["state_dict"])

        self.model.eval()

        self.name = "Broad-noise 48 · seed 101"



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

        raise ValueError("Expected a finite causal 20×24 electrode window")

    return np.r_[window.mean(0), window.std(0)].astype(np.float32)





class DemoRuntime:

    def __init__(self, model, data, robot, decoder, noise_seed=None):

        self.model, self.data, self.robot, self.decoder = model, data, robot, decoder

        self.lock = threading.Lock()

        self.noise_seed = noise_seed

        self.fly_reflex = None

        self.external_probabilities = np.array([1.,0.,0.])

        self.external_task = "turn"

        self.external_source = False

        self.external_command = (0., 0., 0.)

        self.external_deadline = 0.

        self.intent = 0  # rest=0, positive=1, negative=2

        self.mode = "turn"

        self.emergency_stopped = False

        self.decoders = {"turn": decoder}

        longitudinal = ROOT / (ROOT / "artifacts/synthetic-bandit-current.txt").read_text().strip()

        self.decoders["forward_backward"] = SavedElectrodeDecoder(longitudinal / "supervised-101.pt")

        self.inference_ms = 0.0

        self.measured_velocity = np.zeros(3)

        self.reset_requested = False

        self.running = True

        self.tick = 0

        self.stream = self._new_stream()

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



    def apply_eeg(self, command, task="turn", probabilities=None):

        if command not in (0,1,2) or task not in ("turn","forward_backward"):

            with self.lock:self.external_command=(0.,0.,0.);self.external_deadline=0.

            raise ValueError("Invalid EEG command or task")

        if probabilities is not None:

            probabilities=np.asarray(probabilities,dtype=float)

            if probabilities.shape!=(3,) or not np.isfinite(probabilities).all() or np.any(probabilities<0) or not np.isclose(probabilities.sum(),1.):

                with self.lock:self.external_command=(0.,0.,0.);self.external_deadline=0.

                raise ValueError("Invalid EEG probabilities")

        with self.lock:

            if self.emergency_stopped:

                self.external_command=(0.,0.,0.);self.external_deadline=0.

                return

            self.external_source = True

            self.external_task = task

            if probabilities is not None:self.external_probabilities=np.asarray(probabilities).copy()

            self.external_command = ((-.4 if command == 1 else .3 if command == 2 else 0.),0.,0.) if task=="forward_backward" else (0.,0.,1.4 if command == 1 else -1.4 if command == 2 else 0.)

            self.external_deadline = time.perf_counter() + .25



    def _new_stream(self):

        # Keep anatomy and electrode placement fixed; vary stochastic noise only.

        stream = ContinuousCircuit(seed=42, session=203, noise=.5)

        noise_seed = getattr(self, "noise_seed", None)

        if noise_seed is not None:

            stream.rng = np.random.default_rng(noise_seed)

            stream.electrodes.rng = np.random.default_rng(noise_seed + 10000)

        return stream



    def request_reset(self):

        with self.lock:

            self.reset_requested = True



    def _reset(self):

        if self.fly_reflex is not None:

            self.fly_reflex.reset()

        self.external_command=(0.,0.,0.)

        self.external_deadline=0.

        mujoco.mj_resetData(self.model, self.data)

        self.robot.reset()

        self.emergency_stopped = False

        self.mode = "turn"

        self.intent = 0

        self.stream = self._new_stream()

        self.samples.clear()

        self.gate = CommandGate(threshold=.18)

        self.command = None

        self.probabilities = np.array([1., 0., 0.])

        self.prediction = "warming up"

        self.issued = "REST"

        self.applied = (0., 0., 0.)

        self.tick = 0

        self.last_decision_time = 0.

        self.robot.last_action[:] = 0.

        self.measured_velocity = np.zeros(3)

        self.reset_requested = False

        self.reset_snapshot = dict(

            command_cleared=self.command is None,

            intent_rest=self.intent == 0,

            policy_action_norm=float(np.linalg.norm(self.robot.last_action)),

            window_count=len(self.samples),

            emergency_cleared=not self.emergency_stopped,

            circuit_zero=bool(np.all(self.stream.rates == 0)),

            gate_empty=self.gate.__dict__.copy(),

            task=self.mode,

            reset_request_cleared=not self.reset_requested,

        )



    def select(self, mode, intent):

        with self.lock:

            if self.emergency_stopped:return

            if mode != self.mode:

                self.mode = mode

                self.intent = 0

                self.samples.clear()

                self.stream = self._new_stream()

                self.gate = CommandGate(threshold=.18)

                self.command = None

                self.probabilities = np.array([1.,0.,0.])

                self.prediction = "warming up"

                self.issued = "REST"

            self.intent = intent



    def emergency_stop(self):

        with self.lock:

            self.external_command=(0.,0.,0.);self.external_deadline=0.

            self.emergency_stopped=True

            self.intent=0

            self.command=None

            self.gate=CommandGate(threshold=.18)

            self.samples.clear()

            self.issued = "REST"

            self.prediction = "rest"



    def resume(self):

        with self.lock:

            self.external_command=(0.,0.,0.);self.external_deadline=0.

            self.emergency_stopped=False

            self.intent=0

            self.command=None

            self.samples.clear()

            self.gate=CommandGate(threshold=.18)

            self.issued = "REST"

            self.prediction = "warming up"



    def step(self, viewer):

        started = time.perf_counter()

        with self.lock, viewer.lock():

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

            self.applied = (candidate[0],0.,candidate[2]) if self.mode == "forward_backward" else candidate

            if self.external_source:

                self.applied = self.external_command if time.perf_counter() < self.external_deadline else (0.,0.,0.)

            if self.emergency_stopped:self.applied=(0.,0.,0.)

            offset = 0.

            if self.fly_reflex is not None:

                if self.emergency_stopped:

                    self.fly_reflex.reset()

                offset = self.fly_reflex.offset(sim_now)

            if offset:

                self.robot.step(self.applied, neck_offset=offset)

            else:

                self.robot.step(self.applied)

            self.measured_velocity = np.asarray(self.robot.body_velocity()).copy()

            for offset in (0., .01):

                self.latest_electrodes = self.stream.sample(stimulus, sim_now + offset)

                self.samples.append(self.latest_electrodes.copy())

            if not self.external_source and (self.tick + 1) % DECISION_STEPS == 0:

                features = causal_feature_window(self.samples)

                if features is not None:

                    inference_started=time.perf_counter()

                    self.probabilities = self.decoders[self.mode].predict_proba(features)

                    self.inference_ms=(time.perf_counter()-inference_started)*1000

                    prediction = int(np.argmax(self.probabilities))

                    self.prediction = ("rest","forward","backward")[prediction] if self.mode == "forward_backward" else LABELS[prediction]

                    signed_drive = 1. if prediction == 1 else -1. if prediction == 2 else 0.

                    gated = self.gate.update(signed_drive, self.data.time)

                    if self.mode == "forward_backward":

                        vx=.3 if gated.yaw_rate>0 else -.4 if gated.yaw_rate<0 else 0.

                        self.command=VelocityCommand(self.data.time,vx,0.,0.,float(self.probabilities.max()),self.data.time+COMMAND_TTL,self.prediction)

                    else:self.command=gated

                    self.last_decision_time = self.data.time

                    self.issued = ("FORWARD" if self.command.vx>0 else "BACKWARD" if self.command.vx<0 else "REST") if self.mode=="forward_backward" else ("LEFT" if self.command.yaw_rate>0 else "RIGHT" if self.command.yaw_rate<0 else "REST")

            self.tick += 1

            self.steps += 1

            viewer.sync()

        return max(0., DT - (time.perf_counter() - started))





def run(seconds=3600, fly_reflex=False):

    torch.set_num_threads(1)

    decoder = SavedElectrodeDecoder()

    scene = RESEARCH / "src/mjlab_microduck/robot/microduck/scene.xml"

    model, data, bam = create_simulation(scene)

    robot = MicroduckPolicy(model, data, bam, ROOT / "models/velstand.onnx")

    runtime = DemoRuntime(model, data, robot, decoder)

    if fly_reflex:

        from .fly_reflex import FlyReflex, GESTURE_SECONDS, SPIKE_THRESHOLD, WINDOW_SECONDS, load_responses
        from .reflex_plot import draw_response

        runtime.fly_reflex = FlyReflex(load_responses(ROOT))

    camera = mujoco.MjvCamera()

    camera.distance, camera.azimuth, camera.elevation = .7, 135, -20



    root = tk.Tk()

    root.title("Microduck · simulated neural controls")

    root.geometry("900x1080")

    root.minsize(620, 700)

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

    ttk.Label(frame, text="Toy neural circuit → virtual electrodes → saved decoder → robot", style="Muted.TLabel").pack(anchor="w", pady=(3, 4))

    ttk.Label(frame, text="Simulated neural signals only · not real EEG or mind reading", style="Muted.TLabel").pack(anchor="w", pady=(0, 14))



    controls = ttk.Frame(frame)

    controls.pack(fill="x", pady=(0, 16))

    for col in range(3):

        controls.columnconfigure(col, weight=1)

    source=tk.StringVar(value="Simulated neural signals" if fly_reflex else "Prerecorded human EEG")

    ttk.Combobox(frame,textvariable=source,values=["Simulated neural signals","Prerecorded human EEG"],state="readonly").pack()

    def induce(mode,value):

        if source.get()=="Prerecorded human EEG":

            workspace["induce"]((3-value if value else 0) if mode=="forward_backward" else value,workspace.get("replay").task if value==0 and workspace.get("replay") else mode)

            return

        with runtime.lock:

            runtime.external_source=False

            runtime.external_command=(0.,0.,0.)

        runtime.select(mode,value)

    ttk.Button(controls,text="INDUCE LEFT",command=lambda:induce("turn",1)).grid(row=0,column=0,sticky="ew")

    ttk.Button(controls,text="REST",command=lambda:induce(runtime.mode,0)).grid(row=0,column=1,sticky="ew")

    ttk.Button(controls,text="INDUCE RIGHT",command=lambda:induce("turn",2)).grid(row=0,column=2,sticky="ew")

    ttk.Button(controls,text="INDUCE FORWARD",command=lambda:induce("forward_backward",1)).grid(row=1,column=0,sticky="ew")

    ttk.Button(controls,text="INDUCE BACKWARD",command=lambda:induce("forward_backward",2)).grid(row=1,column=2,sticky="ew")

    ttk.Label(frame,text="Backward verified at -0.40 m/s command; actual speed is measured below.",style="Muted.TLabel").pack(anchor="w")



    if fly_reflex:

        reflex = runtime.fly_reflex

        enabled = tk.BooleanVar(value=True)

        status = tk.StringVar()

        panel = ttk.Frame(frame)

        panel.pack(fill="x")

        def toggle_reflex():

            with runtime.lock:

                reflex.enabled = enabled.get()

                reflex.reset()



        def tap_antenna(strength):

            with runtime.lock:

                if not runtime.emergency_stopped:

                    reflex.tap(runtime.data.time, strength)



        for label, strength in (("Weak tap", "weak"), ("Tap antenna", "standard"), ("Strong tap", "strong")):
            ttk.Button(panel, text=label,
                       command=lambda strength=strength: tap_antenna(strength)).pack(side="left")

        ttk.Checkbutton(panel, text="Fly pathway enabled", variable=enabled,

                        command=toggle_reflex).pack(side="left", padx=12)

        ttk.Label(frame, textvariable=status).pack(anchor="w")
        plot = tk.Canvas(frame, height=184, bg="#101a28", highlightthickness=0)
        plot.pack(fill="x", pady=(0, 6))

        ttk.Label(frame, text="Reduced fly model. Published subtype response remains unreproduced.",

                  style="Muted.TLabel").pack(anchor="w")



    card = ttk.Frame(frame, padding=15)

    card.pack(fill="x", pady=(0, 14))

    ttk.Label(card, text="SAVED ELECTRODE DECODER", style="Muted.TLabel").pack(anchor="w")

    decoder_var=tk.StringVar(value=decoder.name)

    ttk.Label(card,textvariable=decoder_var).pack(anchor="w",pady=(3,11))

    state_var = tk.StringVar(value="Warming up the 200 ms electrode window…")

    ttk.Label(card, textvariable=state_var, style="State.TLabel").pack(anchor="w", pady=(0, 8))

    applied_var = tk.StringVar(value="Applied yaw: 0.0 rad/s · stopped")

    ttk.Label(card, textvariable=applied_var).pack(anchor="w", pady=(0, 10))

    ttk.Label(card, text="Latest prediction probabilities (uncalibrated)", style="Muted.TLabel").pack(anchor="w", pady=(0, 5))

    probability_vars = []

    for label in LABELS:

        line = ttk.Frame(card)

        line.pack(fill="x", pady=3)

        name=ttk.Label(line,text=label.title(),width=10)

        name.pack(side="left")

        bar = ttk.Progressbar(line, maximum=100, style="Horizontal.TProgressbar")

        bar.pack(side="left", fill="x", expand=True, padx=6)

        value = ttk.Label(line, text="0%", width=5, style="Muted.TLabel")

        value.pack(side="right")

        probability_vars.append((name,bar,value))



    signal_var = tk.StringVar(value="Electrode signal: waiting for samples")

    ttk.Label(frame, textvariable=signal_var, style="Muted.TLabel").pack(anchor="w", pady=(0, 12))

    footer = ttk.Frame(frame)

    footer.pack(fill="x", side="bottom")

    ttk.Button(footer,text="Reset robot and neural state",command=lambda:(workspace["cancel"](),runtime.request_reset())).pack(side="left")

    ttk.Button(footer,text="Emergency stop",command=lambda:(workspace["cancel"](),runtime.emergency_stop())).pack(side="left")

    ttk.Button(footer,text="Resume",command=runtime.resume).pack(side="left")

    timing_var = tk.StringVar(value="Physics 50 Hz · neural decisions 10 Hz · command expiry 250 ms")

    ttk.Label(frame,textvariable=timing_var,style="Muted.TLabel").pack(anchor="w")



    from .eeg_workspace import attach

    workspace=attach(frame, runtime)

    def source_changed(*_):

        workspace["cancel"]()

        with runtime.lock:

            runtime.external_source=source.get()=="Prerecorded human EEG"

            runtime.external_command=(0.,0.,0.);runtime.external_deadline=0.;runtime.command=None;runtime.intent=0

    source.trace_add("write",source_changed)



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

            except (tk.TclError, RuntimeError):

                # Closing Tk can race with the physics thread scheduling close.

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

                mode=runtime.mode;emergency=runtime.emergency_stopped;measured=runtime.measured_velocity.copy();inference_ms=runtime.inference_ms

                intent = runtime.intent

                applied = runtime.applied

                electrodes = runtime.latest_electrodes.copy()

                steps = runtime.steps

                if fly_reflex:

                    count = "measuring..." if reflex.count is None else str(reflex.count)

                    shaking = reflex.fired_at is not None and runtime.data.time < reflex.fired_at + GESTURE_SECONDS

                    plot_ms = 0 if reflex.tap_time is None else (runtime.data.time - reflex.tap_time) * 1000
                    trace = reflex.trace
                    reflex_text = (f"aBN1 spikes | {WINDOW_SECONDS:g} s window | {count} / "

                                   f"{SPIKE_THRESHOLD} threshold" + (" | REFLEX" if shaking else ""))

            if fly_reflex:

                status.set(reflex_text)
                draw_response(plot, trace, plot_ms, SPIKE_THRESHOLD, WINDOW_SECONDS * 1000)

            intended = (("REST","FORWARD","BACKWARD") if mode=="forward_backward" else ("REST","LEFT","RIGHT"))[intent]

            if runtime.external_source:

                mode=runtime.external_task;probs=runtime.external_probabilities.copy();pred=(("rest","forward","backward") if mode=="forward_backward" else LABELS)[int(probs.argmax())];issued=str(applied)

            decoder_var.set("Human EEG saved CNN" if runtime.external_source else "Synthetic forward/backward supervised seed101" if mode=="forward_backward" else decoder.name)

            state_var.set(f"{'forward/back' if mode=='forward_backward' else 'turn'} | {pred.upper()} | {issued}")

            applied_yaw = applied[2]

            applied_label = "left turn" if applied_yaw > 1e-6 else "right turn" if applied_yaw < -1e-6 else "stopped"

            applied_var.set(f"Applied vx {applied[0]:+.2f} m/s, yaw {applied[2]:+.2f} rad/s; measured vx {measured[0]:+.3f} m/s; stop={emergency}")

            for label,(name,bar,value),probability in zip(("rest","forward","backward") if mode=="forward_backward" else LABELS,probability_vars,probs):

                name.configure(text=label.title())

                bar["value"] = float(probability) * 100

                value.configure(text=f"{label}: {probability:.0%}")

            signal_var.set(f"Circuit stimulus: {intended}   ·   latest electrode sample RMS: {np.sqrt(np.mean(electrodes**2)):.3f} a.u.")

            elapsed = max(time.perf_counter() - runtime.started, 1e-6)

            timing_var.set(f"Physics {steps / elapsed:.0f} Hz | inference {inference_ms:.1f} ms | expiry 250 ms")

            root.after(100, refresh)



        root.after(100, refresh)

        root.mainloop()

        runtime.running = False

        worker.join(timeout=2)





def main():

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--seconds", type=float, default=3600, help="maximum demo duration")

    parser.add_argument("--fly-reflex", action="store_true")

    args = parser.parse_args()

    run(args.seconds, fly_reflex=args.fly_reflex)





if __name__ == "__main__":

    main()

