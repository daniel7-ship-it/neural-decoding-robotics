"""Exercise the exact interactive runtime and saved decoders without a GUI."""
from __future__ import annotations

import json
import time
from contextlib import nullcontext

import mujoco
import numpy as np
import torch

from .demo import RESEARCH, ROOT
from .interactive_demo import DemoRuntime, SavedElectrodeDecoder
from .microduck import MicroduckPolicy, create_simulation


class HeadlessViewer:
    def lock(self):
        return nullcontext()

    def sync(self):
        pass


def run():
    torch.set_num_threads(1)
    output = ROOT / (ROOT / "artifacts/transition-sequence-current.txt").read_text().strip()
    protocol = json.loads((output / "protocol.json").read_text())
    scene = RESEARCH / "src/mjlab_microduck/robot/microduck/scene.xml"
    viewer = HeadlessViewer()
    results = []
    started = time.perf_counter()
    for repetition in range(protocol["repetitions"]):
        model, data, bam = create_simulation(scene)
        robot = MicroduckPolicy(model, data, bam, ROOT / "models/velstand.onnx")
        runtime = DemoRuntime(model, data, robot, SavedElectrodeDecoder(), noise_seed=protocol["noise_seeds"][repetition])
        trace = []
        absolute_tick = 0
        events = []
        for name, mode, intention, seconds in protocol["segments"]:
            event_time = float(data.time)
            if mode == "emergency":
                runtime.emergency_stop()
            elif mode == "resume":
                runtime.resume()
            elif mode == "reset":
                runtime.request_reset()
            else:
                runtime.select(mode, intention)
            events.append(dict(segment=name, action=mode, intention=intention, time=event_time, pending_cleared=runtime.command is None, window_count=len(runtime.samples), gate=runtime.gate.__dict__.copy()))
            for _ in range(round(seconds / protocol["dt_seconds"])):
                runtime.step(viewer)
                requested = runtime.command
                height = float(data.xpos[robot.trunk, 2])
                upright = float(data.xmat[robot.trunk].reshape(3, 3)[2, 2])
                trace.append(dict(
                    segment=name, time=float(data.time), elapsed_seconds=(absolute_tick + 1) * protocol["dt_seconds"], segment_elapsed_seconds=(_ + 1) * protocol["dt_seconds"], noise_seed=protocol["noise_seeds"][repetition], task=runtime.mode,
                    intention=int(runtime.intent), prediction=runtime.prediction,
                    issued=runtime.issued,
                    requested_vx=float(requested.vx) if requested else 0.,
                    requested_yaw=float(requested.yaw_rate) if requested else 0.,
                    applied_vx=float(runtime.applied[0]),
                    applied_yaw=float(runtime.applied[2]),
                    measured_vx=float(runtime.measured_velocity[0]),
                    measured_yaw=float(runtime.measured_velocity[2]),
                    height=height, upright=upright,
                    fall=bool(height < .10 or upright < .5),
                    emergency=bool(runtime.emergency_stopped),
                    electrode_rms=float(np.sqrt(np.mean(runtime.latest_electrodes**2))),
                    decision_time=float(runtime.last_decision_time),
                ))
                absolute_tick += 1
            if mode == "reset":
                events[-1]["reset_state"] = runtime.reset_snapshot
        (output / f"trace-{repetition + 1}.json").write_text(json.dumps(trace))
        (output / f"events-{repetition + 1}.json").write_text(json.dumps(events, indent=2))
        segment_rows = []
        for name, mode, intention, seconds in protocol["segments"]:
            rows = [r for r in trace if r["segment"] == name]
            tail = rows[len(rows)//2:]
            target_vx = .3 if name.startswith("forward") else -.4 if name.startswith("backward") else 0.
            target_yaw = 1.2 if name == "left" else -1.2 if name == "right" else 0.
            command_response = next((r["segment_elapsed_seconds"] for r in rows
                                     if (r["applied_vx"] > 0 if target_vx > 0 else r["applied_vx"] < 0 if target_vx < 0 else
                                         r["applied_yaw"] > 0 if target_yaw > 0 else r["applied_yaw"] < 0 if target_yaw < 0 else
                                         r["applied_vx"] == r["applied_yaw"] == 0)), None)
            from .sequence_assess import first_sustained
            physical_stop = first_sustained(rows, lambda r: abs(r["measured_vx"]) <= .02 and abs(r["measured_yaw"]) <= .1) if name.startswith("rest") else None
            command_response = first_sustained(rows, lambda r: r["applied_vx"] == r["applied_yaw"] == 0) if name.startswith("rest") else command_response
            if physical_stop is not None: physical_stop += protocol["dt_seconds"]
            if name.startswith("rest") and command_response is not None: command_response += protocol["dt_seconds"]
            axis = "vx" if mode == "forward_backward" else "yaw"
            sign = 1 if intention == 1 else -1
            physical_onset = next((r["segment_elapsed_seconds"] for r in rows if sign*r["measured_"+axis] >= (.03 if axis == "vx" else .2)), None) if intention and mode in ("turn", "forward_backward") else None
            segment_rows.append(dict(physical_direction_onset_seconds=physical_onset,segment=name, mean_tail_vx=float(np.mean([r["measured_vx"] for r in tail])),
                                     mean_tail_yaw=float(np.mean([r["measured_yaw"] for r in tail])),
                                     command_response_seconds=command_response,
                                     physical_stop_seconds=physical_stop,
                                     falls=sum(r["fall"] for r in rows),
                                     nonzero_while_latched=sum(r["emergency"] and
                                                               (r["applied_vx"] != 0 or r["applied_yaw"] != 0) for r in rows)))
        results.append(dict(noise_seed=protocol["noise_seeds"][repetition], repetition=repetition + 1, segments=segment_rows, events=events,
                            all_emergency_applied_zero=all(not r["emergency"] or
                                                           (r["applied_vx"] == r["applied_yaw"] == 0) for r in trace)))
        print("Completed repetition", repetition + 1, flush=True)
    (output / "results.json").write_text(json.dumps(results, indent=2))
    print("Elapsed working seconds", round(time.perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    run()
