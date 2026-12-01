from contextlib import nullcontext
import unittest

import numpy as np
import torch

from neuralduck.fly_reflex import FlyReflex, load_responses
from neuralduck.interactive_demo import (
    DemoRuntime, MicroduckPolicy, RESEARCH, ROOT, SavedElectrodeDecoder, create_simulation,
)


class HeadlessViewer:
    def lock(self):
        return nullcontext()

    def sync(self):
        pass


class FlyReflexTest(unittest.TestCase):
    def test_matched_turn_and_tap(self):
        torch.set_num_threads(1)
        responses = load_responses(ROOT)
        scene = RESEARCH / "src/mjlab_microduck/robot/microduck/scene.xml"
        model, data, bam = create_simulation(scene)
        robot = MicroduckPolicy(model, data, bam, ROOT / "models/velstand.onnx")
        runtime = DemoRuntime(model, data, robot, SavedElectrodeDecoder(), noise_seed=11)
        viewer = HeadlessViewer()
        runs = []
        for enabled, tap in [(True, True), (False, True), (True, False)]:
            runtime.fly_reflex = FlyReflex(responses)
            runtime.fly_reflex.enabled = enabled
            runtime.request_reset()
            runtime.step(viewer)
            runtime.select("turn", 2)
            neck = model.joint("neck_pitch").qposadr.item()
            electrodes, commands, motion = [], [], []
            for tick in range(160):
                if tap and tick == 15:
                    runtime.fly_reflex.tap(data.time)
                runtime.step(viewer)
                electrodes.append(runtime.latest_electrodes.copy())
                commands.append(runtime.applied)
                motion.append(data.qpos[neck])
                if tick < 65:
                    self.assertIsNone(runtime.fly_reflex.fired_at)
            runs.append((electrodes, commands, motion))
            self.assertEqual(runtime.fly_reflex.fired_at is not None, enabled and tap)
            self.assertEqual(runtime.fly_reflex.count, len(responses[0]) if enabled and tap else 0)
        for control in runs[1:]:
            np.testing.assert_array_equal(runs[0][0], control[0])
            self.assertEqual(runs[0][1], control[1])
        self.assertLess(min(command[2] for command in runs[0][1]), 0)
        np.testing.assert_array_equal(runs[1][2], runs[2][2])
        delta = np.max(np.abs(np.subtract(runs[0][2], runs[1][2])))
        self.assertGreater(delta, .05)
        print(f"Counts {list(map(len, responses))}; right yaw {min(c[2] for c in runs[0][1]):.2f} rad/s; max neck difference {delta:.3f} rad")

