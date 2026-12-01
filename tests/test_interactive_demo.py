import unittest
from collections import deque

import numpy as np

from neuralduck.closed_loop import CommandGate, ContinuousCircuit
from neuralduck.interactive_demo import SavedElectrodeDecoder, causal_feature_window
from neuralduck.neural import effective_command


class InteractiveDemoTests(unittest.TestCase):
    def test_causal_window_uses_only_latest_twenty_samples(self):
        samples = deque(maxlen=20)
        for i in range(25):
            samples.append(np.full(24, i, dtype=np.float32))
        features = causal_feature_window(samples)
        self.assertEqual(features.shape, (48,))
        self.assertAlmostEqual(float(features[:24].mean()), 14.5)
        self.assertIsNone(causal_feature_window(list(samples)[:19]))

    def test_saved_decoder_and_button_stimuli_drive_matching_gate(self):
        decoder = SavedElectrodeDecoder()
        circuit = ContinuousCircuit(seed=42, session=42, noise=.5)
        samples = deque(maxlen=20)
        gate = CommandGate(threshold=.18)
        outputs = {}
        for label, stimulus in (("left", 1.), ("rest", 0.), ("right", -1.)):
            predictions = []
            commands = []
            for tick in range(100):
                sample = circuit.sample(stimulus, tick * .01)
                samples.append(sample)
                if tick >= 19 and tick % 10 == 9:
                    p = decoder.predict_proba(causal_feature_window(samples))
                    predicted = int(np.argmax(p))
                    signed = 1. if predicted == 1 else -1. if predicted == 2 else 0.
                    cmd = gate.update(signed, tick * .01 + .01)
                    predictions.append(predicted)
                    commands.append(cmd.yaw_rate)
            outputs[label] = (predictions, commands)
        self.assertGreater(np.mean(np.asarray(outputs["left"][0]) == 1), .7)
        self.assertGreater(np.mean(np.asarray(outputs["right"][0]) == 2), .7)
        self.assertGreater(np.mean(np.asarray(outputs["rest"][0]) == 0), .7)
        self.assertGreater(max(outputs["left"][1]), 0.)
        self.assertLess(min(outputs["right"][1]), 0.)
        self.assertEqual(set(outputs["rest"][1][-5:]), {0.})
        self.assertEqual(effective_command(None, 1.), (0., 0., 0.))
        gate.update(1., 10.)
        active = gate.update(1., 10.1)
        self.assertEqual(effective_command(active, 10.1)[2], 1.2)
        self.assertEqual(effective_command(active, 10.35), (0., 0., 0.))


if __name__ == "__main__":
    unittest.main()
