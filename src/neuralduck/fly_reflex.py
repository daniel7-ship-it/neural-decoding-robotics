"""Tap response from the existing reduced fly simulation."""
import json
import math
from pathlib import Path
import subprocess

WINDOW_SECONDS = 1.0
SPIKE_THRESHOLD = 20
GESTURE_SECONDS = 1.6


def load_responses(project):
    """Compute fixed-seed stimulus responses once, outside the physics loop."""
    fly = Path(project).parent / "drosophila-circuit-reproduction"
    code = (
        "import json; from run import simulate; "
        "print(json.dumps([simulate('neu_JON_CE', rate, seed=11, ablate=cut, return_spike_times=True)[0] "
        "for rate, cut in [(100, False), (100, True), (0, False), (20, False), (220, False)]]))"
    )
    result = subprocess.run([str(fly / ".venv/Scripts/python.exe"), "-c", code],
                            cwd=fly, check=True, capture_output=True, text=True, timeout=30)
    return tuple(json.loads(result.stdout))


class FlyReflex:
    def __init__(self, responses):
        self.responses = responses
        self.enabled = True
        self.reset()

    def reset(self):
        self.pending = None
        self.count = len(self.responses[2])
        self.trace = ()
        self.tap_time = None
        self.fired_at = None

    def tap(self, now, strength="standard"):
        if self.pending is None:
            self.tap_time = now
            response_index = {"weak": 3, "standard": 0, "strong": 4}[strength]
            self.trace = self.responses[response_index if self.enabled else 1]
            self.pending = now + WINDOW_SECONDS
            self.count = None

    def offset(self, now):
        if self.pending and now >= self.pending - 1e-9:
            deadline = self.pending
            self.count = len(self.trace)
            self.pending = None
            self.fired_at = deadline if self.count >= SPIKE_THRESHOLD else None
        if self.fired_at is None:
            return 0.
        elapsed = max(0., now - self.fired_at)
        if elapsed >= GESTURE_SECONDS:
            return 0.
        return .62 * math.sin(2 * math.pi * elapsed / .8) * math.sin(math.pi * elapsed / GESTURE_SECONDS)
