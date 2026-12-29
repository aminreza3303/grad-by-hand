import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gradlab import Scalar, train
from gradlab.xor import TARGETS, batch, initialize


class EngineTests(unittest.TestCase):
    def test_shared_expression_and_repeated_operand(self):
        x = Scalar(3)
        square = x * x
        result = square + square * x
        result.backward()
        self.assertEqual(result.data, 36)
        self.assertEqual(square.grad, 4)
        self.assertEqual(x.grad, 33)
        result.backward()
        self.assertEqual(x.grad, 33)

    def test_deep_graph_uses_an_explicit_stack(self):
        x = Scalar(1)
        y = x
        for _ in range(5000):
            y = y + x
        y.backward()
        self.assertEqual(x.grad, 5001)

    def test_nonlinear_derivative_matches_finite_difference(self):
        def expression(value):
            return (2 - value.tanh()) * value.sigmoid() + value.softplus()

        for point in (-4, 0, 1.5):
            x = Scalar(point)
            expression(x).backward()
            h = 1e-5
            plus = expression(Scalar(point + h)).data
            minus = expression(Scalar(point - h)).data
            self.assertAlmostEqual(x.grad, (plus - minus) / (2 * h), places=8)

    def test_extreme_logits_stay_finite(self):
        for point, expected in [(-1000, 0), (1000, 1)]:
            x = Scalar(point)
            loss = x.softplus()
            loss.backward()
            self.assertEqual(loss.data, max(0, point))
            self.assertEqual(x.grad, expected)
            self.assertEqual(x.sigmoid().data, expected)


class XorTests(unittest.TestCase):
    def test_all_17_parameter_gradients_match_finite_differences(self):
        hidden, out = initialize(seed=7)
        loss, _ = batch(hidden, out)
        loss.backward()
        h = 1e-5
        for p in [p for neuron in hidden for p in neuron] + out:
            original = p.data
            p.data = original + h
            plus = batch(hidden, out)[0].data
            p.data = original - h
            minus = batch(hidden, out)[0].data
            p.data = original
            self.assertAlmostEqual(p.grad, (plus - minus) / (2 * h), places=8)

    def test_frames_report_bce_and_the_gradient_used_in_the_next_step(self):
        run = train()
        frames = run["frames"]
        for previous, current in zip(frames, frames[1:]):
            expected = previous["hidden"][0][0] - run["rate"] * previous["grad"]
            self.assertAlmostEqual(current["hidden"][0][0], expected)
            bce = -sum(math.log(p if y else 1 - p) for p, y in zip(current["pred"], TARGETS)) / 4
            self.assertAlmostEqual(current["loss"], bce)

    def test_default_training_learns_xor(self):
        frames = train()["frames"]
        self.assertEqual([f["step"] for f in frames], list(range(201)))
        self.assertLess(frames[-1]["loss"], 0.03)
        for p, target in zip(frames[-1]["pred"], TARGETS):
            self.assertLess(abs(p - target), 0.05)

    def test_published_replay_matches_default_training(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "run.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        fresh = train()
        self.assertEqual(saved["rate"], fresh["rate"])
        for actual, expected in zip(saved["frames"], fresh["frames"], strict=True):
            with self.subTest(step=expected["step"]):
                self.assertEqual(actual["step"], expected["step"])
                # Allow small platform differences in the math library.
                for field in ("loss", "grad"):
                    self.assertAlmostEqual(actual[field], expected[field], delta=1e-10)
                for key in ("out", "pred"):
                    for a, b in zip(actual[key], expected[key], strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-10)
                for row, ref in zip(actual["hidden"], expected["hidden"], strict=True):
                    for a, b in zip(row, ref, strict=True):
                        self.assertAlmostEqual(a, b, delta=1e-10)

    def test_cli_export_reproduces_training(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            subprocess.run([sys.executable, "-m", "gradlab", "--export", str(path)],
                           check=True, capture_output=True)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), train())
