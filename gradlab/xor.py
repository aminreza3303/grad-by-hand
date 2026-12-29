"""A two-input, four-hidden-unit network trained on all four XOR examples."""

import random

from .engine import Scalar

INPUTS = ((-1, -1), (-1, 1), (1, -1), (1, 1))
TARGETS = (0, 1, 1, 0)


def initialize(seed):
    rng = random.Random(seed)
    hidden = [[Scalar(rng.uniform(-1, 1)), Scalar(rng.uniform(-1, 1)), Scalar(0)]
              for _ in range(4)]
    out = [Scalar(rng.uniform(-1, 1)) for _ in range(4)] + [Scalar(0)]
    return hidden, out


def logit(hidden, out, x, y):
    activations = [(wx * x + wy * y + bias).tanh() for wx, wy, bias in hidden]
    return sum(w * h for w, h in zip(out[:-1], activations)) + out[-1]


def batch(hidden, out):
    logits = [logit(hidden, out, x, y) for x, y in INPUTS]
    # BCE for a sigmoid output is softplus(-z) for label 1, softplus(z) for 0.
    # This avoids log(0) when a probability rounds to exactly 0 or 1.
    losses = [(-z if target else z).softplus() for z, target in zip(logits, TARGETS)]
    return sum(losses) * (1 / len(losses)), [z.sigmoid().data for z in logits]


def train(seed=7, rate=0.5, steps=200):
    """Capture the whole batch and its gradient before each update."""
    hidden, out = initialize(seed)
    parameters = [p for neuron in hidden for p in neuron] + out
    frames = []
    for step in range(steps + 1):
        loss, predictions = batch(hidden, out)
        loss.backward()
        frames.append({
            "step": step,
            "loss": loss.data,
            "hidden": [[p.data for p in neuron] for neuron in hidden],
            "out": [p.data for p in out],
            "pred": predictions,
            "grad": hidden[0][0].grad,
        })
        if step < steps:
            for p in parameters:
                p.data -= rate * p.grad
    return {"rate": rate, "frames": frames}
