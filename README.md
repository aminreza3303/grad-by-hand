# Grad by Hand

A small neural network learns XOR with a scalar reverse-mode differentiation engine. Every multiply, addition and activation records how its inputs affect its output. You can follow the entire backward pass in [engine.py](gradlab/engine.py).

[Explore the training run](https://aminreza3303.github.io/grad-by-hand/) · [Read the training loop](gradlab/xor.py) · [Check the derivatives](tests/test_gradlab.py)

[![XOR decision boundary and loss at update 75, with a slider to change the first weight](preview.png)](https://aminreza3303.github.io/grad-by-hand/)

## Break the trained model

Select **Trained** in the demo. All four corners are classified correctly. Move the first neuron's input weight all the way to the right. This adds 3 to one parameter and raises the loss by about **0.9524**. Reset the weight to restore the saved prediction.

The blue and orange regions show the model’s predictions between the four training points. Many boundaries could classify the four points correctly. The shapes elsewhere reflect the network and its training history.

Use **Copy link** to share the weight, update and gradient check step size. Try [update 200 with a +3 weight change](https://aminreza3303.github.io/grad-by-hand/#step=200&offset=3). The link saves just the update and weight offset.

## How small should the step be?

At [update 75](https://aminreza3303.github.io/grad-by-hand/#step=75), the first two examples contribute approximately +0.011926 and −0.012005 to the derivative. They almost cancel. Add the other two examples to get the full gradient of **+0.00936456**.

The browser checks that value independently. It holds the other 16 parameters fixed, runs the network at two nearby weights and divides the loss difference by the distance between them.

```text
slope ≈ (loss(w + h) − loss(w − h)) / (2h)
```

| Step size h | Approximate absolute error at update 75 |
| --- | ---: |
| [1](https://aminreza3303.github.io/grad-by-hand/#step=75&k=0) | 0.016 |
| [0.0001](https://aminreza3303.github.io/grad-by-hand/#step=75&k=4) | 1.05 × 10⁻¹⁰ |
| [10⁻¹²](https://aminreza3303.github.io/grad-by-hand/#step=75&k=12) | 3.07 × 10⁻⁵ |

A large step includes curvature. A tiny step subtracts nearly identical floating-point numbers and magnifies rounding error. Exact errors can vary by runtime. The step size changes only the numerical check. The learning rate stays at 0.5.

[Inspect the calculation](docs/gradient.mjs) or run `node --test tests/*.test.mjs` to compare the chain rule against the gradients recorded by Python at all 201 steps.

## Start with one derivative

```python
from gradlab import Scalar

x = Scalar(3)
square = x * x
loss = square + square
loss.backward()
assert loss.data == 18
assert x.grad == 12
```

Here the same square feeds two inputs and the same x feeds both sides of a multiplication. The engine visits each node once in reverse topological order and **adds** the contribution of each use. Replacing either gradient would undercount the derivative.

Each backward pass clears reachable gradients. Build a fresh expression after changing a leaf because the edges store local derivatives from the forward pass.

## Reproduce the run

Python 3.10+ with the standard library is enough. No framework or training data download is required.

```sh
git clone https://github.com/aminreza3303/grad-by-hand.git
cd grad-by-hand
python3 -m unittest discover -s tests
python3 -m gradlab --export docs/run.json
python3 -m http.server 8080 --bind 127.0.0.1 --directory docs
```

Open [localhost](http://127.0.0.1:8080/). The viewer replays 201 saved states and runs the forward pass locally when you change a weight. The loss curve stays fixed for comparison. With Node.js 20+, run `node tests/parity.mjs` to check every saved prediction, the loss and the first weight’s gradient and update.

## What the network learns

XOR returns 1 when the two signs differ. A single straight line cannot separate the opposite corners. Four hidden tanh units transform the inputs before a sigmoid output. The model has 12 hidden parameters and 5 output parameters.

| Inputs | Target | Initial prediction | After 200 updates |
| --- | ---: | ---: | ---: |
| (−1, −1) | 0 | 0.178 | 0.029 |
| (−1, +1) | 1 | 0.528 | 0.959 |
| (+1, −1) | 1 | 0.472 | 0.995 |
| (+1, +1) | 0 | 0.822 | 0.038 |

Seed 7 and full-batch gradient descent at learning rate 0.5 reduce mean binary cross-entropy from **0.828052 to 0.028817**. Training uses a stable softplus expression for the loss. The four points are the entire XOR truth table, so these numbers describe training fit only.

To compare initializations, call `train(seed=8, rate=0.5, steps=200)` from `gradlab`. Compare the final loss with the default run. The unit tests check all 17 parameter derivatives against central finite differences.

The Python replay test retrains the network and checks every saved state. The browser test moves the first weight by +3, measures the change in loss, and checks that resetting the slider restores the predictions.

[Test runs](https://github.com/aminreza3303/grad-by-hand/actions/workflows/ci.yml) · [MIT license](LICENSE)
