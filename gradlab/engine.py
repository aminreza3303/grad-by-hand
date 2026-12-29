"""A scalar computation graph. Edges store local derivatives at forward time."""

import math


def _sigmoid(x):
    # Only exponentiate non-positive values, even for extreme logits.
    z = math.exp(-abs(x))
    return 1 / (1 + z) if x >= 0 else z / (1 + z)


class Scalar:
    """Build a fresh expression after updating a leaf's data."""

    def __init__(self, data, edges=()):
        self.data = float(data)
        self.grad = 0.0
        self.edges = edges

    def __add__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.data + other.data, ((self, 1), (other, 1)))
        return Scalar(self.data + other, ((self, 1),))

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, Scalar):
            return Scalar(self.data * other.data, ((self, other.data), (other, self.data)))
        return Scalar(self.data * other, ((self, other),))

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def tanh(self):
        y = math.tanh(self.data)
        return Scalar(y, ((self, 1 - y * y),))

    def sigmoid(self):
        p = _sigmoid(self.data)
        return Scalar(p, ((self, p * (1 - p)),))

    def softplus(self):
        """log(1 + exp(x)), evaluated without overflowing exp(x)."""
        x = self.data
        y = max(x, 0) + math.log1p(math.exp(-abs(x)))
        return Scalar(y, ((self, _sigmoid(x)),))

    def _postorder(self):
        # Visit shared nodes once. Use an explicit stack for deep expressions.
        seen = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                yield node
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node.edges)

    def backward(self):
        """Replace gradients of reachable nodes with derivatives of this scalar."""
        order = list(self._postorder())
        for node in order:
            node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            # Each use contributes separately, including both inputs of x * x.
            for parent, local in node.edges:
                parent.grad += node.grad * local
