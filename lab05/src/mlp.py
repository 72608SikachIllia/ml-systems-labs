"""2 -> 8 -> 1 network built from Value nodes (task 5).

Hidden layer: ReLU. Output: sigmoid, so the output is a probability for BCE.
Weights are passed in from outside, so the engine model and the PyTorch model
start from exactly the same numbers.
"""
import math

import numpy as np

from engine import Value

SIZES = (2, 8, 1)


def init_weights(seed, sizes=SIZES):
    """Same scheme as torch.nn.Linear: uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)).
    W has shape (out, in), like nn.Linear.weight."""
    rng = np.random.default_rng(seed)
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        bound = 1.0 / math.sqrt(fan_in)
        params.append(rng.uniform(-bound, bound, size=(fan_out, fan_in)))
        params.append(rng.uniform(-bound, bound, size=fan_out))
    return params  # [W1, b1, W2, b2]


class MLP:
    def __init__(self, W1, b1, W2, b2):
        self.W1 = [[Value(w) for w in row] for row in W1]
        self.b1 = [Value(b) for b in b1]
        self.W2 = [[Value(w) for w in row] for row in W2]
        self.b2 = [Value(b) for b in b2]

    def __call__(self, x):
        h = [sum((w * xi for w, xi in zip(row, x)), b).relu()
             for row, b in zip(self.W1, self.b1)]
        z = sum((w * hi for w, hi in zip(self.W2[0], h)), self.b2[0])
        return z.sigmoid()

    def parameters(self):
        return ([w for row in self.W1 for w in row] + self.b1
                + [w for row in self.W2 for w in row] + self.b2)

    def zero_grad(self):
        for p in self.parameters():
            p.grad = 0.0
