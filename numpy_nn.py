"""Neural network from scratch: forward pass, loss, backpropagation."""
import numpy as np

ACTIVATIONS = {  # name: (function, derivative written using the output)
    "relu": (lambda z: np.maximum(0, z), lambda a: (a > 0).astype(float)),
    "sigmoid": (lambda z: 1 / (1 + np.exp(-z)), lambda a: a * (1 - a)),
    "tanh": (np.tanh, lambda a: 1 - a ** 2),
}


def train(name, epochs=3000, lr=0.5, hidden=8, seed=1):
    rng = np.random.default_rng(seed)
    x = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
    y = np.array([[0], [1], [1], [0]], float)  # XOR
    f, df = ACTIVATIONS[name]
    w1, b1 = rng.normal(0, 1, (2, hidden)), np.zeros(hidden)
    w2, b2 = rng.normal(0, 1, (hidden, 1)), np.zeros(1)
    for _ in range(epochs):
        a1 = f(x @ w1 + b1)                                  # forward
        out = 1 / (1 + np.exp(-(a1 @ w2 + b2)))
        loss = -np.mean(y * np.log(out + 1e-9)
                        + (1 - y) * np.log(1 - out + 1e-9))
        d2 = (out - y) / len(x)                              # backward
        d1 = (d2 @ w2.T) * df(a1)
        w2 -= lr * a1.T @ d2                                 # update
        b2 -= lr * d2.sum(0)
        w1 -= lr * x.T @ d1
        b1 -= lr * d1.sum(0)
    return loss, (out > 0.5).astype(int).ravel()


if __name__ == "__main__":
    for activation in ACTIVATIONS:
        loss, preds = train(activation)
        print(f"{activation:8s} loss={loss:.4f} predictions={preds}")
