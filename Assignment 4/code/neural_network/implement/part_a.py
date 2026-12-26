"""PART A: a 3-layer neural network written in NumPy, and a matching sklearn model.

Network:  X --(W1,b1)--> ReLU --(W2,b2)--> ReLU --(W3,b3)--> logits --> softmax
Shapes:   X is (N, 784), W1 is (784, 512), W2 is (512, 256), W3 is (256, C).
`params` is a dict with the keys "W1","b1","W2","b2","W3","b3".
Use float32 NumPy arrays everywhere.
"""
import numpy as np
from sklearn.neural_network import MLPClassifier

from config import HIDDEN_SIZES, LR, MOMENTUM, BATCH_SIZE


def init_params(layer_sizes, rng):
    """Glorot-uniform initialisation.
    layer_sizes: e.g. [784, 512, 256, 10].  rng: a np.random.Generator.
    For each layer i (1, 2, 3) with sizes (fan_in, fan_out):
        limit = sqrt(6 / (fan_in + fan_out))
        W_i ~ Uniform(-limit, limit) with shape (fan_in, fan_out)
        b_i ~ Uniform(-limit, limit) with shape (fan_out,)
    Return a dict {"W1":..., "b1":..., "W2":..., ...} of float32 arrays."""
    params = {}
    for i in range(len(layer_sizes) - 1):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        limit = np.sqrt(6.0 / (fan_in + fan_out))
        params[f"W{i + 1}"] = rng.uniform(-limit, limit, size=(fan_in, fan_out)).astype(np.float32)
        params[f"b{i + 1}"] = rng.uniform(-limit, limit, size=(fan_out,)).astype(np.float32)
    return params


def forward(params, X):
    """Forward pass.  X: (N, 784).
    Return (logits, cache). logits is (N, C).
    cache holds whatever backward() needs, e.g. (X, z1, h1, z2, h2)."""
    X = np.asarray(X, dtype=np.float32)
    z1 = X @ params["W1"] + params["b1"]
    h1 = np.maximum(z1, 0)
    z2 = h1 @ params["W2"] + params["b2"]
    h2 = np.maximum(z2, 0)
    logits = h2 @ params["W3"] + params["b3"]
    return logits, (X, z1, h1, z2, h2)


def softmax_cross_entropy(logits, y):
    """Mean cross-entropy loss of softmax(logits) against integer labels y (shape (N,)).
    Return (loss, dlogits): loss is a float, dlogits (N, C) is d(loss)/d(logits).
    Hint: subtract the row-wise max from the logits first so exp() cannot overflow.
          dlogits = (softmax - one_hot(y)) / N"""
    N = logits.shape[0]
    shifted = logits - logits.max(axis=1, keepdims=True)          # stability: max logit becomes 0
    exp = np.exp(shifted)
    probs = exp / exp.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(exp.sum(axis=1, keepdims=True))  # log-softmax
    loss = -log_probs[np.arange(N), y].mean()
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    return float(loss), dlogits.astype(np.float32)


def backward(params, cache, dlogits):
    """Backpropagation.  Return a dict `grads` with the same keys and shapes as `params`
    ("W1","b1",...,"b3"), holding d(loss)/d(parameter).
    Hints: dW = (layer input).T @ (gradient at layer output); db = sum of that over rows;
           the gradient through ReLU is multiplied by (z > 0)."""
    X, z1, h1, z2, h2 = cache
    grads = {}
    grads["W3"] = h2.T @ dlogits
    grads["b3"] = dlogits.sum(axis=0)
    dh2 = dlogits @ params["W3"].T
    dz2 = dh2 * (z2 > 0)
    grads["W2"] = h1.T @ dz2
    grads["b2"] = dz2.sum(axis=0)
    dh1 = dz2 @ params["W2"].T
    dz1 = dh1 * (z1 > 0)
    grads["W1"] = X.T @ dz1
    grads["b1"] = dz1.sum(axis=0)
    return {k: v.astype(np.float32) for k, v in grads.items()}


def sgd_momentum_step(params, grads, velocity, lr, momentum, trainable):
    """One SGD-with-momentum update, done IN PLACE, only for the names in `trainable`:
        velocity[k] = momentum * velocity[k] - lr * grads[k]
        params[k]   = params[k] + velocity[k]
    Parameters whose name is not in `trainable` must not change."""
    for k in trainable:
        velocity[k] *= momentum
        velocity[k] -= lr * grads[k]
        params[k] += velocity[k]


def build_sklearn_mlp(seed):
    """Return an (untrained) sklearn MLPClassifier with the SAME settings as the NumPy model:
    hidden layers HIDDEN_SIZES, ReLU, SGD with momentum MOMENTUM (not Nesterov), constant
    learning rate LR, batch size BATCH_SIZE, no regularisation (alpha=0), shuffle every epoch,
    random_state=seed. (Do not set max_iter or early stopping: the helper trains it epoch by epoch.)"""
    return MLPClassifier(hidden_layer_sizes=tuple(HIDDEN_SIZES), activation="relu", solver="sgd",
                         alpha=0.0, batch_size=BATCH_SIZE, learning_rate="constant",
                         learning_rate_init=LR, momentum=MOMENTUM, nesterovs_momentum=False,
                         shuffle=True, random_state=seed)
