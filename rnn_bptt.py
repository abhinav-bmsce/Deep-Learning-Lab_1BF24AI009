"""Spoken digit classification with a NumPy tanh RNN and manual BPTT.

Run: python rnn_bptt.py --data digits.npz
Each split (train/test) needs X_split [examples, frames, MFCC coefficients],
y_split [examples] with integer digits 0..9, and optionally lengths_split
[examples] for right-padded sequences. Omit lengths for fixed-length inputs.

Alternatively pass --recordings DIR containing Free Spoken Digit Dataset WAVs
from https://github.com/Jakobovski/free-spoken-digit-dataset . This prepares
13 MFCCs per frame using SciPy and uses the official recording-index split.
Requires numpy and matplotlib. SciPy is needed only for WAV preparation.
Run only the derivative check: python rnn_bptt.py --check-only
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save lab figures in terminals and headless environments.
import matplotlib.pyplot as plt
import numpy as np


def mfcc(path):
    from scipy.fft import dct
    from scipy.io import wavfile

    rate, signal = wavfile.read(path)
    if signal.ndim != 1 or len(signal) == 0 or rate != 8000:
        raise ValueError(f"Expected a nonempty mono 8 kHz FSDD recording: {path}")
    signal = signal.astype(float)
    signal /= max(np.max(np.abs(signal)), 1)
    signal[1:] = signal[1:] - 0.97 * signal[:-1]
    # 25 ms Hamming windows, 10 ms hops, including the final partial frame.
    width, hop, nfft = 200, 80, 256
    steps = 1 + max(0, int(np.ceil((len(signal) - width) / hop)))
    padded = np.pad(signal, (0, (steps - 1) * hop + width - len(signal)))
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    power = np.abs(np.fft.rfft(frames * np.hamming(width), nfft)) ** 2 / nfft
    # Triangular filters spaced uniformly on the mel scale.
    max_mel = 2595 * np.log10(1 + (rate / 2) / 700)
    edges = 700 * (10 ** (np.linspace(0, max_mel, 28) / 2595) - 1)
    hz = np.fft.rfftfreq(nfft, d=1 / rate)
    filters = []
    for left, center, right in zip(edges, edges[1:], edges[2:]):
        rise = (hz - left) / (center - left)
        fall = (right - hz) / (right - center)
        filters.append(np.maximum(0, np.minimum(rise, fall)))
    energies = np.maximum(power @ np.array(filters).T, 1e-12)
    return dct(np.log(energies), type=2, norm="ortho", axis=1)[:, :13]


def load_recordings(directory):
    train, test = [], []
    for path in sorted(directory.glob("*.wav")):
        digit, _, index = path.stem.split("_")
        if int(digit) not in range(10) or int(index) not in range(50):
            raise ValueError(f"Invalid FSDD filename: {path.name}")
        split = test if int(index) < 5 else train
        split.append((mfcc(path), int(digit)))
    if not train or not test:
        raise ValueError(f"Missing training or test WAVs in {directory}")
    return train, test


def read_split(data, split):
    x, y = data[f"X_{split}"], data[f"y_{split}"]
    if x.ndim != 3 or min(x.shape) < 1 or y.shape != (len(x),):
        raise ValueError(f"Invalid {split} array dimensions; see the module docstring")
    lengths = data.get(f"lengths_{split}", np.full(len(x), x.shape[1]))
    if (lengths.shape != y.shape or lengths.dtype.kind not in "iu"
            or np.any(lengths < 1) or np.any(lengths > x.shape[1])):
        raise ValueError(f"Invalid {split} sequence lengths")
    if y.dtype.kind not in "iu" or y.min() < 0 or y.max() > 9:
        raise ValueError(f"Expected integer digit labels in {split}")
    examples = [(seq[:n].astype(float), int(label)) for seq, n, label in zip(x, lengths, y)]
    if any(not np.isfinite(seq).all() for seq, _ in examples):
        raise ValueError(f"Non-finite MFCC value in {split}")
    return examples


class RNN:
    def __init__(self, inputs, hidden, classes, rng):
        self.params = {
            "Wx": rng.normal(size=(inputs, hidden)) / np.sqrt(inputs),
            "Wh": rng.normal(size=(hidden, hidden)) / np.sqrt(hidden),
            "bh": np.zeros(hidden),
            "Wy": rng.normal(size=(hidden, classes)) / np.sqrt(hidden),
            "by": np.zeros(classes),
        }

    def forward(self, x):
        p = self.params
        h = np.zeros((len(x) + 1, len(p["bh"])))
        inputs = x @ p["Wx"] + p["bh"]
        for t in range(len(x)):
            h[t + 1] = np.tanh(inputs[t] + h[t] @ p["Wh"])
        # Every frame contributes to the digit prediction.
        logits = h[1:].mean(axis=0) @ p["Wy"] + p["by"]
        shifted = logits - logits.max()
        log_probs = shifted - np.log(np.exp(shifted).sum())
        return log_probs, h

    def backward(self, x, label, log_probs, h):
        p = self.params
        dy = np.exp(log_probs)
        dy[label] -= 1
        grad = {"Wy": np.outer(h[1:].mean(axis=0), dy), "by": dy}
        direct = dy @ p["Wy"].T / len(x)
        future = np.zeros_like(direct)
        delta = np.zeros_like(h[1:])
        for t in reversed(range(len(x))):
            delta[t] = (direct + future) * (1 - h[t + 1] ** 2)
            future = delta[t] @ p["Wh"].T
        grad["Wx"] = x.T @ delta
        grad["Wh"] = h[:-1].T @ delta
        grad["bh"] = delta.sum(axis=0)
        return grad


def gradient_check():
    # A fixed numeric input for calculus verification, independent of speech data.
    rng = np.random.default_rng(4)
    model = RNN(2, 3, 2, rng)
    x = np.array([[0.2, -0.3], [0.1, 0.4], [-0.5, 0.2]])
    label = 1
    grads = model.backward(x, label, *model.forward(x))
    eps = 1e-5
    largest = 0.0
    for name, param in model.params.items():
        numerical = np.zeros_like(param)
        for idx in np.ndindex(param.shape):
            original = param[idx]
            param[idx] = original + eps
            plus = -model.forward(x)[0][label]
            param[idx] = original - eps
            minus = -model.forward(x)[0][label]
            param[idx] = original
            numerical[idx] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(grads[name], numerical, rtol=1e-5, atol=1e-8)
        largest = max(largest, np.max(np.abs(grads[name] - numerical)))
    print(f"BPTT gradient check passed. Maximum absolute error {largest:.2e}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--data", type=Path, help="prepared MFCC .npz file")
    source.add_argument("--recordings", type=Path, help="FSDD recordings directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--plot", type=Path, default=Path("rnn_results.png"))
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    gradient_check()
    if args.check_only:
        return
    if args.recordings:
        train, test = load_recordings(args.recordings)
    else:
        path = args.data or Path("digits.npz")
        if not path.is_file():
            parser.error(f"Missing MFCC dataset {path}. Supply --data or --recordings.")
        with np.load(path, allow_pickle=False) as data:
            train, test = (read_split(data, split) for split in ("train", "test"))
    if train[0][0].shape[1] != test[0][0].shape[1]:
        parser.error("Training and test MFCC dimensions differ")
    frames = np.concatenate([x for x, _ in train])
    mean, std = frames.mean(axis=0), frames.std(axis=0).clip(min=1e-6)
    train = [((x - mean) / std, y) for x, y in train]
    test = [((x - mean) / std, y) for x, y in test]
    rng = np.random.default_rng(17)
    model = RNN(len(mean), 32, 10, rng)
    print(f"Training utterances: {len(train)} | Test utterances: {len(test)}", flush=True)
    for epoch in range(args.epochs):
        total_loss = 0
        for i in rng.permutation(len(train)):
            x, y = train[i]
            log_probs, h = model.forward(x)
            total_loss -= log_probs[y]
            grads = model.backward(x, y, log_probs, h)
            for name, param in model.params.items():
                param -= 0.02 * np.clip(grads[name], -5, 5)
        print(f"Epoch {epoch + 1}: mean loss {total_loss / len(train):.4f}", flush=True)

    matrix = np.zeros((10, 10), dtype=int)
    for x, y in test:
        prediction = model.forward(x)[0].argmax()
        matrix[y, prediction] += 1
    print(f"Test accuracy: {matrix.trace()}/{matrix.sum()} = {matrix.trace()/matrix.sum():.4f}")
    x, y = test[0]
    scores, h = model.forward(x)
    fig, (ax, cm) = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    heat = ax.imshow(h[1:].T, aspect="auto", origin="lower", vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(xlabel="MFCC frame", ylabel="Hidden unit",
           title=f"Hidden states | digit {y}, predicted {scores.argmax()}")
    fig.colorbar(heat, ax=ax)
    counts = cm.imshow(matrix, cmap="Blues")
    cm.set(xlabel="Predicted digit", ylabel="True digit", title="Test confusion matrix",
           xticks=range(10), yticks=range(10))
    fig.colorbar(counts, ax=cm, label="Utterances")
    fig.savefig(args.plot)
    plt.close(fig)


if __name__ == "__main__":
    main()
