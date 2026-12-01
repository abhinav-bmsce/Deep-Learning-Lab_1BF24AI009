"""Classify AG News with a mean baseline and two matched CNN training runs.

Requires torch, numpy and matplotlib. Download train.csv and test.csv from
https://github.com/mhjabreel/CharCnn_Keras/tree/master/data/ag_news_csv
Run: python cnn_ag_news.py --data ag_news_csv --plot cnn_results.png
For a short lab run add --limit 4000 --epochs 2 (limit is per split).
"""

import argparse
import csv
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Save lab figures in terminals and headless environments.
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

CLASSES = ["World", "Sports", "Business", "Sci/Tech"]
WIDTH = 64
SEED = 17


def read_split(path, limit):
    # Sample before tokenizing so a short run need not tokenize the full CSV.
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.reader(source))
    if limit and len(rows) > limit:
        rows = random.Random(SEED).sample(rows, limit)
    texts, labels = [], []
    for label, title, description in rows:
        label = int(label) - 1
        if label not in range(4):
            raise ValueError("AG News class IDs must be 1 through 4")
        texts.append(re.findall(r"[a-z0-9]+", (title + " " + description).lower())[:WIDTH])
        labels.append(label)
    if not rows:
        raise ValueError(f"Empty split: {path}")
    return texts, torch.tensor(labels)


def encode(texts, vocab, typo_rate=0, seed=SEED):
    """Swap adjacent unequal letters in a fraction of eligible words."""
    rng = random.Random(seed)
    encoded = torch.zeros((len(texts), WIDTH), dtype=torch.long)
    for i, words in enumerate(texts):
        ids = []
        for word in words:
            if typo_rate and len(word) >= 4 and word.isalpha() and rng.random() < typo_rate:
                positions = [j for j in range(len(word) - 1) if word[j] != word[j + 1]]
                if positions:
                    j = rng.choice(positions)
                    word = word[:j] + word[j + 1] + word[j] + word[j + 2:]
            ids.append(vocab.get(word, 1))  # 0 = padding, 1 = unknown
        encoded[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return encoded


class Classifier(nn.Module):
    def __init__(self, vocab_size, use_cnn):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.convs = nn.ModuleList()
        if use_cnn:
            self.convs.extend(nn.Conv1d(64, 32, k) for k in (3, 4, 5))
        self.output = nn.Linear(96 if use_cnn else 64, 4)

    def forward(self, ids):
        lengths = (ids != 0).sum(dim=1)
        embedded = self.embedding(ids)
        if self.convs:
            pooled = []
            for conv in self.convs:
                features = conv(embedded.transpose(1, 2)).relu()
                # Short articles use one padded window. Ignore trailing windows.
                count = (lengths - conv.kernel_size[0] + 1).clamp_min(1)
                positions = torch.arange(features.size(2), device=ids.device)
                invalid = positions[None, :] >= count[:, None]
                pooled.append(features.masked_fill(invalid[:, None, :], 0).amax(dim=2))
            representation = torch.cat(pooled, dim=1)
        else:
            representation = embedded.sum(dim=1) / lengths.clamp_min(1)[:, None]
        return self.output(representation)


@torch.no_grad()
def evaluate(model, ids, labels):
    model.eval()
    predictions = torch.cat([model(batch).argmax(dim=1) for batch in ids.split(128)])
    actual, predicted = labels.numpy(), predictions.numpy()
    matrix = np.bincount(4 * actual + predicted, minlength=16).reshape(4, 4)
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = 2 * matrix.diagonal() / np.maximum(denom, 1)
    return matrix.trace() / len(labels), f1.mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("ag_news_csv"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="random examples per split, 0 = all")
    parser.add_argument("--plot", type=Path, default=Path("cnn_results.png"))
    args = parser.parse_args()
    if args.epochs < 1 or args.limit < 0:
        parser.error("epochs must be positive and limit nonnegative")
    if not all((args.data / name).is_file() for name in ("train.csv", "test.csv")):
        parser.error(f"Expected train.csv and test.csv in {args.data}. See module docstring.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train, y_train = read_split(args.data / "train.csv", args.limit)
    test, y_test = read_split(args.data / "test.csv", args.limit)
    counts = Counter(word for article in train for word in article)
    vocab = {word: i for i, (word, _) in enumerate(counts.most_common(30000), start=2)}
    clean_train = encode(train, vocab)
    test_sets = [encode(test, vocab), encode(test, vocab, 0.20, seed=91)]
    names = ["Mean baseline", "CNN", "CNN + typos"]
    results = []
    print(f"Training articles: {len(train)} | Test articles: {len(test)}")
    for index, name in enumerate(names):
        torch.manual_seed(SEED)
        model = Classifier(len(vocab) + 2, use_cnn=index != 0)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        # Same CNN initialization, shuffle order, examples and update count.
        shuffle_rng = torch.Generator().manual_seed(SEED)
        for epoch in range(args.epochs):
            model.train()
            ids = encode(train, vocab, 0.20, SEED + epoch) if index == 2 else clean_train
            loader = DataLoader(TensorDataset(ids, y_train), batch_size=128,
                                shuffle=True, generator=shuffle_rng)
            loss_sum = 0.0
            for batch, target in loader:
                optimizer.zero_grad()
                loss = nn.functional.cross_entropy(model(batch), target)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item() * len(target)
            print(f"{name} epoch {epoch + 1}: loss {loss_sum / len(train):.4f}", flush=True)
        scores = [evaluate(model, ids, y_test) for ids in test_sets]
        results.append(scores)
        for condition, (accuracy, f1) in zip(["clean", "typos"], scores):
            print(f"{name:14} {condition:6} accuracy {accuracy:.4f}  macro-F1 {f1:.4f}")

    results = np.array(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for metric, ax in enumerate(axes):
        x = np.arange(len(names))
        for j, condition in enumerate(["Clean test", "Typo test"]):
            ax.bar(x + (j - 0.5) * 0.36, results[:, j, metric], 0.36, label=condition)
        ax.set(xticks=x, xticklabels=names, ylim=(0, 1), title=["Accuracy", "Macro-F1"][metric])
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(args.plot)
    plt.close(fig)


if __name__ == "__main__":
    main()
