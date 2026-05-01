import numpy as np


def train_test_split(X, y, test_size=0.2):
    n_samples = X.shape[0]
    split_index = int(n_samples * (1 - test_size))

    return (X[:split_index], X[split_index:], y[:split_index], y[split_index:])
