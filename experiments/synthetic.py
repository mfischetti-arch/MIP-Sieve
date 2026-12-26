"""Synthetic inputs with the distributions of the KG 250x250 classes, with new seeds: none of them is a KG input.

Integer unit costs are uniform in [1000,2000], symmetric in the gs classes. Integer opening costs are uniform in
[100,200), [1000,2000) and [10000,20000) for a, b and c.
"""
import numpy as np

CLASSES = [s + "250" + k for s in ("ga", "gs") for k in "abc"]
PUBLISHED = {"ga250a": .40, "ga250b": .28, "ga250c": .40, "gs250a": .21, "gs250b": .27, "gs250c": .46}  # published times, Fischetti, Ljubic and Sinnl (2017), Table 5


def instance(cls, idx, n=250):
    rng = np.random.default_rng([20261223, CLASSES.index(cls), idx, n])
    c = rng.integers(1000, 2001, size=(n, n))
    if cls.startswith("gs"):
        c = np.triu(c) + np.triu(c, 1).T
    low = 100 * 10 ** "abc".index(cls[-1])
    return rng.integers(low, 2 * low, size=n).astype(float), c.astype(float)
