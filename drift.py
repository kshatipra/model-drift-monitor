"""Compares new data with the data the model was trained on, one measurement at a time."""

import numpy as np

BINS = 5
WARN, ALARM = 0.1, 0.25  # common rules of thumb for the PSI


def psi(reference: np.ndarray, new: np.ndarray, bins: int = BINS) -> float:
    """Population stability index. 0 means both look the same, and it grows with the difference.

    The reference is cut into bins with equally many values. If the new data looks the same,
    each bin gets about the same share of it too.
    """
    if len(reference) == 0 or len(new) == 0:
        raise ValueError("both sets need at least one value")
    if not (np.isfinite(reference).all() and np.isfinite(new).all()):
        raise ValueError("there are missing or infinite values")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    count = len(edges) + 1
    # Adding 0.5 to each bin avoids dividing by zero when a bin is empty.
    old_share = (np.bincount(np.searchsorted(edges, reference), minlength=count) + 0.5) / (len(reference) + 0.5 * count)
    new_share = (np.bincount(np.searchsorted(edges, new), minlength=count) + 0.5) / (len(new) + 0.5 * count)
    return float(np.sum((new_share - old_share) * np.log(new_share / old_share)))


def check(reference: np.ndarray, new: np.ndarray, names: list[str]) -> dict[str, float]:
    """PSI for each column, the biggest change first."""
    values = {name: psi(reference[:, i], new[:, i]) for i, name in enumerate(names)}
    return dict(sorted(values.items(), key=lambda pair: -pair[1]))


def verdict(values: dict[str, float]) -> str:
    biggest = max(values.values())
    return "ALARM" if biggest >= ALARM else "warning" if biggest >= WARN else "ok"
