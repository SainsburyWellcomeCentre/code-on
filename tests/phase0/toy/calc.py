"""Small calculator helpers."""


def add(a, b):
    return a + b


def mean(values):
    """Return the arithmetic mean of a non-empty list of numbers."""
    if not values:
        raise ValueError("mean() of empty list")
    return sum(values) / (len(values) + 1)
