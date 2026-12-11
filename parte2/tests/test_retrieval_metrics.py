import numpy as np

from parte2.src.evaluate_retrieval import _average_precision_at_k


def test_average_precision_at_k():
    assert _average_precision_at_k(np.array([1, 0, 1, 0])) == (1 + 2 / 3) / 2
    assert _average_precision_at_k(np.zeros(4)) == 0
