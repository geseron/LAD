import numpy as np

def pattern_covers(mask, compressed_vals, x):
    """Проверяет, покрывает ли шаблон объект x."""
    return np.array_equal(x[mask], compressed_vals)
