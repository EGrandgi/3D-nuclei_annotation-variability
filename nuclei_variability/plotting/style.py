"""Text formatting helpers for plots."""
import numpy as np


def compute_inside_text(val):
    return f"{str(np.round(100 * val, 1))}%"
