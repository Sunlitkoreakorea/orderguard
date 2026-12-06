"""Full-black frame check for the controlled scenes with a nonblack background."""
import numpy as np


def full_black_indices(frames):
    return [i for i, frame in enumerate(frames) if not np.any(frame)]
