import numpy as np
from numpy.typing import NDArray

def resample_poly(
    x: NDArray[np.floating],
    up: int,
    down: int,
    axis: int = 0,
) -> NDArray[np.floating]: ...
