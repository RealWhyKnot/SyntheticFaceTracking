from typing import BinaryIO

import numpy as np
from numpy.typing import NDArray

def read(filename: str | BinaryIO, mmap: bool = False) -> tuple[int, NDArray[np.generic]]: ...
