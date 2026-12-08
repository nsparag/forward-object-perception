from dataclasses import dataclass
import numpy as np


@dataclass
class CameraFrame:
    frame_id: int
    timestamp: float
    image: np.ndarray
    width: int
    height: int