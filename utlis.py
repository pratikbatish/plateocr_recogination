import time
from pathlib import Path
from collections import deque
from contextlib import contextmanager
from typing import Tuple, Optional

import cv2
import numpy as np


def ensure_dir(path: Path) -> None:
    """
    Create a directory if it does not already exist.

    Args:
        path: Directory path.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise OSError("Could not create directory: {}".format(path)) from error


def resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """
    Resize a frame to the required dimensions.

    Args:
        frame: Input image frame.
        width: Target width.
        height: Target height.

    Returns:
        Resized frame.
    """
    if frame is None:
        raise ValueError("Frame is None")

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def crop_plate(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    padding: int = 10
) -> Optional[np.ndarray]:
    """
    Crop plate region from frame using bounding box and padding.

    Args:
        frame: Original image frame.
        box: Bounding box as x1, y1, x2, y2.
        padding: Extra pixels around the box.

    Returns:
        Cropped plate image or None if crop is invalid.
    """
    if frame is None:
        return None

    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2]


@contextmanager
def timer():
    """
    Measure execution time using perf_counter.

    Yields:
        Function that returns elapsed time.
    """
    start = time.perf_counter()

    def elapsed() -> float:
        return time.perf_counter() - start

    yield elapsed


class FPSCounter:
    """
    Rolling FPS counter using last N frame times.
    """

    def __init__(self, window_size: int = 30) -> None:
        """
        Initialize FPS counter.

        Args:
            window_size: Number of frames used for rolling average.
        """
        self.window_size = window_size
        self.frame_times = deque(maxlen=window_size)
        self.last_time = time.perf_counter()

    def update(self) -> float:
        """
        Update FPS calculation.

        Returns:
            Current rolling FPS.
        """
        current_time = time.perf_counter()
        delta = current_time - self.last_time
        self.last_time = current_time

        if delta > 0:
            self.frame_times.append(delta)

        return self.get_fps()

    def get_fps(self) -> float:
        """
        Get rolling FPS.

        Returns:
            FPS value.
        """
        if not self.frame_times:
            return 0.0

        average_time = sum(self.frame_times) / len(self.frame_times)

        if average_time <= 0:
            return 0.0

        return 1.0 / average_time